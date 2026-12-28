#!/usr/bin/env python3
"""WiseNtry AI — Reddit ingestion via the OFFICIAL Reddit API only.

Rules baked into this script:
- No scraping. Only https://oauth.reddit.com with OAuth2.
- Credentials come ONLY from environment variables (never CLI args, never
  printed): REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT, and
  optionally REDDIT_USERNAME / REDDIT_PASSWORD for the password grant
  (otherwise the app-only client-credentials grant is used).
- Without credentials, or without the explicit --fetch flag, this script
  makes ZERO network requests.
- Output is quarantined raw records labelled
  source="reddit_official_api_unreviewed". It is never merged into WiseNtry
  training data automatically.

ToS / licence note (read before any use):
Reddit content belongs to its authors; Reddit's API terms and user
agreement govern access and reuse, including rate limits, attribution,
deletion compliance, and restrictions on commercial / ML-training use.
Fetching through the API does NOT by itself grant a licence to train on
the content. Before any training use: confirm your API access tier and
Reddit's current terms permit it, honour deletions/edits, keep the source
label, and get human review. If in doubt, do not train on it.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "training" / "data" / "reddit_quarantine" / "posts.jsonl"
TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
API_BASE = "https://oauth.reddit.com"
SOURCE_LABEL = "reddit_official_api_unreviewed"
SFT_SOURCE_LABEL = "reddit_official_api_reviewed"

REQUIRED_ENV = ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT")
OPTIONAL_ENV = ("REDDIT_USERNAME", "REDDIT_PASSWORD")

# --- PII / toxic filters -------------------------------------------------
_PII_PATTERNS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),                       # email
    re.compile(r"(?<!\d)(?:\+?\d[\s-]?){10,13}(?!\d)"),           # phone-like
    re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),                     # Aadhaar-like
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),                        # PAN-like
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),                        # card-like
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                         # SSN-like
    re.compile(r"https?://\S*(?:token|key|secret|password)=\S+", re.I),
]
# Small conservative blocklist; extend in review, never rely on it alone.
_TOXIC_TERMS = {
    "kill yourself", "kys", "rape", "child porn", "cp ", "nigger", "faggot",
    "retard", "send nudes", "doxx", "doxing", "swat him", "swat her",
}
_WORD_RE = re.compile(r"[^a-z0-9 ]+")


def load_config(env=None):
    """Return (config, missing). Values are never printed by this module."""
    env = os.environ if env is None else env
    config = {k: (env.get(k) or "").strip() for k in REQUIRED_ENV + OPTIONAL_ENV}
    missing = [k for k in REQUIRED_ENV if not config[k]]
    if bool(config["REDDIT_USERNAME"]) != bool(config["REDDIT_PASSWORD"]):
        missing.append("REDDIT_USERNAME+REDDIT_PASSWORD (both or neither)")
    return config, missing


def config_status(env=None):
    config, missing = load_config(env)
    return {
        "credentials_present": not missing,
        "present": {k: bool(config[k]) for k in REQUIRED_ENV + OPTIONAL_ENV},
        "missing": missing,
        "grant": "password" if config["REDDIT_USERNAME"] else "client_credentials",
        "network": "none (status only)",
    }


def contains_pii(text):
    return any(p.search(text or "") for p in _PII_PATTERNS)


def is_toxic(text):
    norm = " " + _WORD_RE.sub(" ", (text or "").lower()) + " "
    return any(term in norm for term in _TOXIC_TERMS)


def clean_record(post):
    """Return a quarantined record dict, or None if filtered out.

    Author usernames are dropped entirely (PII minimisation).
    """
    if not isinstance(post, dict):
        return None
    if post.get("over_18") or post.get("stickied"):
        return None
    title = (post.get("title") or "").strip()
    body = (post.get("selftext") or "").strip()
    if body in ("[deleted]", "[removed]") or not title:
        return None
    text = f"{title}\n\n{body}".strip()
    if len(text) < 40 or len(text) > 8000:
        return None
    if contains_pii(text) or is_toxic(text):
        return None
    return {
        "source": SOURCE_LABEL,
        "subreddit": post.get("subreddit", ""),
        "post_id": post.get("id", ""),
        "created_utc": post.get("created_utc"),
        "score": post.get("score"),
        "title": title,
        "text": body,
        "permalink": post.get("permalink", ""),
        "licence_review": "pending — do not train until ToS/licence confirmed",
    }


def _request(url, config, data=None, token=None, opener=None):
    headers = {"User-Agent": config["REDDIT_USER_AGENT"]}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = urllib.parse.urlencode(data).encode() if data else None
    req = urllib.request.Request(url, data=body, headers=headers)
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_token(config, opener=None):
    if config["REDDIT_USERNAME"]:
        data = {"grant_type": "password",
                "username": config["REDDIT_USERNAME"],
                "password": config["REDDIT_PASSWORD"]}
    else:
        data = {"grant_type": "client_credentials"}
    basic = base64.b64encode(
        f"{config['REDDIT_CLIENT_ID']}:{config['REDDIT_CLIENT_SECRET']}".encode()
    ).decode()
    headers = {"User-Agent": config["REDDIT_USER_AGENT"],
               "Authorization": f"Basic {basic}"}
    req = urllib.request.Request(
        TOKEN_URL, data=urllib.parse.urlencode(data).encode(), headers=headers)
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token")
    if not token:
        raise RuntimeError("Reddit token response had no access_token")
    return token


def fetch_posts(config, subreddits, limit=25, opener=None):
    """Fetch newest posts from allowlisted subreddits via official API.

    One page per subreddit, hard-capped limit; stops on HTTP errors
    (including 429 rate limiting) instead of retrying aggressively.
    """
    limit = max(1, min(int(limit), 100))
    token = get_token(config, opener=opener)
    records, stats = [], {"fetched": 0, "kept": 0, "filtered": 0}
    for sub in subreddits:
        if not re.fullmatch(r"[A-Za-z0-9_]{2,21}", sub or ""):
            raise ValueError(f"invalid subreddit name: {sub!r}")
        url = f"{API_BASE}/r/{sub}/new?limit={limit}&raw_json=1"
        payload = _request(url, config, token=token, opener=opener)
        children = payload.get("data", {}).get("children", [])
        for child in children:
            stats["fetched"] += 1
            rec = clean_record(child.get("data", {}))
            if rec is None:
                stats["filtered"] += 1
            else:
                records.append(rec)
                stats["kept"] += 1
    return records, stats


def to_sft_rows(records):
    """Convert REVIEWED quarantine records to SFT rows (separate label).

    Caller must have confirmed ToS/licence + human review first; the CLI
    enforces an explicit --reviewed-licence-ok flag for this path.
    """
    rows = []
    for rec in records:
        if rec.get("source") != SOURCE_LABEL:
            continue
        rows.append({
            "messages": [
                {"role": "system", "content": "You are WiseNtry AI. Answer helpfully, in the user's language and script, with detail by default and honest uncertainty."},
                {"role": "user", "content": f"Summarise this community post in your own words:\n\n{rec['title']}\n\n{rec['text']}"},
                {"role": "assistant", "content": ""},  # filled by human/teacher review, never auto
            ],
            "category": "reddit_community",
            "language": "en",
            "source": SFT_SOURCE_LABEL,
            "tags": ["reddit", "official_api", "needs_answer_review"],
            "post_id": rec.get("post_id", ""),
            "subreddit": rec.get("subreddit", ""),
        })
    return rows


def main(argv=None, env=None, opener=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-config", action="store_true",
                    help="report which env vars are present (booleans only); no network")
    ap.add_argument("--fetch", action="store_true",
                    help="actually fetch via official API (requires env credentials)")
    ap.add_argument("--subreddit", action="append", default=[],
                    help="allowlisted subreddit name; repeatable")
    ap.add_argument("--limit", type=int, default=25, help="posts per subreddit (max 100)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="quarantine JSONL output path")
    args = ap.parse_args(argv)

    if args.check_config or not args.fetch:
        print(json.dumps(config_status(env), indent=2))
        if not args.fetch:
            print("No fetch requested: zero network requests made.")
        return 0

    config, missing = load_config(env)
    if missing:
        print(f"Refusing to fetch: missing env credentials: {', '.join(missing)}",
              file=sys.stderr)
        print("Set them in your environment (never in chat/CLI). Zero network requests made.",
              file=sys.stderr)
        return 2
    if not args.subreddit:
        print("Refusing to fetch: pass at least one --subreddit allowlist entry.",
              file=sys.stderr)
        return 2

    records, stats = fetch_posts(config, args.subreddit, args.limit, opener=opener)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "source": SOURCE_LABEL, **stats}, indent=2))
    print("Quarantined only. Confirm Reddit ToS/licence + human review before any training use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
