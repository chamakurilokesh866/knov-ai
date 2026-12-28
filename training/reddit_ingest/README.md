# WiseNtry AI — Reddit Official API Ingestion

Ingests Reddit posts **only** through the official Reddit API
(`oauth.reddit.com`). **No scraping, no HTML parsing, no unofficial
endpoints.**

## Credentials (env only)

Set in your environment / secret store — never in chat, never as CLI args,
never committed:

| Env var | Required | Notes |
|---|---|---|
| `REDDIT_CLIENT_ID` | yes | From your Reddit app (reddit.com/prefs/apps) |
| `REDDIT_CLIENT_SECRET` | yes | Keep secret; rotate if exposed |
| `REDDIT_USER_AGENT` | yes | Unique, descriptive, e.g. `knov-ai-research/0.1 by u/yourname` |
| `REDDIT_USERNAME` + `REDDIT_PASSWORD` | optional pair | Password grant for a script app; omit both for app-only grant |

Without credentials — or without `--fetch` — the script makes **zero**
network requests.

```bash
python3 training/reddit_ingest/ingest_reddit.py --check-config
REDDIT_CLIENT_ID=... REDDIT_CLIENT_SECRET=... REDDIT_USER_AGENT=... \
  python3 training/reddit_ingest/ingest_reddit.py --fetch \
  --subreddit learnpython --subreddit india --limit 25
```

Output: `training/data/reddit_quarantine/posts.jsonl` (quarantine only).

## ToS / licence — read before use

- Reddit content belongs to its authors. Reddit's API terms and user
  agreement govern access and reuse: rate limits, attribution, deletion
  compliance, and restrictions on commercial and ML-training use.
- Fetching via the API does **not** by itself grant a licence to train on
  the content. Confirm your access tier and Reddit's current terms permit
  your intended use; honour deletions/edits; keep provenance labels.
- If permission is unclear, **do not train on it**.

## Safety filters applied before quarantine

- Drops NSFW, stickied, deleted/removed, too-short/too-long posts.
- Drops posts containing PII patterns (email, phone, Aadhaar/PAN/card/SSN
  -like numbers, token URLs).
- Drops posts matching a conservative toxic-term blocklist.
- Author usernames are **never stored**.
- Every record is labelled `source: "reddit_official_api_unreviewed"` with
  `licence_review: "pending"`. Nothing is merged into WiseNtry training data
  automatically; reviewed conversion uses the separate label
  `reddit_official_api_reviewed` and still needs human-written answers.
