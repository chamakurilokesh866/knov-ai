#!/usr/bin/env python3
"""Merge WiseNtry detailed v0.6.0 + Muse Glimmer teacher rows for WiseNtry-1B v4 SFT.

Train: detailed train (142,932) + Glimmer train (4,483) = 147,415 expected.
Held-out stays separate: detailed held-out (15,872) + Glimmer held-out (517).
Never trains on held-out. Glimmer rows keep teacher provenance labels.
"""
import argparse, collections, hashlib, json, pathlib, random, statistics

def rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def norm(r, split):
    msgs = r["messages"]
    assert msgs and all(m.get("role") in {"system","user","assistant"} and m.get("content") for m in msgs), r
    assert any(m["role"]=="user" for m in msgs) and msgs[-1]["role"]=="assistant", r
    return {
        "messages": msgs,
        "category": r.get("category","unknown"),
        "language": r.get("language","unknown"),
        "source": r.get("source","unknown"),
        "split": split,
        "tags": r.get("tags", []),
        **({"teacher_model": r["teacher_model"], "teacher_route": r.get("teacher_route")} if r.get("teacher_model") else {}),
    }

def conv_hash(r):
    return hashlib.sha256(json.dumps(r["messages"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def prompt_hash(r):
    users = [m["content"].strip().lower() for m in r["messages"] if m["role"]=="user"]
    return hashlib.sha256("\n".join(users).encode()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detailed-dir", required=True)
    ap.add_argument("--glimmer-train", required=True)
    ap.add_argument("--glimmer-heldout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261227)
    a = ap.parse_args()
    d, out = pathlib.Path(a.detailed_dir), pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = [norm(r,"train") for r in rows(d/"train.jsonl")] + [norm(r,"train") for r in rows(a.glimmer_train)]
    held = [norm(r,"heldout") for r in rows(d/"eval_heldout.jsonl")] + [norm(r,"heldout") for r in rows(a.glimmer_heldout)]
    # Exact-duplicate removal within train (keep first); held-out duplicates dropped too.
    def dedupe(rs):
        seen, kept, dropped = set(), [], 0
        for r in rs:
            h = conv_hash(r)
            if h in seen: dropped += 1; continue
            seen.add(h); kept.append(r)
        return kept, dropped
    train, dup_train = dedupe(train)
    held, dup_held = dedupe(held)
    # Leakage: any held-out conversation or user-prompt set present in train is removed from held-out.
    train_conv = {conv_hash(r) for r in train}
    train_prompt = {prompt_hash(r) for r in train}
    clean_held, leak_conv, leak_prompt = [], 0, 0
    for r in held:
        if conv_hash(r) in train_conv: leak_conv += 1; continue
        if prompt_hash(r) in train_prompt: leak_prompt += 1; continue
        clean_held.append(r)
    held = clean_held
    rng = random.Random(a.seed); rng.shuffle(train); rng.shuffle(held)
    for name, rs in [("knov_v4_train.jsonl",train),("knov_v4_heldout.jsonl",held)]:
        with open(out/name,"w",encoding="utf-8") as f:
            for r in rs: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    def stats(rs):
        words=[len(m["content"].split()) for r in rs for m in r["messages"] if m["role"]=="assistant"]
        chars=[sum(len(m["content"]) for m in r["messages"]) for r in rs]
        return {"rows":len(rs),"by_source":dict(collections.Counter(r["source"] for r in rs)),
                "by_language":dict(collections.Counter(r["language"] for r in rs).most_common()),
                "by_category":dict(collections.Counter(r["category"] for r in rs).most_common()),
                "assistant_words_median":statistics.median(words),"assistant_words_mean":round(statistics.mean(words),1),
                "total_chars":sum(chars),"est_tokens_chars_div_3p5":round(sum(chars)/3.5)}
    manifest={"name":"knov-v4-detailed-glimmer","version":"1.0.0","seed":a.seed,
      "provenance":"detailed v0.6.0 authored/computed (templated_authored_seed + templated_authored_detailed_seed) + Muse Glimmer 30B teacher rows (source=muse_glimmer_teacher, third-party teacher, Apache-2.0 model); no user data",
      "inputs":{"detailed_train":142932,"glimmer_train":4483,"detailed_heldout":15872,"glimmer_heldout":517},
      "duplicates_dropped":{"train":dup_train,"heldout":dup_held},
      "leakage_removed_from_heldout":{"conversation":leak_conv,"prompt":leak_prompt},
      "train":stats(train),"heldout":stats(held)}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print(json.dumps({k:manifest[k] for k in ["inputs","duplicates_dropped","leakage_removed_from_heldout"]},indent=2))
    print("train rows",len(train),"heldout rows",len(held))
    print("train sources",manifest["train"]["by_source"],"heldout sources",manifest["heldout"]["by_source"])

if __name__=="__main__": main()
