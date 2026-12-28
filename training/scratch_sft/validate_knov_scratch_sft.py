#!/usr/bin/env python3
"""Validate WiseNtry scratch SFT seed dataset. Exit 1 on any failure."""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"training"/"data"/"wisentry_scratch"
CATS={"indian_languages","documents","coding","reasoning","correction_abstention","detailed_answers",
      "conversation","study_help","career_jobs","research_sources","tools_agents","safety_privacy",
      "natural_conversation","finance_money","data_analytics","health_wellness",
      "creative_writing","government_services","world_languages",
      "science_general","geography","technology_basics","math_practice"}
def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
def validate():
    errors=[]
    train=load(DATA/"train.jsonl"); held=load(DATA/"eval_heldout.jsonl")
    if len(train)<100000: errors.append(f"train too small: {len(train)}")
    if len(held)<10000: errors.append(f"held-out too small: {len(held)}")
    prompts={}; convos={}
    for split,rows in (("train",train),("eval",held)):
        for i,r in enumerate(rows):
            if r.get("category") not in CATS: errors.append(f"{split}[{i}] bad category")
            if r.get("source")!="templated_authored_seed": errors.append(f"{split}[{i}] bad source label")
            msgs=r.get("messages",[])
            roles=[m.get("role") for m in msgs]
            # system, then alternating user/assistant, ending with assistant
            ok_roles=(len(roles)>=3 and roles[0]=="system" and roles[-1]=="assistant"
                      and all(roles[j]==("user" if j%2==1 else "assistant")
                              for j in range(1,len(roles))))
            if not ok_roles: errors.append(f"{split}[{i}] bad roles {roles}")
            if r.get("category")=="natural_conversation" and len(msgs)<7:
                errors.append(f"{split}[{i}] natural_conversation not multi-turn")
            if "multi_turn" in r.get("tags",[]) and len(msgs)<=3:
                errors.append(f"{split}[{i}] tagged multi_turn but single-turn")
            for m in msgs:
                if not str(m.get("content","")).strip(): errors.append(f"{split}[{i}] empty content")
            if msgs and not any(n in msgs[0]["content"] for n in ("WiseNtry", "Knov")): errors.append(f"{split}[{i}] system missing WiseNtry/Knov identity")  # existing datasets say Knov; new identity SFT pending
            if len(msgs)>1:
                p=msgs[1]["content"]
                if p in prompts: errors.append(f"duplicate/leaked first prompt across {prompts[p]} and {split}[{i}]")
                prompts[p]=f"{split}[{i}]"
                convo=tuple(m["content"] for m in msgs[1:])
                if convo in convos: errors.append(f"duplicate/leaked conversation across {convos[convo]} and {split}[{i}]")
                convos[convo]=f"{split}[{i}]"
    for split,rows in (("train",train),("eval",held)):
        cats=Counter(r["category"] for r in rows)
        for c in CATS:
            if cats[c]==0: errors.append(f"{split} missing category {c}")
            if split=="train" and cats[c]<100: errors.append(f"train category too small {c}: {cats[c]}")
    langs=Counter(r["language"] for r in train)
    if len(langs)<32: errors.append(f"too few languages: {sorted(langs)}")
    multi_train=sum(1 for r in train if len(r["messages"])>3)
    multi_eval=sum(1 for r in held if len(r["messages"])>3)
    if multi_train<40000: errors.append(f"multi-turn train too small: {multi_train}")
    if multi_eval<4000: errors.append(f"multi-turn held-out too small: {multi_eval}")
    report={"train":len(train),"eval_heldout":len(held),
            "multi_turn_train":multi_train,"multi_turn_eval":multi_eval,
            "train_by_category":dict(Counter(r['category'] for r in train)),
            "eval_by_category":dict(Counter(r['category'] for r in held)),
            "languages":dict(langs),"errors":errors[:50],"ok":not errors}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if not errors else 1
if __name__=="__main__": sys.exit(validate())
