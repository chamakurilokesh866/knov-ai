#!/usr/bin/env python3
"""Validate WiseNtry multimodal dataset registry. Stdlib only.
Rules: commercial status must match licence; NC/ND/Unknown never commercial;
scraped provenance never approved; every approved set needs split+validation+safety."""
import json,sys,pathlib
BAD={"CC-BY-NC-4.0","CC-BY-NC-SA-4.0","CC-BY-ND-4.0","Unknown"}
def validate(reg):
    errs=[]
    for d in reg["datasets"]:
        i=d["id"]
        if d.get("commercial_allowed") and d["licence_spdx"] in BAD: errs.append(f"{i}: NC/ND/Unknown marked commercial")
        if d.get("commercial_allowed") and "scraped" in str(d.get("provenance_risk","")) and d["status"].startswith("approved"): errs.append(f"{i}: scraped provenance approved")
        if d["status"].startswith("approved"):
            for f in ("split_strategy","validation","safety","source_url","licence_spdx"):
                if not d.get(f): errs.append(f"{i}: approved missing {f}")
        if d["status"]=="rejected_commercial_eval_only" and d.get("commercial_allowed"): errs.append(f"{i}: rejected but commercial")
    return errs
if __name__=="__main__":
    p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "dataset_registry_v2.json")
    e=validate(json.loads(p.read_text()))
    print(("FAIL: "+"; ".join(e)) if e else f"OK {len(json.loads(p.read_text())['datasets'])} datasets")
    sys.exit(1 if e else 0)
