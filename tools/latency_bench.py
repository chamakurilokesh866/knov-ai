"""Local latency bench: benchmark code+instruction prompts, offline.

A simulated provider (fixed sleep, clearly labelled) stands in for
the configured server AI so the *ordering* cost is measurable
without network/secrets: before the patch every recognised prompt
paid provider latency first; after it, recognised deterministic
patterns answer locally and the provider is never called.

Usage: python3 tools/latency_bench.py [simulated_provider_seconds]
"""
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import answer as answer_mod
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever

SIM_SLEEP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
calls = {"n": 0}


def fake_call_ai(config, messages, **kw):
    calls["n"] += 1
    time.sleep(SIM_SLEEP)  # simulated provider latency, not real
    return "simulated provider reply"


def main() -> None:
    rows = [json.loads(line) for line in
            open(Path(__file__).parent.parent
                 / "benchmark" / "tasks.jsonl")]
    prompts = [(r["category"], r["prompt"]) for r in rows
               if r["category"] in ("code", "instruction")]
    retriever = HybridRetriever([Chunk(
        chunk_id="bench-1", source="bench.md", title="Bench",
        heading="Bench", text="Placeholder bench chunk.", index=0)])
    config = answer_mod.LLMConfig(
        base_url="http://localhost.invalid/v1", model="sim",
        api_key="sim", provider="sim")
    lat: dict[str, list[float]] = {}
    labels: dict[str, list[str]] = {}
    with patch.object(answer_mod, "env_llm_config",
                      return_value=config), \
            patch.object(answer_mod, "call_ai", fake_call_ai), \
            patch.object(answer_mod, "online_answer",
                         return_value=None):
        # Warmup (imports/caches) so p95 is steady-state.
        answer_mod.answer_question(retriever, prompts[0][1])
        calls["n"] = 0
        for category, prompt in prompts:
            start = time.perf_counter()
            ans = answer_mod.answer_question(retriever, prompt)
            lat.setdefault(category, []).append(
                (time.perf_counter() - start) * 1000)
            labels.setdefault(category, []).append(
                getattr(ans, "label", "") or "")
    for category in ("code", "instruction"):
        vals = sorted(lat[category])
        p50 = statistics.median(vals)
        p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
        print(f"{category}: n={len(vals)} p50={p50:.2f}ms "
              f"p95={p95:.2f}ms max={vals[-1]:.2f}ms")
    print(f"provider_calls={calls['n']} of {len(prompts)} "
          f"(simulated provider sleep {SIM_SLEEP}s each)")
    det = sum(1 for v in labels.values() for x in v
              if "deterministic" in x.lower())
    print(f"deterministic-labelled answers={det}")


if __name__ == "__main__":
    main()
