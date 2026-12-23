"""One before-and-after round on M2: regrade its saved transcripts with changed prompts.

    python -m src.evaluation.improvement_round split
    python -m src.evaluation.improvement_round run --part dev --steps control role evidence facts
    python -m src.evaluation.improvement_round run --part test --steps control <chosen step>
    python -m src.evaluation.improvement_round compare --part test

Plan and rules: docs/improvement_round.md. No audio is sent; long digit runs are masked first."""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src import config, gemini_client, results
from src.evaluation.metrics import bootstrap_ci
from src.evaluation.run_experiments import _fast_kappa, _mean, evaluate_all, load_gold
from src.pipeline import validation
from src.pipeline.fallback import UnscoredReason
from src.prompts import REGRADE_STEPS
from src.scoring.knowledge import load_knowledge

MODEL = "gemini-3.5-flash-lite"
SEED, DEV_SHARE = 42, 1 / 3
SOURCE = config.RESULTS_DIR / f"M2_{MODEL}_run1.jsonl"
OUT = config.RESULTS_DIR / "improvement"  # a subfolder, so `evaluate` does not pick these files up
SPLIT = config.DATA_DIR / "gold" / "improvement_split.json"


def mask_numbers(text: str) -> str:
    return re.sub(r"\d[\d\s-]{6,}\d", "[number]", text)


def split(roles: dict[str, str]) -> dict[str, list[str]]:
    """Seeded dev/test split of the call Ids, stratified by agent role."""
    rng, dev = np.random.default_rng(SEED), []
    for role in sorted(set(roles.values())):
        ids = sorted(i for i, r in roles.items() if r == role)
        dev += rng.permutation(ids)[:round(len(ids) * DEV_SHARE)].tolist()
    return {"dev": sorted(dev), "test": sorted(set(roles) - set(dev))}


def paired_kappa_difference(gold: dict, a: dict, b: dict, levels: dict) -> tuple[int, float, float, float]:
    """Calls, and mean kappa of `b` minus `a` with its 95% interval, on the calls both graded."""
    ids = sorted(i for i in gold if all(r.get(i, {}).get("ok") and r[i]["do_not_score"] == "none" for r in (a, b)))
    kappa = lambda recs, s: _mean([
        _fast_kappa([gold[i][f"kpi_{n}"] for i in s], [recs[i]["grades"][str(n)] for i in s], lv) for n, lv in levels.items()])
    stat = lambda s: kappa(b, s) - kappa(a, s)
    return len(ids), stat(ids), *bootstrap_ci(ids, stat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["split", "run", "compare"])
    ap.add_argument("--part", choices=["dev", "test"], default="dev")
    ap.add_argument("--steps", nargs="+", choices=REGRADE_STEPS, default=list(REGRADE_STEPS))
    ap.add_argument("--kb", default="kb_private")
    a = ap.parse_args()
    k = load_knowledge(config.knowledge_dir(a.kb))
    source = {i: r for i, r in results.load(SOURCE).items() if r.get("transcript")}
    role = {i: k.agent_types.get(r["agent"].strip(), "unknown") for i, r in source.items()}

    if a.action == "split":
        if SPLIT.exists():
            raise SystemExit(f"{SPLIT} exists already. The split is made once.")
        parts = split(role)
        SPLIT.write_text(json.dumps(parts, indent=1), encoding="utf-8")
        print({p: len(ids) for p, ids in parts.items()})
        return

    ids = json.loads(SPLIT.read_text(encoding="utf-8"))[a.part]
    path = lambda step: OUT / f"{step}_{MODEL}_{a.part}.jsonl"

    if a.action == "run":
        client = gemini_client.get_client()
        for step in a.steps:
            done = results.load(path(step))
            todo = [i for i in ids if i not in done or done[i]["reason"] == UnscoredReason.LLM_CALL_FAILED.value]

            def grade(i):
                rec = {"id": i, "agent": source[i]["agent"], "method": step, "model": MODEL, "kb_fingerprint": k.fingerprint,
                       "ok": False, "reason": UnscoredReason.LLM_CALL_FAILED.value, "grades": {}, "do_not_score": None,
                       "special_cases": [], "points": None, "flags": []}
                try:
                    raw = gemini_client.regrade(client, mask_numbers(source[i]["transcript"]), k, step, model=MODEL,
                                                max_retries=6, agent_type=role[i], label=f"{i} ({step})")
                except gemini_client.DailyLimitReached:
                    raise
                except Exception as e:  # recorded, retried on the next run
                    rec["flags"] = [f"{type(e).__name__}: {e}"]
                else:
                    v = validation.validate(k, raw)
                    rec |= {"ok": v.ok, "reason": None if v.ok else UnscoredReason.LLM_RESPONSE_INVALID.value,
                            "grades": {str(n): g for n, g in v.grades.items()}, "do_not_score": v.do_not_score,
                            "special_cases": v.special_cases, "points": v.points, "flags": v.flags, "answer": raw}
                return rec

            with ThreadPoolExecutor(6) as pool:  # the request limiter still holds the rate
                for rec in pool.map(grade, todo):
                    results.append(path(step), rec)
            print(step, sum(r["ok"] for r in results.load(path(step)).values()), "of", len(ids), "graded")
        return

    gold = load_gold(config.DATA_DIR / "gold" / "grades.csv", k)
    gold = gold[gold["Id"].isin(ids)]
    methods = {"M2 run 1": {i: source[i] for i in ids}, **{s: results.load(path(s)) for s in REGRADE_STEPS if path(s).exists()}}
    tables = evaluate_all(gold, methods, k)
    levels = {p.number: p.levels for p in k.kpis}
    g = gold.set_index("Id").to_dict("index")
    names = list(methods)
    pairs = [(x, y) for n, x in enumerate(names) for y in names[n + 1:]]
    diff = pd.DataFrame([(x, y, *paired_kappa_difference(g, methods[x], methods[y], levels)) for x, y in pairs],
                        columns=["before", "after", "N", "kappa_difference", "lo", "hi"])
    out = config.REPORTS_DIR / "improvement"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in {"summary": tables["summary"], "per_kpi": tables["per_kpi"], "kappa_differences": diff}.items():
        df.to_csv(out / f"{a.part}_{name}.csv", index=False)
    print(tables["summary"][["method", "N", "mean_kappa", "mean_kappa_lo", "mean_kappa_hi", "mean_accuracy", "total_exact", "total_mae"]].round(3).to_string())
    print(diff.round(3).to_string())


if __name__ == "__main__":
    main()
