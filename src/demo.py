"""Shows the scoring process call by call, stage by stage, for a live walk-through."""
from typing import Callable

import pandas as pd

from src import report, results
from src.pipeline import run_scoring


def _levels(rec: dict, k) -> str:
    grades = rec.get("grades") or {}
    text = " ".join(f"kpi_{p.number}={grades[str(p.number)]}" for p in k.kpis if str(p.number) in grades)
    pts = rec.get("points")
    return f"{text}  points {pts['total']}/{pts['max_total']}" if pts else text


def _failure(rec: dict) -> str:
    detail = "; ".join(rec.get("flags") or [])
    return f"{rec.get('reason')} ({detail})" if detail else str(rec.get("reason"))


def _method_line(rec: dict | None, k) -> str:
    if rec is None:
        return "not run"
    return _levels(rec, k) if rec.get("ok") else f"failed: {_failure(rec)}"


def run_demo(rows: list, k, scorers: dict[str, tuple[Callable, object]], gold: pd.DataFrame | None, out=print) -> None:
    codes = report.agent_codes([r.agent for r in rows])
    recs = {}
    for method, (scorer, path) in scorers.items():
        run_scoring.score_calls(rows, method, path, scorer, base={"method": method, "run": "demo", "kb_fingerprint": k.fingerprint})
        recs[method] = results.load(path)
    methods = ["B1"] + [m for m in scorers if m != "B1"]
    for row in rows:
        out(f"1. Call  id={row.id}  agent={codes[row.agent]}")
        b1 = recs.get("B1", {}).get(row.id)
        feats = (b1 or {}).get("features")
        out(f"2. Audio  duration {feats['duration_sec']} s" if b1 and b1.get("ok") and feats
            else f"2. Audio  audio not usable: {_failure(b1) if b1 else 'B1 not run'}")
        for n, m in enumerate(methods, 3):
            out(f"{n}. {m}  {_method_line(recs.get(m, {}).get(row.id), k)}")
            if m == "B1" and feats:
                out(f"   features: {feats}")
        g = gold[gold["Id"] == row.id] if gold is not None else None
        if g is not None and len(g):
            g = g.iloc[0]
            out("Human grade  " + " ".join(f"kpi_{p.number}={g[f'kpi_{p.number}']}" for p in k.kpis if g.get(f"kpi_{p.number}")))
        else:
            out("Human grade: not graded yet")
