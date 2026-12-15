"""Compare scoring methods with the human grades.

Reads the human grades CSV (`gold_columns`), joins them with each method's
JSONL result file, and builds the comparison tables in `evaluate_all`.
Tables hold only Ids, method names, KPI names and numbers.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from typing import get_args

from src import config, prompts, results
from src.evaluation.metrics import bootstrap_ci, confusion, kpi_metrics, majority_levels, total_metrics
from src.scoring.knowledge import Knowledge, load_knowledge
from src.scoring.points import score

NAN = float("nan")
NA = "N/A"
TONES = ("customer_tone", "agent_tone")


class GoldError(Exception):
    pass


def gold_columns(k: Knowledge) -> list[str]:
    return ["Id", *[f"kpi_{p.number}" for p in k.kpis], "do_not_score", "special_cases", *TONES]


def write_gold_template(path: Path, k: Knowledge) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=gold_columns(k)).to_csv(path, index=False)


def load_gold(path: Path, k: Knowledge) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in gold_columns(k) if c not in df.columns]
    if missing:
        raise GoldError(f"{Path(path).name} is missing column(s): {', '.join(missing)}")
    df = df.apply(lambda c: c.str.strip())  # every cell, so later comparisons are exact
    if df["Id"].duplicated().any():
        raise GoldError(f"Id {df['Id'][df['Id'].duplicated()].iloc[0]} appears twice.")
    allowed_tones = get_args(prompts.TONES)
    for col in TONES:
        df[col] = df[col].str.lower()
        for _, row in df.iterrows():
            if row[col] and row[col] not in allowed_tones:
                raise GoldError(f"Id {row['Id']}: {col} is '{row[col]}'. Allowed: {', '.join(allowed_tones)} (or blank).")
    df["do_not_score"] = df["do_not_score"].where(~df["do_not_score"].str.lower().isin(["", "none"]), "none")
    flags = [s.flag for s in k.specials]
    for _, row in df.iterrows():
        if row["do_not_score"] != "none" and row["do_not_score"] not in k.do_not_score:
            raise GoldError(f"Id {row['Id']}: do_not_score is '{row['do_not_score']}'. Allowed: none, {', '.join(k.do_not_score)}.")
        for f in (x.strip() for x in row["special_cases"].split(";") if x.strip()):
            if f not in flags:
                raise GoldError(f"Id {row['Id']}: special_cases has '{f}'. Allowed: {', '.join(flags)}.")
        for p in k.kpis:
            cell, allowed = row[f"kpi_{p.number}"], (*p.levels, NA)
            if cell == "" and row["do_not_score"] != "none":
                continue
            if cell not in allowed:
                raise GoldError(f"Id {row['Id']}: kpi_{p.number} is '{cell}'. Allowed: {', '.join(allowed)}.")
    return df


def check_leakage(gold_ids: list[str], k: Knowledge) -> list[str]:
    texts = [k.guide, *[text for _, text in k.reference]]
    return [i for i in gold_ids if any(re.search(rf"\b{re.escape(i)}\b", t) for t in texts)]


def check_fingerprints(methods: dict[str, dict[str, dict]], k: Knowledge) -> list[str]:
    return [m for m, recs in methods.items() if any(r.get("kb_fingerprint") != k.fingerprint for r in recs.values())]


def _mean(xs) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def _ci(ids: list[str], stat) -> tuple[float, float]:
    return bootstrap_ci(ids, stat) if ids else (NAN, NAN)


def _mean_acc(hit: dict, kpis: list[int], sample: list[str]) -> float:
    return _mean([_mean([float(hit[n][i]) for i in sample if i in hit[n]]) for n in kpis])


def _fast_kappa(gold, pred, levels) -> float:
    """Same value as metrics.kpi_metrics()["kappa"] (linear weights), without sklearn: it runs 1000 times per KPI."""
    idx = {lv: i for i, lv in enumerate(levels)}
    pairs = [(idx[g], idx[p]) for g, p in zip(gold, pred) if g in idx and p in idx]
    if len(pairs) < 2:
        return NAN
    g, p = np.array(pairs).T
    if len(set(g)) < 2:
        return NAN
    obs = np.zeros((len(levels), len(levels)))
    np.add.at(obs, (g, p), 1)
    exp = np.outer(obs.sum(1), obs.sum(0)) / len(g)
    w = np.abs(np.subtract.outer(range(len(levels)), range(len(levels))))
    return float(1 - (w * obs).sum() / (w * exp).sum())


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _tone(ok: dict, G: dict, field: str) -> tuple[float, float]:
    ids = [i for i in ok if i in G and G[i][field] and ok[i].get(field)]
    if not ids:
        return NAN, NAN
    g, p = [G[i][field] for i in ids], [str(ok[i][field]) for i in ids]
    return _mean([a == b for a, b in zip(g, p)]), float(f1_score(g, p, average="macro", zero_division=0))


def evaluate_all(gold: pd.DataFrame, methods: dict[str, dict[str, dict]], k: Knowledge,
                 second_grader: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    levels = {p.number: p.levels for p in k.kpis}
    G = gold.set_index("Id").to_dict("index")
    scored = sorted(i for i, r in G.items() if r["do_not_score"] == "none")
    gg = {i: {n: G[i][f"kpi_{n}"] for n in levels} for i in scored}
    specials = {i: [s.strip() for s in G[i]["special_cases"].split(";") if s.strip()] for i in scored}

    def kpi_row(name, n, ids, pred):
        r = kpi_metrics([gg[i][n] for i in ids], [pred[i] for i in ids], levels[n])
        hit = {i: gg[i][n] == pred[i] for i in ids}
        lo, hi = _ci(ids, lambda s: _mean([float(hit[i]) for i in s]))
        return {"method": name, "kpi": f"kpi_{n}", **r, "accuracy_lo": lo, "accuracy_hi": hi}

    summary, per_kpi, tables, prep = [], [], {}, {}
    for name, recs in methods.items():
        ok = {i: r for i, r in recs.items() if r.get("ok")}
        ids = [i for i in scored if i in ok and ok[i]["do_not_score"] == "none"]
        # B1 grades audio KPIs only; KPIs with no common calls are skipped
        preds = {n: {i: ok[i]["grades"][str(n)] for i in ids if str(n) in ok[i]["grades"]} for n in levels}
        preds = {n: p for n, p in preds.items() if p}
        kpis = sorted(preds)
        hit = {n: {i: gg[i][n] == p for i, p in preds[n].items()} for n in kpis}
        prep[name] = (ids, hit, kpis)
        rows = [kpi_row(name, n, list(preds[n]), preds[n]) for n in kpis]
        per_kpi += rows
        for n in kpis:
            i_n = list(preds[n])
            tables[f"confusion_{name}_kpi_{n}"] = confusion([gg[i][n] for i in i_n], [preds[n][i] for i in i_n], levels[n])

        tids = [i for i in ids if ok[i].get("points")]
        tot = (total_metrics([score(k, gg[i], specials[i])["total"] for i in tids], [ok[i]["points"]["total"] for i in tids])
               if tids else {"exact": NAN, "mae": NAN})
        both = [i for i in ok if i in G]
        lo, hi = _ci(ids, lambda s: _mean_acc(hit, kpis, s))
        tp = {i: (score(k, gg[i], specials[i])["total"], ok[i]["points"]["total"]) for i in tids}
        tstat = lambda m: lambda s: total_metrics([tp[i][0] for i in s], [tp[i][1] for i in s])[m]
        ex_lo, ex_hi = _ci(tids, tstat("exact"))
        mae_lo, mae_hi = _ci(tids, tstat("mae"))
        # B1 never judges do-not-score, so its agreement is undefined
        dd = {} if name.startswith("B1_") else {i: (G[i]["do_not_score"] != "none") == (ok[i]["do_not_score"] != "none") for i in both}
        dns_lo, dns_hi = _ci(list(dd), lambda s: _mean([float(dd[i]) for i in s]))
        kap = lambda s: _mean([_fast_kappa([gg[i][n] for i in s if i in preds[n]], [preds[n][i] for i in s if i in preds[n]], levels[n]) for n in kpis])
        kap_lo, kap_hi = _ci(ids, kap)
        summary.append({
            "method": name, "N": len(ids), "failure_rate": sum(not r.get("ok") for r in recs.values()) / len(recs) if recs else NAN,
            "mean_accuracy": _mean_acc(hit, kpis, ids), "mean_accuracy_lo": lo, "mean_accuracy_hi": hi,
            "mean_kappa": _mean([r["kappa"] for r in rows]), "mean_kappa_lo": kap_lo, "mean_kappa_hi": kap_hi,
            "total_exact": tot["exact"], "total_exact_lo": ex_lo, "total_exact_hi": ex_hi,
            "total_mae": tot["mae"], "total_mae_lo": mae_lo, "total_mae_hi": mae_hi,
            "dns_agreement": _mean(dd.values()), "dns_agreement_lo": dns_lo, "dns_agreement_hi": dns_hi,
            **{f"{t}_{m}": v for t in TONES for m, v in zip(("accuracy", "macro_f1"), _tone(ok, G, t))},
        })

    maj = majority_levels([gg[i] for i in scored], levels)
    per_kpi += [kpi_row("Majority", n, scored, {i: maj[n] for i in scored}) for n in levels if n in maj]
    if second_grader is not None:
        H = second_grader.set_index("Id").to_dict("index")
        both = [i for i in scored if i in H and H[i]["do_not_score"] == "none"]
        h_rows = [kpi_row("Human2", n, both, {i: H[i][f"kpi_{n}"] for i in both}) for n in levels]
        per_kpi += h_rows
        h_preds = {n: {i: H[i][f"kpi_{n}"] for i in both} for n in levels}
        h_hit = {n: {i: gg[i][n] == h_preds[n][i] for i in both} for n in levels}
        h_kpis = list(levels)
        a_lo, a_hi = _ci(both, lambda s: _mean_acc(h_hit, h_kpis, s))
        k_lo, k_hi = _ci(both, lambda s: _mean([_fast_kappa([gg[i][n] for i in s], [h_preds[n][i] for i in s], levels[n]) for n in h_kpis]))
        summary.append({
            "method": "Human2", "N": len(both), "mean_accuracy": _mean_acc(h_hit, h_kpis, both), "mean_accuracy_lo": a_lo,
            "mean_accuracy_hi": a_hi, "mean_kappa": _mean([r["kappa"] for r in h_rows]), "mean_kappa_lo": k_lo, "mean_kappa_hi": k_hi,
        })

    diffs = []
    m1s = [m for m in methods if m.startswith("M1_")]
    for a in m1s:
        for b in (m for m in methods if m not in m1s):
            ids = sorted(set(prep[a][0]) & set(prep[b][0]))
            ks = sorted(set(prep[a][2]) & set(prep[b][2]))
            stat = lambda s: _mean_acc(prep[a][1], ks, s) - _mean_acc(prep[b][1], ks, s)  # one stat: same resamples
            lo, hi = _ci(ids, stat)
            diffs.append({"method": a, "other": b, "N": len(ids), "difference": stat(ids), "lo": lo, "hi": hi})

    dis_cols = ["Id", "kpi", "B1", "M1"]
    b1 = next((m for m in methods if m.startswith("B1_")), None)
    dis = []
    if b1 and m1s:
        rb, rm = methods[b1], methods[m1s[0]]
        for i in sorted(rb):
            if rb[i].get("ok") and rm.get(i, {}).get("ok"):
                dis += [{"Id": i, "kpi": f"kpi_{n}", "B1": g, "M1": rm[i]["grades"][n]}
                        for n, g in rb[i]["grades"].items() if n in rm[i]["grades"] and rm[i]["grades"][n] != g]
    return {"summary": pd.DataFrame(summary), "per_kpi": pd.DataFrame(per_kpi),
            "differences": pd.DataFrame(diffs, columns=["method", "other", "N", "difference", "lo", "hi"]),
            "disagreements": pd.DataFrame(dis, columns=dis_cols), **tables}


def evaluate(kb: str | None, gold_path: Path, result_paths: list[Path], second_path: Path | None = None) -> dict:
    k = load_knowledge(config.knowledge_dir(kb))
    gold = load_gold(gold_path, k)
    second = load_gold(second_path, k) if second_path else None
    methods = {p.stem: results.load(p) for p in sorted(result_paths)}
    if bad := check_fingerprints(methods, k):
        raise SystemExit(f"These result files were made with a different knowledge base: {', '.join(bad)}. Delete the file or use a new --run, then score again.")
    if leaked := check_leakage(list(gold["Id"]), k):
        raise SystemExit(f"Graded call Ids appear in the knowledge base text: {', '.join(leaked)}. Remove them first.")
    tables = evaluate_all(gold, methods, k, second)
    out = config.REPORTS_DIR / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=name.startswith("confusion_"))
    return tables
