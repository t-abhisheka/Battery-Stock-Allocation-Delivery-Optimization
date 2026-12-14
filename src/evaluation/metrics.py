"""Agreement metrics between one method's KPI level labels and the human gold
labels. Pure functions over plain lists; no pipeline imports.

Levels are ordinal (first level = failing); "N/A" is a separate class.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

NA = "N/A"


def _kappa(gold, pred, levels) -> float:
    # Linear weights on level indices. For two levels this equals plain
    # Cohen's kappa, so one code path serves both.
    idx = {lv: i for i, lv in enumerate(levels)}
    pairs = [(idx[g], idx[p]) for g, p in zip(gold, pred) if g in idx and p in idx]
    if len(pairs) < 2:
        return float("nan")
    g, p = zip(*pairs)
    if len(set(g)) < 2 or len(set(p)) < 2:
        return float("nan")
    return float(cohen_kappa_score(g, p, weights="linear"))


def kpi_metrics(gold: list[str], pred: list[str], levels: tuple[str, ...]) -> dict:
    n = len(gold)
    fail = levels[0]
    tp = sum(g == fail and p == fail for g, p in zip(gold, pred))
    n_pred, n_gold = sum(p == fail for p in pred), sum(g == fail for g in gold)
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / n if n else float("nan"),
        "kappa": _kappa(gold, pred, levels),
        "macro_f1": float(f1_score(gold, pred, labels=[l for l in [*levels, NA] if l in {*gold, *pred}], average="macro", zero_division=0)) if n else float("nan"),
        "fail_precision": tp / n_pred if n_pred else float("nan"),
        "fail_recall": tp / n_gold if n_gold else float("nan"),
    }


def confusion(gold: list[str], pred: list[str], levels: tuple[str, ...]) -> pd.DataFrame:
    labels = [*levels, NA]
    m = confusion_matrix(gold, pred, labels=labels)
    return pd.DataFrame(m, index=[f"gold:{l}" for l in labels], columns=[f"pred:{l}" for l in labels])


def total_metrics(gold: list[int], pred: list[int]) -> dict:
    n = len(gold)
    return {
        "exact": sum(g == p for g, p in zip(gold, pred)) / n,
        "mae": sum(abs(g - p) for g, p in zip(gold, pred)) / n,
    }


def bootstrap_ci(ids: list[str], stat: Callable[[list[str]], float], n: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        v = stat([ids[i] for i in rng.integers(0, len(ids), len(ids))])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def majority_levels(gold_grades: list[dict[int, str]]) -> dict[int, str]:
    out = {}
    for kpi in sorted({k for g in gold_grades for k in g}):
        counts = Counter(g[kpi] for g in gold_grades if kpi in g)
        # Ties: level order is not available here, so the label that sorts first wins.
        out[kpi] = min(counts, key=lambda lv: (-counts[lv], lv))
    return out
