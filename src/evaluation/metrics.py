"""Scoring-accuracy and tone-classification metrics for comparing a
method's predictions against the human gold set (data/gold/gold_scores.csv).

Covers the metrics in PROJECT_STRUCTURE_AND_ARCHITECTURE.md section 4:
- MAE (total score and per rubric criterion)
- Spearman rank correlation (does the method rank calls the way a human
  would, even if its absolute scores are off)
- Weighted Cohen's kappa (chance-corrected agreement on the ordinal total
  score — the standard metric for "how close is close enough" scoring
  tasks, same family used for essay-score agreement)
- Tone accuracy / macro-F1 / confusion matrix

Every function takes plain sequences, independent of the rest of the
pipeline, so the same functions evaluate any method (B1/B2/M1/M2/M3)
against the same gold set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from src.rubric import RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]
TONE_LABELS = ("friendly", "neutral", "aggressive")


def _check_same_length(predicted, gold) -> None:
    if len(predicted) != len(gold):
        raise ValueError(f"predicted and gold must be the same length ({len(predicted)} vs {len(gold)})")


def mae(predicted, gold) -> float:
    _check_same_length(predicted, gold)
    if len(predicted) == 0:
        return float("nan")
    predicted = np.asarray(predicted, dtype=float)
    gold = np.asarray(gold, dtype=float)
    return float(np.mean(np.abs(predicted - gold)))


def mae_per_criterion(predicted_breakdowns: list[dict], gold_breakdowns: list[dict]) -> dict[str, float]:
    _check_same_length(predicted_breakdowns, gold_breakdowns)
    return {
        name: mae(
            [p.get(name, 0) for p in predicted_breakdowns],
            [g.get(name, 0) for g in gold_breakdowns],
        )
        for name in CRITERION_NAMES
    }


def spearman_correlation(predicted, gold) -> tuple[float, float]:
    """Returns (rho, p_value). nan for either if there's too little data or
    no variance in one of the series — spearmanr is undefined there."""
    _check_same_length(predicted, gold)
    predicted = np.asarray(predicted, dtype=float)
    gold = np.asarray(gold, dtype=float)
    if len(predicted) < 2 or np.all(predicted == predicted[0]) or np.all(gold == gold[0]):
        return float("nan"), float("nan")
    rho, p_value = spearmanr(predicted, gold)
    return float(rho), float(p_value)


def weighted_kappa(predicted, gold, weights: str = "linear") -> float:
    """Cohen's kappa with ordinal weighting ('linear' or 'quadratic')
    between two integer-score raters (e.g. a method's total score vs the
    human gold total score)."""
    _check_same_length(predicted, gold)
    if len(predicted) == 0:
        return float("nan")
    predicted_int = np.round(np.asarray(predicted, dtype=float)).astype(int)
    gold_int = np.round(np.asarray(gold, dtype=float)).astype(int)
    return float(cohen_kappa_score(gold_int, predicted_int, weights=weights))


def tone_accuracy(predicted_tones, gold_tones) -> float:
    _check_same_length(predicted_tones, gold_tones)
    if len(predicted_tones) == 0:
        return float("nan")
    return float(accuracy_score(gold_tones, predicted_tones))


def tone_macro_f1(predicted_tones, gold_tones, labels=TONE_LABELS) -> float:
    _check_same_length(predicted_tones, gold_tones)
    if len(predicted_tones) == 0:
        return float("nan")
    return float(f1_score(gold_tones, predicted_tones, labels=list(labels), average="macro", zero_division=0))


def tone_confusion_matrix(predicted_tones, gold_tones, labels=TONE_LABELS) -> pd.DataFrame:
    matrix = confusion_matrix(gold_tones, predicted_tones, labels=list(labels))
    return pd.DataFrame(matrix, index=[f"gold:{label}" for label in labels], columns=[f"pred:{label}" for label in labels])


@dataclass
class MethodEvaluation:
    method_name: str
    n_calls: int
    total_mae: float
    per_criterion_mae: dict[str, float]
    total_spearman_rho: float
    total_spearman_p: float
    total_weighted_kappa: float
    customer_tone_accuracy: float
    customer_tone_macro_f1: float
    agent_tone_accuracy: float
    agent_tone_macro_f1: float


def evaluate_method(gold: pd.DataFrame, predicted: pd.DataFrame, method_name: str) -> MethodEvaluation:
    """gold and predicted must be aligned row-for-row (same calls, same
    order) and each contain a TotalScore column and one column per rubric
    criterion name. CustomerTone/AgentTone are optional on `predicted` —
    a method that never classifies tone at all (e.g. the audio-only B1
    baseline) gets nan tone metrics instead of an error."""
    if len(gold) != len(predicted):
        raise ValueError(f"gold and predicted must cover the same calls ({len(gold)} vs {len(predicted)})")

    rho, p_value = spearman_correlation(predicted["TotalScore"], gold["TotalScore"])
    predicted_breakdowns = predicted[CRITERION_NAMES].to_dict("records")
    gold_breakdowns = gold[CRITERION_NAMES].to_dict("records")

    has_tone = "CustomerTone" in predicted.columns and "AgentTone" in predicted.columns
    if has_tone:
        customer_tone_accuracy = tone_accuracy(predicted["CustomerTone"], gold["CustomerTone"])
        customer_tone_macro_f1 = tone_macro_f1(predicted["CustomerTone"], gold["CustomerTone"])
        agent_tone_accuracy = tone_accuracy(predicted["AgentTone"], gold["AgentTone"])
        agent_tone_macro_f1 = tone_macro_f1(predicted["AgentTone"], gold["AgentTone"])
    else:
        customer_tone_accuracy = customer_tone_macro_f1 = float("nan")
        agent_tone_accuracy = agent_tone_macro_f1 = float("nan")

    return MethodEvaluation(
        method_name=method_name,
        n_calls=len(gold),
        total_mae=mae(predicted["TotalScore"], gold["TotalScore"]),
        per_criterion_mae=mae_per_criterion(predicted_breakdowns, gold_breakdowns),
        total_spearman_rho=rho,
        total_spearman_p=p_value,
        total_weighted_kappa=weighted_kappa(predicted["TotalScore"], gold["TotalScore"]),
        customer_tone_accuracy=customer_tone_accuracy,
        customer_tone_macro_f1=customer_tone_macro_f1,
        agent_tone_accuracy=agent_tone_accuracy,
        agent_tone_macro_f1=agent_tone_macro_f1,
    )
