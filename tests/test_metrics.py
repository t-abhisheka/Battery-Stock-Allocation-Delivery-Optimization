import math

import pandas as pd
import pytest

from src.evaluation.metrics import (
    CRITERION_NAMES,
    evaluate_method,
    mae,
    mae_per_criterion,
    spearman_correlation,
    tone_accuracy,
    tone_confusion_matrix,
    tone_macro_f1,
    weighted_kappa,
)


def test_mae_basic():
    assert mae([1, 2, 3], [1, 2, 3]) == 0.0
    assert mae([5, 5], [0, 0]) == 5.0


def test_mae_length_mismatch_raises():
    with pytest.raises(ValueError):
        mae([1, 2], [1])


def test_mae_empty_is_nan():
    assert math.isnan(mae([], []))


def test_mae_per_criterion_averages_each_criterion_independently():
    predicted = [{name: 2 for name in CRITERION_NAMES}, {name: 4 for name in CRITERION_NAMES}]
    gold = [{name: 2 for name in CRITERION_NAMES}, {name: 2 for name in CRITERION_NAMES}]
    result = mae_per_criterion(predicted, gold)
    assert set(result) == set(CRITERION_NAMES)
    assert all(v == pytest.approx(1.0) for v in result.values())


def test_spearman_perfect_correlation():
    rho, p_value = spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40])
    assert rho == pytest.approx(1.0)
    assert p_value < 0.05


def test_spearman_inverse_correlation():
    rho, _ = spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10])
    assert rho == pytest.approx(-1.0)


def test_spearman_no_variance_is_nan():
    rho, p_value = spearman_correlation([5, 5, 5], [1, 2, 3])
    assert math.isnan(rho)
    assert math.isnan(p_value)


def test_weighted_kappa_perfect_agreement_is_one():
    assert weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)


def test_weighted_kappa_disagreement_is_less_than_one():
    kappa = weighted_kappa([0, 0, 0, 0], [3, 3, 3, 3])
    assert kappa < 1.0


def test_weighted_kappa_empty_is_nan():
    assert math.isnan(weighted_kappa([], []))


def test_tone_accuracy_and_macro_f1():
    predicted = ["friendly", "neutral", "aggressive", "friendly"]
    gold = ["friendly", "neutral", "aggressive", "neutral"]
    assert tone_accuracy(predicted, gold) == pytest.approx(0.75)
    f1 = tone_macro_f1(predicted, gold)
    assert 0.0 < f1 < 1.0


def test_tone_confusion_matrix_shape_and_labels():
    predicted = ["friendly", "neutral"]
    gold = ["friendly", "friendly"]
    matrix = tone_confusion_matrix(predicted, gold)
    assert matrix.shape == (3, 3)
    assert list(matrix.index) == ["gold:friendly", "gold:neutral", "gold:aggressive"]
    assert matrix.loc["gold:friendly", "pred:friendly"] == 1
    assert matrix.loc["gold:friendly", "pred:neutral"] == 1


def test_evaluate_method_end_to_end():
    def _row(total, tone):
        row = {name: 2 for name in CRITERION_NAMES}
        row["TotalScore"] = total
        row["CustomerTone"] = tone
        row["AgentTone"] = tone
        return row

    gold = pd.DataFrame([_row(20, "friendly"), _row(25, "neutral"), _row(10, "aggressive")])
    predicted = pd.DataFrame([_row(22, "friendly"), _row(24, "neutral"), _row(12, "neutral")])

    result = evaluate_method(gold, predicted, "M3")
    assert result.method_name == "M3"
    assert result.n_calls == 3
    assert result.total_mae == pytest.approx((2 + 1 + 2) / 3)
    assert set(result.per_criterion_mae) == set(CRITERION_NAMES)
    assert result.agent_tone_accuracy == pytest.approx(2 / 3)


def test_evaluate_method_mismatched_length_raises():
    def _row(total, tone):
        row = {name: 2 for name in CRITERION_NAMES}
        row["TotalScore"] = total
        row["CustomerTone"] = tone
        row["AgentTone"] = tone
        return row

    gold = pd.DataFrame([_row(20, "friendly")])
    predicted = pd.DataFrame([_row(20, "friendly"), _row(20, "friendly")])
    with pytest.raises(ValueError):
        evaluate_method(gold, predicted, "M3")
