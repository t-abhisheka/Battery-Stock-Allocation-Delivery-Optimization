import math

import pytest

from src.evaluation.metrics import (
    bootstrap_ci,
    confusion,
    kpi_metrics,
    majority_levels,
    total_metrics,
)

LV3 = ("Poor", "Satisfied", "Excellent")
LV2 = ("Poor", "Good")


def test_perfect_agreement():
    m = kpi_metrics(["Poor", "Satisfied", "Excellent"] * 2, ["Poor", "Satisfied", "Excellent"] * 2, LV3)
    assert m["n"] == 6 and m["accuracy"] == 1 and m["kappa"] == 1 and m["macro_f1"] == 1


def test_macro_f1_two_levels_perfect():
    assert kpi_metrics(["Poor", "Good"], ["Poor", "Good"], LV2)["macro_f1"] == 1


def test_macro_f1_partial():
    # Poor: P=1 R=.5 F1=2/3; Satisfied: P=.5 R=1 F1=2/3; absent labels ignored
    m = kpi_metrics(["Poor", "Poor", "Satisfied"], ["Poor", "Satisfied", "Satisfied"], LV3)
    assert m["macro_f1"] == pytest.approx(2 / 3)


def test_one_class_gold_gives_nan_kappa():
    assert math.isnan(kpi_metrics(["Satisfied"] * 5, ["Satisfied"] * 4 + ["Poor"], LV3)["kappa"])


def test_too_few_rows_gives_nan_kappa():
    assert math.isnan(kpi_metrics(["Poor"], ["Poor"], LV3)["kappa"])


def test_na_excluded_from_kappa_but_counts_in_accuracy():
    m = kpi_metrics(["N/A", "Poor", "Satisfied"], ["Poor", "Poor", "Satisfied"], LV3)
    assert m["accuracy"] == pytest.approx(2 / 3) and m["kappa"] == 1


def test_fail_recall():
    m = kpi_metrics(["Poor", "Poor", "Satisfied"], ["Poor", "Satisfied", "Satisfied"], LV3)
    assert m["fail_recall"] == 0.5 and m["fail_precision"] == 1


def test_fail_undefined_is_nan():
    m = kpi_metrics(["Satisfied", "Satisfied"], ["Satisfied", "Satisfied"], LV3)
    assert math.isnan(m["fail_recall"]) and math.isnan(m["fail_precision"])


def test_linear_kappa_two_level_is_cohen():
    # gold P,P,G,G ; pred P,G,G,G -> po=.75, pe=.5*.25+.5*.75=.5, kappa=.5
    m = kpi_metrics(["Poor", "Poor", "Good", "Good"], ["Poor", "Good", "Good", "Good"], LV2)
    assert m["kappa"] == pytest.approx(0.5)


def test_linear_kappa_three_level_adjacent_vs_far():
    # one adjacent miss is penalised less than one far miss
    gold = ["Poor", "Satisfied", "Excellent", "Poor"]
    near = kpi_metrics(gold, ["Poor", "Satisfied", "Satisfied", "Poor"], LV3)["kappa"]
    far = kpi_metrics(gold, ["Poor", "Satisfied", "Poor", "Poor"], LV3)["kappa"]
    assert near > far


def test_confusion_layout():
    df = confusion(["Poor", "Poor", "N/A"], ["Poor", "Satisfied", "N/A"], LV3)
    assert list(df.index) == ["gold:Poor", "gold:Satisfied", "gold:Excellent", "gold:N/A"]
    assert list(df.columns) == ["pred:Poor", "pred:Satisfied", "pred:Excellent", "pred:N/A"]
    assert df.loc["gold:Poor", "pred:Poor"] == 1
    assert df.loc["gold:Poor", "pred:Satisfied"] == 1
    assert df.loc["gold:N/A", "pred:N/A"] == 1


def test_total_metrics():
    assert total_metrics([7, 5], [6, 5]) == {"exact": 0.5, "mae": 0.5}


def test_bootstrap_is_reproducible_and_brackets_value():
    ids = [str(i) for i in range(20)]
    vals = {i: float(int(i) % 2) for i in ids}

    def stat(sample):
        return sum(vals[i] for i in sample) / len(sample)

    a = bootstrap_ci(ids, stat)
    assert a == bootstrap_ci(ids, stat)
    assert a[0] <= stat(ids) <= a[1]


def test_bootstrap_all_nan():
    lo, hi = bootstrap_ci(["a", "b"], lambda s: float("nan"))
    assert math.isnan(lo) and math.isnan(hi)


def test_majority_levels():
    grades = [{1: "Poor", 2: "Good"}, {1: "Poor", 2: "Bad"}, {1: "Excellent"}]
    # KPI 2 ties Bad/Good -> the level listed first wins, not the alphabetical one
    lv = {1: ("Poor", "Satisfied", "Excellent"), 2: ("Good", "Bad")}
    assert majority_levels(grades, lv) == {1: "Poor", 2: "Good"}
