import json
import math

import pandas as pd
import pytest

from src.evaluation.run_experiments import (
    GOLD_COLUMNS,
    _load_predictions,
    run_experiments,
    write_gold_template,
)
from src.rubric import RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]


def _breakdown(score: int) -> dict[str, int]:
    return {name: score for name in CRITERION_NAMES}


def _write_gold(path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _gold_row(call_id: str, total: int, tone: str = "friendly") -> dict:
    row = {name: 2 for name in CRITERION_NAMES}
    row["Id"] = call_id
    row["TotalScore"] = total
    row["CustomerTone"] = tone
    row["AgentTone"] = tone
    return row


def test_write_gold_template_has_expected_headers(tmp_path):
    path = tmp_path / "gold_scores.csv"
    write_gold_template(path)
    df = pd.read_csv(path)
    assert list(df.columns) == GOLD_COLUMNS
    assert len(df) == 0


def test_load_predictions_expands_json_breakdown_and_renames_total(tmp_path):
    path = tmp_path / "hybrid_test.csv"
    df = pd.DataFrame(
        {
            "Id": ["1", "2"],
            "HybridScoreBreakdown": [json.dumps(_breakdown(3)), json.dumps(_breakdown(1))],
            "HybridTotalScore": [33, 11],
            "CustomerTone": ["friendly", "neutral"],
            "AgentTone": ["neutral", "aggressive"],
        }
    )
    df.to_csv(path, index=False)

    predicted = _load_predictions(path, "M3")
    assert list(predicted["Id"]) == ["1", "2"]
    assert list(predicted["TotalScore"]) == [33, 11]
    assert predicted.loc[0, "greeting_and_introduction"] == 3
    assert list(predicted["CustomerTone"]) == ["friendly", "neutral"]


def test_load_predictions_drops_unscored_rows(tmp_path):
    path = tmp_path / "baseline_test.csv"
    df = pd.DataFrame(
        {
            "Id": ["1", "2"],
            "BaselineScoreBreakdown": [json.dumps(_breakdown(1)), None],
            "BaselineTotalScore": [11, None],
        }
    )
    df.to_csv(path, index=False)

    predicted = _load_predictions(path, "B1")
    assert list(predicted["Id"]) == ["1"]


def test_load_predictions_b1_has_no_tone_columns(tmp_path):
    path = tmp_path / "baseline_test.csv"
    df = pd.DataFrame({"Id": ["1"], "BaselineScoreBreakdown": [json.dumps(_breakdown(2))], "BaselineTotalScore": [22]})
    df.to_csv(path, index=False)

    predicted = _load_predictions(path, "B1")
    assert "CustomerTone" not in predicted.columns
    assert "AgentTone" not in predicted.columns


def test_load_predictions_missing_columns_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Id": ["1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        _load_predictions(path, "M1")


def test_run_experiments_end_to_end_three_methods(tmp_path):
    gold_path = tmp_path / "gold_scores.csv"
    _write_gold(gold_path, [_gold_row("1", 22, "friendly"), _gold_row("2", 11, "neutral"), _gold_row("3", 33, "aggressive")])

    input_path = tmp_path / "hybrid_test.csv"
    df = pd.DataFrame(
        {
            "Id": ["1", "2", "3"],
            "BaselineScoreBreakdown": [json.dumps(_breakdown(0)) for _ in range(3)],
            "BaselineTotalScore": [0, 0, 0],
            "ScoreBreakdown": [json.dumps(_breakdown(2)) for _ in range(3)],
            "TotalScore": [22, 10, 30],
            "CustomerTone": ["friendly", "neutral", "friendly"],
            "AgentTone": ["friendly", "neutral", "friendly"],
            "HybridScoreBreakdown": [json.dumps(_breakdown(2)) for _ in range(3)],
            "HybridTotalScore": [22, 12, 32],
        }
    )
    df.to_csv(input_path, index=False)

    method_sources = {"B1": input_path, "M1": input_path, "M3": input_path}
    summary_df, per_criterion_df = run_experiments(gold_path, method_sources)

    assert set(summary_df["Method"]) == {"B1", "M1", "M3"}
    assert all(summary_df["N"] == 3)
    # B1 predicts total=0 for everything, so it has no tone columns -> NaN/None in the table.
    b1_row = summary_df[summary_df["Method"] == "B1"].iloc[0]
    assert b1_row["Customer tone acc"] is None or math.isnan(b1_row["Customer tone acc"])
    m1_row = summary_df[summary_df["Method"] == "M1"].iloc[0]
    assert m1_row["Customer tone acc"] is not None
    assert set(per_criterion_df["Method"]) == {"B1", "M1", "M3"}
    assert set(per_criterion_df["Criterion"]) == set(CRITERION_NAMES)


def test_run_experiments_missing_gold_column_raises(tmp_path):
    gold_path = tmp_path / "gold_scores.csv"
    pd.DataFrame({"Id": ["1"]}).to_csv(gold_path, index=False)
    with pytest.raises(ValueError):
        run_experiments(gold_path, {})


def test_load_predictions_b2_has_no_breakdown_columns_but_has_total(tmp_path):
    path = tmp_path / "naive_test.csv"
    pd.DataFrame({"Id": ["1", "2"], "NaiveTotalScore": [20, 15], "NaiveNotes": ["a", "b"]}).to_csv(path, index=False)

    predicted = _load_predictions(path, "B2")
    assert list(predicted["TotalScore"]) == [20, 15]
    assert "CustomerTone" not in predicted.columns
    assert all(math.isnan(predicted.loc[0, name]) for name in CRITERION_NAMES)


def test_run_experiments_includes_b2_with_nan_per_criterion_mae(tmp_path):
    gold_path = tmp_path / "gold_scores.csv"
    _write_gold(gold_path, [_gold_row("1", 22), _gold_row("2", 11)])

    naive_path = tmp_path / "naive_test.csv"
    pd.DataFrame({"Id": ["1", "2"], "NaiveTotalScore": [20, 10], "NaiveNotes": ["a", "b"]}).to_csv(naive_path, index=False)

    summary_df, per_criterion_df = run_experiments(gold_path, {"B2": naive_path})

    assert list(summary_df["Method"]) == ["B2"]
    assert summary_df.iloc[0]["N"] == 2
    assert summary_df.iloc[0]["Total MAE"] == pytest.approx(1.5)
    b2_criteria = per_criterion_df[per_criterion_df["Method"] == "B2"]
    assert all(math.isnan(v) for v in b2_criteria["MAE"])


def test_run_experiments_skips_method_with_no_overlap(tmp_path):
    gold_path = tmp_path / "gold_scores.csv"
    _write_gold(gold_path, [_gold_row("1", 22)])

    input_path = tmp_path / "m1_only.csv"
    pd.DataFrame(
        {
            "Id": ["999"],  # no overlap with gold
            "ScoreBreakdown": [json.dumps(_breakdown(2))],
            "TotalScore": [22],
            "CustomerTone": ["friendly"],
            "AgentTone": ["friendly"],
        }
    ).to_csv(input_path, index=False)

    summary_df, per_criterion_df = run_experiments(gold_path, {"M1": input_path})
    assert summary_df.empty
    assert per_criterion_df.empty
