"""Runs every implemented scoring method against the human gold set and
produces a side-by-side comparison table (MAE, Spearman, weighted kappa,
tone accuracy/macro-F1) using evaluation/metrics.py.

B1 (rule-based baseline), M1 (LLM rubric scoring) and M3 (hybrid) all come
from a single hybrid_*.csv (chaining transcribe -> score-baseline ->
score-hybrid). B2 (naive LLM prompt) and M2 (transcribe-then-score) are
produced separately by `score-naive`/`score-transcribe-then-score` (they're
not part of the real pipeline — see gemini_client.py's module docstring —
so they're not in hybrid_*.csv). The A1 (cheap vs. strong model) and A2
(repeat-run consistency) ablations are just re-runs of an existing method
with a different model/seed, so they need no new code here — just running
one of the methods above twice and comparing the two result CSVs.

Default usage:

    python -m src.evaluation.run_experiments --gold data/gold/gold_scores.csv

which reads the latest hybrid_*.csv (or baseline_*.csv, for B1/M1 only) for
B1/M1/M3, and the latest naive_*.csv/m2_*.csv (if present) for B2/M2, all
from data/samples, automatically.

The gold CSV is a flat, human-filled spreadsheet: one row per call, with
an Id column matching the pipeline's call Id, one column per rubric
criterion (src/rubric.py), a TotalScore column, and CustomerTone/AgentTone
columns. --write-gold-template writes an empty one with the right headers.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from src import config
from src.evaluation.metrics import CRITERION_NAMES, evaluate_method
from src.logging_setup import setup_logging

logger = setup_logging()

GOLD_COLUMNS = ["Id"] + CRITERION_NAMES + ["TotalScore", "CustomerTone", "AgentTone"]

# method_name -> (score_breakdown_col, total_col, customer_tone_col, agent_tone_col).
# A None score_breakdown_col means that method never produces a breakdown
# at all (B2 is a naive "just give me a number" prompt) — its per-criterion
# MAE comes out nan rather than erroring. A None tone column means that
# method never classifies tone at all (B1 is audio-features-only).
METHOD_COLUMN_MAP: dict[str, tuple[str | None, str, str | None, str | None]] = {
    "B1": ("BaselineScoreBreakdown", "BaselineTotalScore", None, None),
    "B2": (None, "NaiveTotalScore", None, None),
    "M1": ("ScoreBreakdown", "TotalScore", "CustomerTone", "AgentTone"),
    "M2": ("M2ScoreBreakdown", "M2TotalScore", "M2CustomerTone", "M2AgentTone"),
    "M3": ("HybridScoreBreakdown", "HybridTotalScore", "CustomerTone", "AgentTone"),
}


def write_gold_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=GOLD_COLUMNS).to_csv(path, index=False)


def _load_predictions(path: Path, method_name: str) -> pd.DataFrame:
    """Normalizes one method's pipeline-output CSV into the
    Id/TotalScore/<criteria>/[CustomerTone/AgentTone] shape
    evaluate_method() expects, expanding its JSON score-breakdown column
    into one column per criterion. Rows with no total score (unscored
    calls) are dropped."""
    score_breakdown_col, total_col, customer_tone_col, agent_tone_col = METHOD_COLUMN_MAP[method_name]
    df = pd.read_csv(path, dtype={"Id": str})
    if total_col not in df.columns or (score_breakdown_col and score_breakdown_col not in df.columns):
        raise ValueError(
            f"{path} has no '{score_breakdown_col}'/'{total_col}' columns — wrong file for method {method_name}?"
        )

    out = pd.DataFrame({"Id": df["Id"], "TotalScore": df[total_col]})
    if score_breakdown_col:
        breakdown = df[score_breakdown_col].apply(lambda raw: json.loads(raw) if pd.notna(raw) else {})
        for name in CRITERION_NAMES:
            out[name] = breakdown.apply(lambda d, n=name: d.get(n))
    else:
        for name in CRITERION_NAMES:
            out[name] = float("nan")
    if customer_tone_col and customer_tone_col in df.columns:
        out["CustomerTone"] = df[customer_tone_col]
    if agent_tone_col and agent_tone_col in df.columns:
        out["AgentTone"] = df[agent_tone_col]
    return out.dropna(subset=["TotalScore"])


def _round_or_none(value: float, ndigits: int = 3):
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(value, ndigits)


def run_experiments(gold_path: Path, method_sources: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary_df, per_criterion_mae_df): one row per method in
    each, joined against the gold set by Id. A method's unscored calls are
    dropped before joining, and a method missing from an input file is
    skipped with a warning rather than failing the whole run, so each
    method's N may differ."""
    gold = pd.read_csv(gold_path, dtype={"Id": str})
    missing_gold_cols = set(GOLD_COLUMNS) - set(gold.columns)
    if missing_gold_cols:
        raise ValueError(f"{gold_path} is missing expected column(s): {sorted(missing_gold_cols)}")

    summary_rows = []
    per_criterion_rows = []
    for method_name, path in method_sources.items():
        try:
            predicted = _load_predictions(path, method_name)
        except ValueError as e:
            logger.warning(f"{method_name}: {e}, skipping.")
            continue

        common_ids = gold["Id"][gold["Id"].isin(predicted["Id"])]
        if common_ids.empty:
            logger.warning(f"{method_name}: no overlapping Id between gold ({gold_path}) and {path}, skipping.")
            continue

        gold_subset = gold[gold["Id"].isin(common_ids)].sort_values("Id").reset_index(drop=True)
        predicted_subset = predicted[predicted["Id"].isin(common_ids)].drop_duplicates("Id").sort_values("Id").reset_index(drop=True)

        result = evaluate_method(gold_subset, predicted_subset, method_name)
        summary_rows.append(
            {
                "Method": result.method_name,
                "N": result.n_calls,
                "Total MAE": round(result.total_mae, 2),
                "Spearman rho": _round_or_none(result.total_spearman_rho),
                "Spearman p": _round_or_none(result.total_spearman_p, 4),
                "Weighted kappa": _round_or_none(result.total_weighted_kappa),
                "Customer tone acc": _round_or_none(result.customer_tone_accuracy),
                "Customer tone F1": _round_or_none(result.customer_tone_macro_f1),
                "Agent tone acc": _round_or_none(result.agent_tone_accuracy),
                "Agent tone F1": _round_or_none(result.agent_tone_macro_f1),
            }
        )
        for criterion, value in result.per_criterion_mae.items():
            per_criterion_rows.append({"Method": method_name, "Criterion": criterion, "MAE": round(value, 2)})

    summary_df = pd.DataFrame(summary_rows)
    per_criterion_df = pd.DataFrame(per_criterion_rows)
    return summary_df, per_criterion_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", help=f"Path to the gold CSV (default: {config.GOLD_DIR / 'gold_scores.csv'})")
    parser.add_argument("--input", help="Path to a hybrid_*.csv or baseline_*.csv (default: latest in data/samples)")
    parser.add_argument("--output", help="Where to save the comparison CSV (default: data/reports/method_comparison.csv)")
    parser.add_argument("--write-gold-template", metavar="PATH", help="Write an empty gold-set CSV with the right headers to PATH and exit")
    args = parser.parse_args()

    config.ensure_directories()

    if args.write_gold_template:
        write_gold_template(Path(args.write_gold_template))
        logger.info(f"Wrote gold-set template -> {args.write_gold_template}")
        return

    gold_path = Path(args.gold) if args.gold else config.GOLD_DIR / "gold_scores.csv"
    if not gold_path.exists():
        logger.error(f"Gold set not found: {gold_path}. Use --write-gold-template to create a blank one to fill in.")
        sys.exit(1)

    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("hybrid_*.csv")) or sorted(config.SAMPLES_DIR.glob("baseline_*.csv"))
        if not candidates:
            logger.error("No hybrid_*.csv or baseline_*.csv found in data/samples. Run the pipeline through at least `score-baseline` first.")
            sys.exit(1)
        input_path = candidates[-1]

    logger.info(f"Gold set: {gold_path}")
    logger.info(f"Predictions (B1/M1/M3): {input_path}")
    method_sources = {name: input_path for name in ("B1", "M1", "M3")}

    # B2/M2 aren't part of the real pipeline (gemini_client.py's module
    # docstring explains why), so they live in their own files and are only
    # included if those files exist.
    naive_candidates = sorted(config.SAMPLES_DIR.glob("naive_*.csv"))
    if naive_candidates:
        method_sources["B2"] = naive_candidates[-1]
        logger.info(f"Predictions (B2): {naive_candidates[-1]}")
    m2_candidates = sorted(config.SAMPLES_DIR.glob("m2_*.csv"))
    if m2_candidates:
        method_sources["M2"] = m2_candidates[-1]
        logger.info(f"Predictions (M2): {m2_candidates[-1]}")

    summary_df, per_criterion_df = run_experiments(gold_path, method_sources)

    if summary_df.empty:
        logger.error("No method produced any overlap with the gold set — nothing to report.")
        sys.exit(1)

    logger.info("\n" + summary_df.to_string(index=False))

    output_path = Path(args.output) if args.output else config.REPORTS_DIR / "method_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False)
    per_criterion_path = output_path.with_name(output_path.stem + "_per_criterion.csv")
    per_criterion_df.to_csv(per_criterion_path, index=False)
    logger.info(f"Saved -> {output_path}")
    logger.info(f"Saved -> {per_criterion_path}")


if __name__ == "__main__":
    main()
