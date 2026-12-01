"""Stage 6: builds the final Excel report from an evaluated-calls CSV.

Combines call metadata, sampling info, transcripts, tones, and rubric
scores (expanded from the ScoreBreakdown JSON column into one column
per criterion) into a formatted .xlsx with a Summary sheet and a
per-call Details sheet.
"""
import json
import logging
from pathlib import Path

import pandas as pd

from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

logger = logging.getLogger("callgrade")

METADATA_COLUMNS = [
    "Id", "Agent", "CallerId", "Date", "Time", "Queue Name", "Hotline",
    "Total Time", "Event",
]
WRAP_COLUMNS = {"Transcript", "Notes", "BaselineNotes", "HybridNotes", "HybridDisagreements", "ValidationFlags"}


def _expand_score_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    def parse(raw):
        if pd.isna(raw):
            return {}
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return {}

    parsed = df["ScoreBreakdown"].apply(parse) if "ScoreBreakdown" in df.columns else pd.Series([{}] * len(df))
    for criterion in RUBRIC_CRITERIA:
        df[criterion["name"]] = parsed.apply(lambda d, n=criterion["name"]: d.get(n))
    return df


def _build_summary_rows(df: pd.DataFrame, evaluated: pd.DataFrame) -> list[tuple[str, object]]:
    rows = [
        ("Total sampled calls", len(df)),
        ("Calls evaluated", len(evaluated)),
        ("Calls failed/not yet evaluated", len(df) - len(evaluated)),
    ]
    if len(evaluated) == 0:
        return rows

    rows.append(("Average total score", round(evaluated["TotalScore"].mean(), 1)))
    rows.append(("Max possible score", MAX_TOTAL_SCORE))
    if "ValidationFlags" in evaluated.columns:
        flagged = evaluated["ValidationFlags"].fillna("").astype(bool).sum()
        rows.append(("Calls where validation corrected the LLM's response", int(flagged)))
    baseline_available = evaluated["BaselineTotalScore"].notna() if "BaselineTotalScore" in evaluated.columns else pd.Series(dtype=bool)
    if baseline_available.any():
        rows.append(("Average baseline (no-LLM) score", round(evaluated.loc[baseline_available, "BaselineTotalScore"].mean(), 1)))
    hybrid_available = evaluated["HybridTotalScore"].notna() if "HybridTotalScore" in evaluated.columns else pd.Series(dtype=bool)
    if hybrid_available.any():
        rows.append(("Average hybrid (M3) score", round(evaluated.loc[hybrid_available, "HybridTotalScore"].mean(), 1)))
        if "HybridDisagreements" in evaluated.columns:
            flagged = evaluated.loc[hybrid_available, "HybridDisagreements"].fillna("").astype(bool).sum()
            rows.append(("Calls with rule/LLM disagreement flagged", int(flagged)))
    if "Agent" in evaluated.columns:
        rows.append(("Agents covered", evaluated["Agent"].nunique()))

    for tone_col, label in (("CustomerTone", "Customer tone"), ("AgentTone", "Agent tone")):
        if tone_col in evaluated.columns:
            for tone, count in evaluated[tone_col].value_counts().items():
                rows.append((f"{label}: {tone}", count))
    return rows


def _build_agent_summary(evaluated: pd.DataFrame) -> pd.DataFrame:
    criterion_names = [c["name"] for c in RUBRIC_CRITERIA]
    columns = ["Agent", "Calls Evaluated", "Avg Total Score"] + criterion_names
    if "Agent" not in evaluated.columns or evaluated.empty:
        return pd.DataFrame(columns=columns)

    grouped = evaluated.groupby("Agent")
    summary = grouped.agg(
        **{"Calls Evaluated": ("TotalScore", "count"), "Avg Total Score": ("TotalScore", "mean")},
        **{name: (name, "mean") for name in criterion_names},
    ).reset_index()

    for tone_col, label in (("CustomerTone", "Most Common Customer Tone"), ("AgentTone", "Most Common Agent Tone")):
        if tone_col in evaluated.columns:
            modes = grouped[tone_col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
            summary[label] = summary["Agent"].map(modes)

    numeric_cols = ["Avg Total Score"] + criterion_names
    summary[numeric_cols] = summary[numeric_cols].round(1)
    return summary.sort_values("Avg Total Score", ascending=False).reset_index(drop=True)


def build_report(df: pd.DataFrame, output_path: Path) -> None:
    df = _expand_score_breakdown(df.copy())
    evaluated = df[df["TotalScore"].notna()] if "TotalScore" in df.columns else df.iloc[0:0]

    criterion_names = [c["name"] for c in RUBRIC_CRITERIA]
    detail_cols = (
        [c for c in METADATA_COLUMNS if c in df.columns]
        + [c for c in ("CustomerTone", "AgentTone") if c in df.columns]
        + criterion_names
        + [
            c
            for c in (
                "TotalScore", "BaselineTotalScore", "HybridTotalScore",
                "Notes", "BaselineNotes", "HybridNotes", "HybridDisagreements", "ValidationFlags",
                "Transcript", "RecordingFile",
            )
            if c in df.columns
        ]
    )
    details = df[detail_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "white", "border": 1})
        wrap_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})

        details.to_excel(writer, sheet_name="Call Details", index=False)
        details_ws = writer.sheets["Call Details"]
        for col_idx, col_name in enumerate(details.columns):
            details_ws.write(0, col_idx, col_name, header_fmt)
            if col_name in WRAP_COLUMNS:
                details_ws.set_column(col_idx, col_idx, 60, wrap_fmt)
            elif col_name == "RecordingFile":
                details_ws.set_column(col_idx, col_idx, 20)
            else:
                details_ws.set_column(col_idx, col_idx, 14)
        details_ws.freeze_panes(1, 0)

        summary_df = pd.DataFrame(_build_summary_rows(df, evaluated), columns=["Metric", "Value"])
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        summary_ws = writer.sheets["Summary"]
        for col_idx, col_name in enumerate(summary_df.columns):
            summary_ws.write(0, col_idx, col_name, header_fmt)
        summary_ws.set_column(0, 0, 34)
        summary_ws.set_column(1, 1, 16)

        agent_df = _build_agent_summary(evaluated)
        agent_df.to_excel(writer, sheet_name="By Agent", index=False)
        agent_ws = writer.sheets["By Agent"]
        for col_idx, col_name in enumerate(agent_df.columns):
            agent_ws.write(0, col_idx, col_name, header_fmt)
            agent_ws.set_column(col_idx, col_idx, 16 if col_name == "Agent" else 14)
        agent_ws.freeze_panes(1, 0)

    logger.info(f"Report written -> {output_path}")
