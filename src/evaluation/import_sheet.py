"""Turn the manual grading workbook into the gold CSV, the input CSV and a recordings folder.

Sheet layout: row 1 holds the agent name in columns B, D, F ...; row 2 the
recording name (`Rec_01`), used as the call Id; rows 3-13 the levels for KPIs 1-11. The column right of
each call holds the sheet's own category points; row 14 holds their total.

Usage: python -m src.evaluation.import_sheet "Manual Grading/x.xlsx" --recordings "Manual Grading/Recordings"
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import openpyxl
import pandas as pd

from src import config
from src.evaluation.run_experiments import gold_columns, load_gold
from src.scoring.knowledge import load_knowledge
from src.scoring.points import score

FOLDER = "manual_grading"


def read_sheet(path: Path, n_kpis: int) -> list[dict]:
    """One dict per call: Id, Agent, Rec, levels {kpi: level} and the sheet's cached total (None if never saved)."""
    rows = list(openpyxl.load_workbook(path, data_only=True).active.iter_rows(values_only=True))
    calls = []
    totals = rows[2 + n_kpis] if len(rows) > 2 + n_kpis else ()
    for col in range(1, len(rows[0]), 2):
        if not rows[0][col]:
            continue
        rec = str(rows[1][col]).strip()
        calls.append({
            "Id": rec, "Agent": str(rows[0][col]).strip(), "Rec": rec,
            "levels": {n: str(rows[1 + n][col] or "").strip() for n in range(1, n_kpis + 1)},
            "sheet_total": totals[col + 1] if col + 1 < len(totals) else None,
        })
    return calls


def main() -> None:
    ap = argparse.ArgumentParser(prog="import_sheet")
    ap.add_argument("xlsx")
    ap.add_argument("--recordings", required=True, help="Folder holding Rec_XX.mp3")
    ap.add_argument("--kb", default="kb_private")
    args = ap.parse_args()

    k = load_knowledge(config.knowledge_dir(args.kb))
    gold_path = config.GOLD_DIR / "grades.csv"
    if gold_path.exists():
        raise SystemExit(f"{gold_path} already exists. It may hold edited grades, so it is not overwritten.")
    calls = read_sheet(Path(args.xlsx), len(k.kpis))

    out_dir = config.RECORDINGS_DIR / FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in calls:
        src = Path(args.recordings) / f"{c['Rec']}.mp3"
        if not src.is_file():
            raise SystemExit(f"Missing recording: {src}")
        shutil.copy2(src, out_dir / f"{c['Agent']}_{c['Rec']}.mp3")

    gold = pd.DataFrame([{"Id": c["Id"], **{f"kpi_{n}": v for n, v in c["levels"].items()},
                          "do_not_score": "none", "special_cases": ""} for c in calls], columns=gold_columns(k))
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(gold_path, index=False)
    load_gold(gold_path, k)  # raises on any level the knowledge base does not allow

    inp = config.SAMPLES_DIR / f"with_recordings_{FOLDER}.csv"
    pd.DataFrame([{"Id": c["Id"], "Agent": c["Agent"], "RecordingFile": f"{FOLDER}/{c['Agent']}_{c['Rec']}.mp3"}
                  for c in calls]).to_csv(inp, index=False)

    for c in calls:
        ours = score(k, c["levels"], [])["total"]
        if c["sheet_total"] is not None and ours != c["sheet_total"]:
            print(f"total differs: {c['Agent']} {c['Rec']} sheet={c['sheet_total']} code={ours}")
    print(f"calls={len(calls)}\ngold: {gold_path}\ninput: {inp}\nrecordings: {out_dir}")


if __name__ == "__main__":
    main()
