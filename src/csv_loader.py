"""Loads and normalizes the raw monthly call log CSV exported from the portal.

Expected raw columns:
  Id, Agent., CallerId., Call Time, Hold Time, Event, Hotline,
  Queue Name, Start Time, End Time, Total Time, Outgoing CLI

This module only normalizes types/columns. Event/duration filtering and
sampling happen in later stages.
"""
from pathlib import Path

import pandas as pd


def load_call_log_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["Start Time"] = pd.to_datetime(df["Start Time"])
    df["End Time"] = pd.to_datetime(df["End Time"])
    df["Date"] = df["Start Time"].dt.date
    df["Time"] = df["Start Time"].dt.time.astype(str).str[:5]

    df["Agent."] = pd.to_numeric(df["Agent."], errors="coerce").fillna(0).astype(int).astype(str)
    df.rename(columns={"Agent.": "Agent"}, inplace=True)

    df["CallerId."] = pd.to_numeric(df["CallerId."], errors="coerce").fillna(0).astype(int).astype(str)
    df.rename(columns={"CallerId.": "CallerId"}, inplace=True)

    df["Total Time"] = pd.to_numeric(df["Total Time"], errors="coerce").fillna(0).astype(int)

    return df
