"""B1 baseline: grade the audio KPIs named by the knowledge base from audio features alone (no LLM)."""
from __future__ import annotations

from src.baseline.audio_features import AudioFeatures
from src.scoring.knowledge import Knowledge


def _talk_balance(f: AudioFeatures) -> int:
    if 0.45 <= f.agent_talk_ratio <= 0.75:
        return 2
    return 1 if 0.30 <= f.agent_talk_ratio <= 0.85 else 0


def _silence(f: AudioFeatures) -> int:
    if f.silence_ratio <= 0.20:
        return 2
    return 1 if f.silence_ratio <= 0.40 else 0


def _pace(f: AudioFeatures) -> int:
    if f.silence_ratio < 0.15 and f.speaking_rate_wps >= 2.0:
        return 2
    return 1 if f.silence_ratio < 0.30 else 0


_SIGNALS = {"talk_balance": _talk_balance, "silence": _silence, "pace": _pace}


def grade_call(f: AudioFeatures, k: Knowledge) -> dict[int, str]:
    """Level per audio KPI: signal index (0-2) capped at the KPI's top level."""
    by_number = {kpi.number: kpi for kpi in k.kpis}
    out = {}
    for number, signal in k.audio_kpis.items():
        levels = by_number[number].levels
        out[number] = levels[min(_SIGNALS[signal](f), len(levels) - 1)]
    return out
