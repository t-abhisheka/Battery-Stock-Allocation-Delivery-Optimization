"""Scores each sampled call with one method and appends one record per call to a resumable JSONL file."""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from src import audio_prep, config, gemini_client, results
from src.baseline import audio_features, rule_scorer
from src.pipeline import validation
from src.pipeline.fallback import UnscoredReason


class AudioPrepError(Exception):
    def __init__(self, reason: UnscoredReason, detail: str = ""):
        super().__init__(detail)
        self.reason = reason


@dataclass
class CallRow:
    id: str
    agent: str
    recording: Path


def load_rows(csv_path: Path) -> list[CallRow]:
    df = pd.read_csv(csv_path, dtype=str)
    return [
        CallRow(r["Id"], r["Agent"] if pd.notna(r.get("Agent")) else "", config.RECORDINGS_DIR / r["RecordingFile"])
        for _, r in df.iterrows()
        if pd.notna(r.get("RecordingFile"))
    ]


def _normalized_wav(row: CallRow, min_duration_sec: int) -> Path:
    if not row.recording.exists():
        raise AudioPrepError(UnscoredReason.RECORDING_NOT_FOUND, str(row.recording))
    try:
        rel = row.recording.relative_to(config.RECORDINGS_DIR)
    except ValueError:
        rel = Path(row.recording.name)
    wav = config.INTERIM_DIR / rel.with_suffix(".wav")
    if not wav.exists():
        res = audio_prep.normalize_to_wav(row.recording, wav, min_duration_sec=min_duration_sec)
        if not res.ok:
            raise AudioPrepError(UnscoredReason.AUDIO_PREP_FAILED, res.error or "")
    return wav


def prepare_features(row: CallRow, min_duration_sec: int) -> audio_features.AudioFeatures:
    return audio_features.extract_features(_normalized_wav(row, min_duration_sec))


def _record(row, method, model, run, k, **over) -> dict:
    rec = {
        "id": row.id, "agent": row.agent, "method": method, "model": model, "run": str(run),
        "kb_fingerprint": k.fingerprint, "ok": False, "reason": None, "grades": {},
        "do_not_score": None, "special_cases": [], "points": None, "flags": [],
        "transcript": None, "features": None,
    }
    rec.update(over)
    return rec


def score_one(row: CallRow, method: str, k, *, client, model: str, run, settings) -> dict:
    min_dur = settings.getint("Sampling", "min_duration_sec", fallback=20)
    make = lambda **o: _record(row, method, model, run, k, **o)
    try:
        if method == "B1":
            f = prepare_features(row, min_dur)
            return make(
                ok=True, grades={str(n): g for n, g in rule_scorer.grade_call(f, k).items()},
                do_not_score="none", features=dataclasses.asdict(f),
            )
        feats = None
        if method == "M3":
            wav = _normalized_wav(row, min_dur)
            feats = audio_features.extract_features(wav)
            audio = row.recording  # same file as M1: only the features text differs
        elif not row.recording.exists():
            raise AudioPrepError(UnscoredReason.RECORDING_NOT_FOUND, str(row.recording))
        else:
            audio = row.recording
    except AudioPrepError as e:
        return make(reason=e.reason.value, flags=[str(e)] if str(e) else [])
    raw = gemini_client.evaluate(
        client, audio, k, method, model=model,
        max_retries=settings.getint("Gemini", "max_retries", fallback=4),
        timeout_sec=settings.getint("Gemini", "file_processing_timeout_sec", fallback=120),
        features_text=audio_features.features_text(feats) if feats else None,
        agent_type=k.agent_types.get(row.agent.strip(), "unknown"),
    )
    v = validation.validate(k, raw)
    return make(
        ok=v.ok, reason=None if v.ok else UnscoredReason.LLM_RESPONSE_INVALID.value,
        grades={str(n): g for n, g in v.grades.items()}, do_not_score=v.do_not_score,
        special_cases=v.special_cases, points=v.points, flags=v.flags,
        transcript=raw.get("transcript"),
        features=dataclasses.asdict(feats) if feats else None,
    )


def score_calls(rows, method, out_path: Path, scorer: Callable[[CallRow], dict], *, base: dict | None = None) -> dict[str, int]:
    done = results.load(out_path)
    counts = {"scored": 0, "skipped": 0, "failed": 0}
    # shortcut: sequential scoring, add a thread pool with a write lock if runs over 200 calls get slow
    for row in rows:
        # failed LLM calls are retried: the new record is appended and load keeps the latest per id
        # a record from another knowledge base is stale: score again
        old = done.get(row.id)
        if old and old.get("reason") != UnscoredReason.LLM_CALL_FAILED.value and (
            "kb_fingerprint" not in (base or {}) or old.get("kb_fingerprint") == base["kb_fingerprint"]
        ):
            counts["skipped"] += 1
            continue
        try:
            rec = scorer(row)
        except gemini_client.DailyLimitReached as e:
            logging.getLogger("callgrade").error(str(e))
            break
        except Exception as e:  # any model/network error becomes a failed record, the run goes on
            rec = {
                "id": row.id, "agent": row.agent, "ok": False, "reason": UnscoredReason.LLM_CALL_FAILED.value,
                "grades": {}, "special_cases": [], "flags": [f"{type(e).__name__}: {e}"],
                "do_not_score": None, "points": None,
                "transcript": None, "features": None, **(base or {}),
            }
        results.append(out_path, rec)
        counts["scored" if rec.get("ok") else "failed"] += 1
    return counts
