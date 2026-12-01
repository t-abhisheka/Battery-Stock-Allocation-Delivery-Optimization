"""Structured unscored-marking and error records for calls that couldn't
be scored, so a skipped call is recorded (what failed, and why) instead
of silently vanishing from the data.

Used wherever a call can fail to produce a score:
- fetch-recordings / score-baseline: the recording was never found,
  or audio_prep couldn't decode it / it was too short.
- transcribe: the Gemini call exhausted its retries (gemini_client.py
  already retries 429/503 with backoff), or its response had no usable
  score_breakdown at all per pipeline/validation.py.

Nothing in this pipeline should just drop a row — every unscored call
gets an UnscoredRecord, so the final report's unscored-rate and the
evaluation's error analysis are backed by real records, not silence.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class UnscoredReason(str, Enum):
    RECORDING_NOT_FOUND = "recording_not_found"
    AUDIO_PREP_FAILED = "audio_prep_failed"
    LLM_CALL_FAILED = "llm_call_failed"
    LLM_RESPONSE_INVALID = "llm_response_invalid"


@dataclass
class UnscoredRecord:
    call_id: str
    reason: UnscoredReason
    detail: str = ""


class ErrorLog:
    """Collects UnscoredRecords for one pipeline run and summarizes them."""

    def __init__(self) -> None:
        self._records: list[UnscoredRecord] = []

    def mark_unscored(self, call_id: str, reason: UnscoredReason, detail: str = "") -> UnscoredRecord:
        record = UnscoredRecord(call_id=str(call_id), reason=reason, detail=detail)
        self._records.append(record)
        return record

    @property
    def records(self) -> list[UnscoredRecord]:
        return list(self._records)

    def count_by_reason(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._records:
            counts[record.reason.value] = counts.get(record.reason.value, 0) + 1
        return counts

    def to_rows(self) -> list[dict]:
        """One dict per record, ready for pd.DataFrame(...) / a CSV."""
        return [{"Id": r.call_id, "UnscoredReason": r.reason.value, "UnscoredDetail": r.detail} for r in self._records]

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)
