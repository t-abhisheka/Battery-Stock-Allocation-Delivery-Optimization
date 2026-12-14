"""Tracks Gemini API usage (calls, tokens) locally.

The Gemini API has no "how many calls have I made today" endpoint, so this
keeps its own append-only JSONL log of every generate_content call —
written by gemini_client — and derives daily/monthly totals from it.
"""
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone

from src import config

logger = logging.getLogger("callgrade")

USAGE_LOG_PATH = config.LOGS_DIR / "gemini_usage.jsonl"


def record_call(
    model: str,
    usage=None,
    success: bool = True,
    error: str | None = None,
) -> None:
    """Appends one log entry for a single generate_content request.

    `usage` is the SDK response's `usage_metadata` (or None on failure).
    """
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "success": success,
        "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
        "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
        "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
        "error": error,
    }
    with open(USAGE_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _load_entries() -> list[dict]:
    if not USAGE_LOG_PATH.exists():
        return []
    entries = []
    with open(USAGE_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed usage log line: {line[:80]!r}")
    return entries


def _entry_date(entry: dict) -> date | None:
    ts = entry.get("timestamp")
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).date()
    except ValueError:
        return None


@dataclass
class UsageSummary:
    calls_today: int
    successful_today: int
    failed_today: int
    calls_this_month: int
    calls_all_time: int
    total_tokens_all_time: int


def summarize() -> UsageSummary:
    entries = _load_entries()
    today = date.today()

    today_entries = [e for e in entries if _entry_date(e) == today]
    month_entries = [
        e for e in entries
        if (d := _entry_date(e)) and (d.year, d.month) == (today.year, today.month)
    ]
    calls_today = len(today_entries)

    return UsageSummary(
        calls_today=calls_today,
        successful_today=sum(1 for e in today_entries if e.get("success")),
        failed_today=sum(1 for e in today_entries if not e.get("success")),
        calls_this_month=len(month_entries),
        calls_all_time=len(entries),
        total_tokens_all_time=sum(e.get("total_tokens") or 0 for e in entries),
    )
