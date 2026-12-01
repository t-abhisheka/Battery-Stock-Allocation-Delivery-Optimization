"""Tracks Gemini API usage (calls, tokens, rough cost) locally.

The Gemini API has no "how many calls have I made today" endpoint, so this
keeps its own append-only JSONL log of every generate_content call —
written by gemini_client.evaluate_call — and derives daily/monthly totals
and a cost estimate from it for the status dashboard.
"""
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone

from src import config

logger = logging.getLogger("callgrade")

USAGE_LOG_PATH = config.LOGS_DIR / "gemini_usage.jsonl"

# Gemini models this app can actually use: they accept audio input and
# support generate_content with a structured JSON response_schema (what
# evaluate_call() needs). Excluded on purpose: image-generation models
# ("Nano Banana", *-image), text-to-speech models (*-tts), Live/realtime
# streaming models (*-live*), the dedicated transcription model
# (gemini-3.5-transcribe — no structured-output support), embeddings,
# robotics, Lyria/Gemma (not Gemini chat models), and deprecated 2.x models.
#
# Rates fetched from https://ai.google.dev/gemini-api/docs/pricing
# (Standard/Paid tier, USD per 1M tokens) on 2026-11-24 — re-check that page
# before trusting these for anything that matters, pricing changes over
# time. Where a model prices audio input separately from text/image/video,
# the AUDIO rate is used below, since every call here uploads a recording.
# Scheduled increases (noted per model): gemini-3.8-flash and
# gemini-3.6-flash rise to $1.50/$7.50 on 2027-01-01; gemini-4-carbon and
# gemini-4-argon rise to $4.00/$20.00 on 2026-12-01 (one week away).
PRICE_PER_MILLION_TOKENS_USD = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},  # current default; -> $1.50/$7.50 on 2027-01-01
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},  # previous-gen Flash; -> $1.50/$7.50 on 2027-01-01
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},  # <=200k-token prompts; $4.00/$18.00 above that, not modeled
    "gemini-3.1-flash-lite": {"input": 0.50, "output": 1.50},  # audio rate; $0.25 input for text/image/video
    "gemini-3-flash-preview": {"input": 1.00, "output": 3.00},  # legacy Flash; audio rate; $0.50 input for text/image/video
    "gemini-4-carbon": {"input": 2.00, "output": 10.00},  # -> $4.00/$20.00 on 2026-12-01
    "gemini-4-argon": {"input": 2.00, "output": 10.00},  # -> $4.00/$20.00 on 2026-12-01
    "gemini-4-neon": {"input": 3.00, "output": 15.00},
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},  # has a free tier
}
DEFAULT_PRICE_PER_MILLION_TOKENS_USD = {"input": 0.75, "output": 3.75}

# Used only as a cost-comparison basis when there's no usage history yet
# to measure real tokens-per-call from — a rough guess for a several-
# minute audio call transcribed + scored, not a measured value.
FALLBACK_TOKENS_PER_CALL = {"prompt": 3000, "output": 800}

# UNVERIFIED: the live pricing page (see above) states gemini-3.8-flash is
# "Free of charge" but gives no numeric per-day/per-minute request limit —
# this 20/day figure predates that check and may be stale. No longer shown
# in the dashboard; kept only for UsageSummary's (currently unused) fields.
FREE_TIER_DAILY_REQUESTS = 20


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


def _load_price_overrides() -> dict:
    """User-entered rates from Change variables -> Update Gemini API
    pricing, stored as a JSON blob in settings.ini so editing them never
    requires touching this file."""
    settings = config.load_settings()
    raw = settings.get("GeminiPricing", "overrides", fallback="")
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed [GeminiPricing] overrides in settings.ini")
        return {}


def effective_prices() -> dict:
    """The built-in rate table above, with any user overrides applied on
    top — overrides can correct a listed model's rate or add a model that
    isn't in the built-in table at all."""
    merged = {model: dict(rates) for model, rates in PRICE_PER_MILLION_TOKENS_USD.items()}
    merged.update(_load_price_overrides())
    return merged


def set_price_override(model: str, input_rate: float, output_rate: float) -> None:
    settings = config.load_settings()
    overrides = _load_price_overrides()
    overrides[model] = {"input": input_rate, "output": output_rate}
    if "GeminiPricing" not in settings:
        settings["GeminiPricing"] = {}
    settings["GeminiPricing"]["overrides"] = json.dumps(overrides)
    config.save_settings(settings)


def reset_price_overrides() -> None:
    settings = config.load_settings()
    if "GeminiPricing" in settings:
        settings.remove_section("GeminiPricing")
        config.save_settings(settings)


def _estimate_cost_usd(entries: list[dict]) -> float:
    prices = effective_prices()
    total = 0.0
    for e in entries:
        rates = prices.get(e.get("model"), DEFAULT_PRICE_PER_MILLION_TOKENS_USD)
        total += ((e.get("prompt_tokens") or 0) / 1_000_000) * rates["input"]
        total += ((e.get("output_tokens") or 0) / 1_000_000) * rates["output"]
    return total


def _measured_tokens_per_call(entries: list[dict]) -> dict | None:
    """Average prompt/output tokens per successful call, from real logged
    history — the one part of the cost comparison that isn't a guess.
    Returns None if there's no successful call logged yet."""
    successful = [e for e in entries if e.get("success") and e.get("prompt_tokens") is not None]
    if not successful:
        return None
    return {
        "prompt": sum(e["prompt_tokens"] for e in successful) / len(successful),
        "output": sum(e.get("output_tokens") or 0 for e in successful) / len(successful),
        "based_on_calls": len(successful),
    }


def model_cost_comparison(num_calls: int = 1000) -> dict:
    """Estimated cost of `num_calls` calls under each priced model
    (built-in rates plus any user overrides — see effective_prices()).

    Combines this machine's actual measured tokens-per-call (when any
    successful call has been logged) with those per-model rates — so the
    token-usage part is real, the $/token part only as good as the rate
    table, and both facts should be visible to whoever reads the result."""
    tokens_per_call = _measured_tokens_per_call(_load_entries()) or dict(FALLBACK_TOKENS_PER_CALL)
    tokens_basis = "measured" if "based_on_calls" in tokens_per_call else "fallback estimate (no usage history yet)"

    rows = []
    for model, rates in effective_prices().items():
        cost_per_call = (tokens_per_call["prompt"] / 1_000_000) * rates["input"] + (
            tokens_per_call["output"] / 1_000_000
        ) * rates["output"]
        rows.append({
            "model": model,
            "input_rate_per_million": rates["input"],
            "output_rate_per_million": rates["output"],
            "estimated_cost_for_n_calls": cost_per_call * num_calls,
        })

    return {
        "num_calls": num_calls,
        "tokens_per_call": tokens_per_call,
        "tokens_basis": tokens_basis,
        "rows": rows,
    }


@dataclass
class UsageSummary:
    calls_today: int
    successful_today: int
    failed_today: int
    calls_this_month: int
    calls_all_time: int
    total_tokens_all_time: int
    estimated_cost_usd_all_time: float
    free_tier_daily_limit: int
    free_tier_remaining_today: int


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
        estimated_cost_usd_all_time=_estimate_cost_usd(entries),
        free_tier_daily_limit=FREE_TIER_DAILY_REQUESTS,
        free_tier_remaining_today=max(FREE_TIER_DAILY_REQUESTS - calls_today, 0),
    )
