"""Validates a parsed LLM call evaluation against the rubric, independent
of whatever Gemini's structured-output mode already enforces at the type
level (field types/presence — structural correctness, not business rules).

Covers the failure modes called out in
PROJECT_STRUCTURE_AND_ARCHITECTURE.md's failure-handling table:
- a per-criterion score missing or above its rubric maximum (defaulted to
  0 / clamped, and flagged)
- a reported total that doesn't match the sum of its parts (always
  recomputed, never trusted)
- an out-of-vocabulary tone label (defaulted, flagged)

Nothing here raises on a correctable issue — it fixes what it can and
reports what it had to fix via `flags`, so a caller (main.py / a future
pipeline/fallback.py) can decide whether the result is trustworthy enough
to keep or should be retried/marked unscored. `ok=False` is reserved for
the one case that isn't a simple correction: no usable score_breakdown at
all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

_MAX_SCORE_BY_CRITERION = {c["name"]: c["max_score"] for c in RUBRIC_CRITERIA}
_CRITERION_NAMES = frozenset(_MAX_SCORE_BY_CRITERION)
VALID_TONES = frozenset({"friendly", "neutral", "aggressive"})
DEFAULT_TONE = "neutral"


@dataclass
class ValidationResult:
    ok: bool
    score_breakdown: dict[str, int]
    total_score: int
    customer_tone: str
    agent_tone: str
    flags: list[str] = field(default_factory=list)


def _validate_tone(raw_tone: object, label: str, flags: list[str]) -> str:
    tone = str(raw_tone).strip().lower() if raw_tone is not None else ""
    if tone not in VALID_TONES:
        flags.append(f"{label}_tone: invalid value {raw_tone!r}, defaulted to '{DEFAULT_TONE}'")
        return DEFAULT_TONE
    return tone


def validate_call_evaluation(raw: dict) -> ValidationResult:
    """raw matches gemini_client's CallEvaluation.model_dump() shape:
    {transcript, customer_tone, agent_tone, score_breakdown, total_score, notes}.
    Only score_breakdown/total_score/customer_tone/agent_tone are checked —
    transcript/notes are free text with nothing to validate."""
    flags: list[str] = []

    raw_breakdown = raw.get("score_breakdown")
    if not isinstance(raw_breakdown, dict):
        flags.append(f"score_breakdown missing or not an object (got {type(raw_breakdown).__name__}); treating all criteria as unscored (0)")
        raw_breakdown = {}

    breakdown: dict[str, int] = {}
    for name, max_score in _MAX_SCORE_BY_CRITERION.items():
        value = raw_breakdown.get(name)
        if value is None:
            flags.append(f"{name}: missing from score_breakdown, defaulted to 0")
            breakdown[name] = 0
            continue
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            flags.append(f"{name}: non-numeric score {value!r}, defaulted to 0")
            breakdown[name] = 0
            continue
        clamped = max(0, min(max_score, score))
        if clamped != score:
            flags.append(f"{name}: score {score} out of range [0, {max_score}], clamped to {clamped}")
        breakdown[name] = clamped

    extra_criteria = set(raw_breakdown) - _CRITERION_NAMES
    if extra_criteria:
        flags.append(f"score_breakdown had unknown criteria, ignored: {sorted(extra_criteria)}")

    total_score = sum(breakdown.values())
    reported_total = raw.get("total_score")
    if reported_total is not None and reported_total != total_score:
        flags.append(f"reported total_score {reported_total} != sum of breakdown {total_score}; using recomputed total")

    customer_tone = _validate_tone(raw.get("customer_tone"), "customer", flags)
    agent_tone = _validate_tone(raw.get("agent_tone"), "agent", flags)

    assert 0 <= total_score <= MAX_TOTAL_SCORE

    # The one case worth calling "not ok": there was nothing to validate in
    # the first place, as opposed to a result that just needed correcting.
    ok = not any(f.startswith("score_breakdown missing") for f in flags)

    return ValidationResult(
        ok=ok,
        score_breakdown=breakdown,
        total_score=total_score,
        customer_tone=customer_tone,
        agent_tone=agent_tone,
        flags=flags,
    )
