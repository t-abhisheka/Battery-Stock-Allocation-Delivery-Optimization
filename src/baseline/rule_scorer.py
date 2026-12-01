"""B1 baseline: rule-based rubric scoring from audio features alone (no LLM, no transcript).

This is the non-LLM reference point in the method comparison (see
PROJECT_STRUCTURE_AND_ARCHITECTURE.md, section 2.3, method B1). It consumes
only the coarse audio statistics produced by ``baseline.audio_features``
(talk ratio, silence ratio, speaking rate, duration) and turns them into a
score for each of the 11 rubric criteria in ``src/rubric.py``.

Most of the rubric is about what was actually *said* (greeting, USPs, the
pitch, qualification questions, location, closing). Those criteria cannot be
judged from gross audio statistics without a transcript, so this baseline is
expected to score them 0 rather than guess — that gap is the point of the
comparison against the LLM-based and hybrid methods (M1/M3). Only the
criteria with a plausible audio-only proxy (pacing/balance of the
conversation) get a non-zero heuristic score.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

_MAX_SCORE_BY_CRITERION = {c["name"]: c["max_score"] for c in RUBRIC_CRITERIA}

# Criteria this baseline cannot judge without a transcript of what was said.
# Scored 0 by design (see module docstring) rather than defaulted to a
# fabricated mid-range guess.
_CONTENT_ONLY_CRITERIA = {
    "greeting_and_introduction",
    "project_usps",
    "pitch_visit",
    "positive_closure",
    "project_location",
    "relatable_language",
    "adaptive_skills",
    "customer_qualification",
}


@dataclass
class AudioFeatures:
    """Coarse per-call audio statistics, produced by ``baseline.audio_features``.

    talk_ratio: fraction of the call duration that is speech (either side).
    agent_talk_ratio: fraction of speech time attributed to the agent (0-1).
    silence_ratio: fraction of the call duration that is silence.
    speaking_rate_wps: agent speaking rate in words (or syllables) per second;
        0.0 if not estimated.
    duration_sec: total call duration in seconds.
    """

    duration_sec: float
    talk_ratio: float
    agent_talk_ratio: float
    silence_ratio: float
    speaking_rate_wps: float = 0.0


@dataclass
class RuleScoreResult:
    score_breakdown: dict[str, int]
    total_score: int
    notes: str


def _clamp(score: float, criterion: str) -> int:
    max_score = _MAX_SCORE_BY_CRITERION[criterion]
    return max(0, min(max_score, round(score)))


def _score_communication_skills(features: AudioFeatures) -> int:
    """Proxy: a two-sided conversation where the agent neither dominates nor
    goes silent reads as more skilled communication than a monologue or a
    call the agent barely participates in."""
    max_score = _MAX_SCORE_BY_CRITERION["communication_skills"]
    if 0.45 <= features.agent_talk_ratio <= 0.75:
        return _clamp(max_score, "communication_skills")
    if 0.30 <= features.agent_talk_ratio <= 0.85:
        return _clamp(max_score * 2 / 3, "communication_skills")
    return _clamp(max_score / 3, "communication_skills")


def _score_voice_tone(features: AudioFeatures) -> int:
    """Weak proxy only: low silence_ratio suggests a steadily-paced,
    engaged call rather than an awkward or strained one. This is not true
    prosody/sentiment analysis (no pitch features are available here) —
    treat this score as the least reliable one this baseline produces."""
    max_score = _MAX_SCORE_BY_CRITERION["voice_tone"]
    if features.silence_ratio <= 0.20:
        return _clamp(max_score * 2 / 3, "voice_tone")
    if features.silence_ratio <= 0.40:
        return _clamp(max_score / 3, "voice_tone")
    return 0


def _score_fast_convincing(features: AudioFeatures) -> int:
    """Proxy: little dead air and a reasonable speaking pace suggest the
    agent moved through the pitch efficiently rather than rambling or
    stalling."""
    max_score = _MAX_SCORE_BY_CRITERION["fast_convincing"]
    if features.silence_ratio < 0.15 and features.speaking_rate_wps >= 2.0:
        return _clamp(max_score, "fast_convincing")
    if features.silence_ratio < 0.30:
        return _clamp(max_score / 2, "fast_convincing")
    return _clamp(max_score / 4, "fast_convincing")


# Criteria with an audio-only heuristic, mapped to their scorer function.
_AUDIO_PROXY_SCORERS = {
    "communication_skills": _score_communication_skills,
    "voice_tone": _score_voice_tone,
    "fast_convincing": _score_fast_convincing,
}

# Public: which criteria this baseline can estimate at all (the rest are
# always 0 — see module docstring). Used by pipeline/hybrid_scorer.py to
# decide which criteria are worth blending with the LLM's score.
AUDIO_PROXY_CRITERIA = frozenset(_AUDIO_PROXY_SCORERS)


def score_call(features: AudioFeatures) -> RuleScoreResult:
    """Score a call against the full rubric using only audio features.

    Every criterion name in RUBRIC_CRITERIA is present in the returned
    breakdown. Content-only criteria (see _CONTENT_ONLY_CRITERIA) are
    always 0; the total is always recomputed as the sum of the breakdown,
    never assumed.
    """
    breakdown: dict[str, int] = {}
    for criterion in RUBRIC_CRITERIA:
        name = criterion["name"]
        if name in _AUDIO_PROXY_SCORERS:
            breakdown[name] = _AUDIO_PROXY_SCORERS[name](features)
        else:
            breakdown[name] = 0

    total_score = sum(breakdown.values())
    assert 0 <= total_score <= MAX_TOTAL_SCORE

    scored_names = sorted(_AUDIO_PROXY_SCORERS)
    notes = (
        f"Rule-based (no LLM, no transcript) baseline. Scored from audio features only: "
        f"{', '.join(scored_names)}. All other criteria require knowing what was said and "
        f"are scored 0 by design — this is the expected gap vs. the LLM-based methods."
    )
    return RuleScoreResult(score_breakdown=breakdown, total_score=total_score, notes=notes)
