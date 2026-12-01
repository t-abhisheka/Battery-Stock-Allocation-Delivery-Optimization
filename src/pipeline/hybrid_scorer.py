"""M3 (proposed method): combine the B1 rule-based baseline with the
LLM-based evaluation (M1), criterion by criterion.

Only a few criteria have any audio-only signal at all
(baseline.rule_scorer.AUDIO_PROXY_CRITERIA: communication_skills,
voice_tone, fast_convincing — see that module's docstring for why). For
those, the rule-based and LLM scores are blended: the LLM gets most of the
weight since it actually heard what was said, but the audio-feature score
acts as an independent, non-hallucinating cross-check. Every other
criterion is purely about call content that the rule-based baseline cannot
judge (it's always 0 there), so blending it in would only drag a correct
LLM score down for no reason — those criteria keep the LLM's score as-is.

The total is always recomputed as the sum of the post-blend breakdown,
never trusted from either source, matching the same recompute-don't-trust
rule used in pipeline/validation.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.baseline.rule_scorer import AUDIO_PROXY_CRITERIA, RuleScoreResult
from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

DEFAULT_RULE_WEIGHT = 0.3  # weight given to the audio-feature score in the blend; the rest goes to the LLM

# A rule-vs-LLM gap on a blended criterion at or above this fraction of its
# max score is flagged as a disagreement worth a human look.
DISAGREEMENT_THRESHOLD_FRACTION = 0.5


@dataclass
class HybridScoreResult:
    score_breakdown: dict[str, int]
    total_score: int
    source_by_criterion: dict[str, str]  # "llm" or "blended", per criterion name
    disagreements: list[str] = field(default_factory=list)
    notes: str = ""


def combine(
    rule_result: RuleScoreResult,
    llm_score_breakdown: dict[str, int],
    rule_weight: float = DEFAULT_RULE_WEIGHT,
) -> HybridScoreResult:
    """llm_score_breakdown is a plain {criterion_name: score} dict — e.g.
    gemini_client's CallEvaluation.score_breakdown.model_dump()."""
    if not 0.0 <= rule_weight <= 1.0:
        raise ValueError(f"rule_weight must be between 0 and 1, got {rule_weight}")

    breakdown: dict[str, int] = {}
    source_by_criterion: dict[str, str] = {}
    disagreements: list[str] = []

    for criterion in RUBRIC_CRITERIA:
        name = criterion["name"]
        max_score = criterion["max_score"]
        if name not in llm_score_breakdown:
            raise ValueError(f"LLM score breakdown is missing criterion '{name}'")
        llm_score = llm_score_breakdown[name]

        if name in AUDIO_PROXY_CRITERIA:
            rule_score = rule_result.score_breakdown.get(name, 0)
            blended = rule_weight * rule_score + (1 - rule_weight) * llm_score
            breakdown[name] = max(0, min(max_score, round(blended)))
            source_by_criterion[name] = "blended"

            if abs(rule_score - llm_score) >= max_score * DISAGREEMENT_THRESHOLD_FRACTION:
                disagreements.append(f"{name}: rule={rule_score} vs llm={llm_score} (max {max_score})")
        else:
            breakdown[name] = max(0, min(max_score, round(llm_score)))
            source_by_criterion[name] = "llm"

    total_score = sum(breakdown.values())
    assert 0 <= total_score <= MAX_TOTAL_SCORE

    notes = (
        f"Hybrid (M3): {', '.join(sorted(AUDIO_PROXY_CRITERIA))} blended with rule_weight={rule_weight}; "
        f"remaining criteria taken directly from the LLM."
    )
    if disagreements:
        notes += " Disagreements flagged: " + "; ".join(disagreements)

    return HybridScoreResult(
        score_breakdown=breakdown,
        total_score=total_score,
        source_by_criterion=source_by_criterion,
        disagreements=disagreements,
        notes=notes,
    )
