import pytest

from src.baseline.rule_scorer import AudioFeatures, score_call
from src.pipeline.hybrid_scorer import combine
from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]


def _full_llm_breakdown(score: int = 2) -> dict[str, int]:
    return {name: score for name in CRITERION_NAMES}


def test_content_only_criteria_pass_through_llm_unchanged():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1))
    llm_breakdown = _full_llm_breakdown(score=2)
    result = combine(rule_result, llm_breakdown)

    assert result.score_breakdown["greeting_and_introduction"] == 2
    assert result.source_by_criterion["greeting_and_introduction"] == "llm"


def test_blendable_criteria_are_weighted_toward_llm():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.98, silence_ratio=0.1))
    # rule_result.score_breakdown["communication_skills"] == 1 (agent monologue)
    llm_breakdown = _full_llm_breakdown(score=3)
    result = combine(rule_result, llm_breakdown, rule_weight=0.3)

    expected = round(0.3 * 1 + 0.7 * 3)
    assert result.score_breakdown["communication_skills"] == expected
    assert result.source_by_criterion["communication_skills"] == "blended"


def test_total_is_recomputed_from_breakdown():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1))
    result = combine(rule_result, _full_llm_breakdown(score=2))
    assert result.total_score == sum(result.score_breakdown.values())
    assert 0 <= result.total_score <= MAX_TOTAL_SCORE


def test_large_rule_llm_gap_is_flagged_as_disagreement():
    # fast_convincing: silence/rate chosen so the rule score is 0 (rambling call).
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.5))
    llm_breakdown = _full_llm_breakdown(score=0)
    llm_breakdown["fast_convincing"] = 4  # LLM says perfectly efficient; rule says otherwise
    result = combine(rule_result, llm_breakdown)

    assert any("fast_convincing" in d for d in result.disagreements)


def test_missing_llm_criterion_raises():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1))
    incomplete = _full_llm_breakdown(score=2)
    del incomplete["project_usps"]
    with pytest.raises(ValueError):
        combine(rule_result, incomplete)


def test_invalid_rule_weight_raises():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1))
    with pytest.raises(ValueError):
        combine(rule_result, _full_llm_breakdown(), rule_weight=1.5)


def test_scores_never_exceed_rubric_max_or_go_negative():
    rule_result = score_call(AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1))
    # LLM scores at each criterion's max, to check clamping doesn't overshoot.
    llm_breakdown = {c["name"]: c["max_score"] for c in RUBRIC_CRITERIA}
    result = combine(rule_result, llm_breakdown)
    for criterion in RUBRIC_CRITERIA:
        assert 0 <= result.score_breakdown[criterion["name"]] <= criterion["max_score"]
