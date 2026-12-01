from src.pipeline.validation import validate_call_evaluation
from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]


def _valid_breakdown(score: int = 2) -> dict[str, int]:
    return {name: score for name in CRITERION_NAMES}


def _valid_evaluation(**overrides) -> dict:
    base = {
        "transcript": "Agent: hello...",
        "customer_tone": "friendly",
        "agent_tone": "neutral",
        "score_breakdown": _valid_breakdown(),
        "total_score": sum(_valid_breakdown().values()),
        "notes": "fine",
    }
    base.update(overrides)
    return base


def test_well_formed_evaluation_passes_through_with_no_flags():
    result = validate_call_evaluation(_valid_evaluation())
    assert result.ok
    assert result.flags == []
    assert result.total_score == sum(_valid_breakdown().values())
    assert result.customer_tone == "friendly"
    assert result.agent_tone == "neutral"


def test_missing_criterion_defaults_to_zero_and_is_flagged():
    breakdown = _valid_breakdown()
    del breakdown["project_usps"]
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    assert result.score_breakdown["project_usps"] == 0
    assert any("project_usps" in f and "missing" in f for f in result.flags)
    assert result.ok


def test_out_of_range_score_is_clamped_and_flagged():
    breakdown = _valid_breakdown()
    breakdown["project_location"] = 99
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    max_score = next(c["max_score"] for c in RUBRIC_CRITERIA if c["name"] == "project_location")
    assert result.score_breakdown["project_location"] == max_score
    assert any("project_location" in f and "clamped" in f for f in result.flags)


def test_negative_score_is_clamped_to_zero():
    breakdown = _valid_breakdown()
    breakdown["voice_tone"] = -5
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    assert result.score_breakdown["voice_tone"] == 0


def test_mismatched_total_is_recomputed_and_flagged():
    result = validate_call_evaluation(_valid_evaluation(total_score=9999))
    assert result.total_score == sum(_valid_breakdown().values())
    assert any("total_score" in f for f in result.flags)


def test_invalid_tone_defaults_and_is_flagged():
    result = validate_call_evaluation(_valid_evaluation(customer_tone="furious"))
    assert result.customer_tone == "neutral"
    assert any("customer_tone" in f for f in result.flags)


def test_missing_score_breakdown_is_not_ok():
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=None))
    assert not result.ok
    assert result.total_score == 0
    assert all(score == 0 for score in result.score_breakdown.values())


def test_unknown_criteria_are_ignored_and_flagged():
    breakdown = _valid_breakdown()
    breakdown["made_up_criterion"] = 10
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    assert "made_up_criterion" not in result.score_breakdown
    assert any("made_up_criterion" in f for f in result.flags)


def test_non_numeric_score_defaults_to_zero_and_is_flagged():
    breakdown = _valid_breakdown()
    breakdown["adaptive_skills"] = "lots"
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    assert result.score_breakdown["adaptive_skills"] == 0
    assert any("adaptive_skills" in f and "non-numeric" in f for f in result.flags)


def test_total_always_within_rubric_bounds():
    breakdown = {name: 1000 for name in CRITERION_NAMES}
    result = validate_call_evaluation(_valid_evaluation(score_breakdown=breakdown))
    assert 0 <= result.total_score <= MAX_TOTAL_SCORE
