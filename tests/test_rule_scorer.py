from src.baseline.rule_scorer import AudioFeatures, score_call
from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

CRITERION_NAMES = {c["name"] for c in RUBRIC_CRITERIA}
CONTENT_ONLY_CRITERIA = CRITERION_NAMES - {
    "communication_skills",
    "voice_tone",
    "fast_convincing",
}


def test_breakdown_covers_every_rubric_criterion():
    features = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1)
    result = score_call(features)
    assert set(result.score_breakdown) == CRITERION_NAMES


def test_total_is_recomputed_from_breakdown():
    features = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1)
    result = score_call(features)
    assert result.total_score == sum(result.score_breakdown.values())


def test_content_only_criteria_are_always_zero():
    for features in [
        AudioFeatures(duration_sec=10, talk_ratio=0.1, agent_talk_ratio=0.1, silence_ratio=0.9),
        AudioFeatures(duration_sec=600, talk_ratio=0.95, agent_talk_ratio=0.9, silence_ratio=0.02, speaking_rate_wps=3.0),
    ]:
        result = score_call(features)
        for name in CONTENT_ONLY_CRITERIA:
            assert result.score_breakdown[name] == 0


def test_balanced_conversation_scores_full_communication_skills():
    features = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1)
    result = score_call(features)
    assert result.score_breakdown["communication_skills"] == 3


def test_agent_monologue_scores_low_communication_skills():
    features = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.98, silence_ratio=0.1)
    result = score_call(features)
    assert result.score_breakdown["communication_skills"] == 1


def test_fast_paced_low_silence_call_scores_full_fast_convincing():
    features = AudioFeatures(duration_sec=120, talk_ratio=0.9, agent_talk_ratio=0.6, silence_ratio=0.05, speaking_rate_wps=2.5)
    result = score_call(features)
    assert result.score_breakdown["fast_convincing"] == 4


def test_scores_never_exceed_rubric_max_or_go_negative():
    for criterion in RUBRIC_CRITERIA:
        max_score = criterion["max_score"]
        features = AudioFeatures(duration_sec=120, talk_ratio=0.9, agent_talk_ratio=0.6, silence_ratio=0.05, speaking_rate_wps=2.5)
        score = score_call(features).score_breakdown[criterion["name"]]
        assert 0 <= score <= max_score


def test_total_score_within_rubric_bounds():
    features = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1, speaking_rate_wps=2.5)
    result = score_call(features)
    assert 0 <= result.total_score <= MAX_TOTAL_SCORE
