import pytest

from src import config
from src.baseline.audio_features import AudioFeatures, features_text
from src.baseline.rule_scorer import grade_call
from src.scoring.knowledge import load_knowledge

K = load_knowledge(config.SAMPLE_KB_DIR)
BALANCED = AudioFeatures(duration_sec=180, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.1, speaking_rate_wps=2.5)


def test_only_audio_kpis_graded():
    assert set(grade_call(BALANCED, K)) == {5, 6, 9}


def test_two_level_kpi_caps_at_top_level():
    assert grade_call(BALANCED, K)[5] == "Satisfied"  # index 2, only 2 levels


def test_three_level_kpi_reaches_top():
    assert grade_call(BALANCED, K)[9] == "Excellent"


def test_silent_call_fails_every_audio_kpi():
    silent = AudioFeatures(duration_sec=30, talk_ratio=0, agent_talk_ratio=0, silence_ratio=1.0)
    assert set(grade_call(silent, K).values()) == {"Poor"}


@pytest.mark.parametrize("agent,idx", [(0.45, 2), (0.75, 2), (0.30, 1), (0.85, 1), (0.29, 0), (0.86, 0)])
def test_talk_balance_thresholds(agent, idx):
    f = AudioFeatures(duration_sec=60, talk_ratio=0.8, agent_talk_ratio=agent, silence_ratio=0.1)
    assert grade_call(f, K)[5] == K.kpis[4].levels[min(idx, 1)]


def test_pace_middle_level():
    f = AudioFeatures(duration_sec=60, talk_ratio=0.8, agent_talk_ratio=0.6, silence_ratio=0.25, speaking_rate_wps=3)
    assert grade_call(f, K)[9] == "Satisfied"


def test_features_text_format():
    assert "silence_ratio=0.10" in features_text(BALANCED)
    assert features_text(BALANCED).startswith("duration_sec=180.00, talk_ratio=0.80")
