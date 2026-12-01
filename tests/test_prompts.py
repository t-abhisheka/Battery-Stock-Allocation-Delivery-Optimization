import pytest

from src.prompts import (
    CallEvaluation,
    NaiveCallEvaluation,
    ScoreFromTranscript,
    TranscriptionResult,
    build_naive_prompt,
    build_rubric_prompt,
    build_score_from_transcript_prompt,
    build_transcribe_prompt,
)
from src.rubric import MAX_TOTAL_SCORE, RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]


def test_naive_prompt_mentions_the_max_total_and_nothing_about_the_rubric():
    prompt = build_naive_prompt()
    assert str(MAX_TOTAL_SCORE) in prompt
    for name in CRITERION_NAMES:
        assert name not in prompt


def test_naive_prompt_accepts_a_custom_max_total():
    prompt = build_naive_prompt(max_total=10)
    assert "10" in prompt
    assert str(MAX_TOTAL_SCORE) not in prompt or MAX_TOTAL_SCORE == 10


def test_naive_call_evaluation_has_no_breakdown_or_tone_fields():
    fields = NaiveCallEvaluation.model_fields
    assert set(fields) == {"total_score", "notes"}


def test_rubric_prompt_mentions_every_criterion_and_the_company_context():
    prompt = build_rubric_prompt()
    for name in CRITERION_NAMES:
        assert name in prompt
    assert "Homelands" in prompt


def test_call_evaluation_schema_has_one_field_per_criterion():
    fields = CallEvaluation.model_fields["score_breakdown"].annotation.model_fields
    assert set(fields) == set(CRITERION_NAMES)


def test_transcribe_prompt_says_nothing_about_scoring_or_the_rubric():
    prompt = build_transcribe_prompt()
    for name in CRITERION_NAMES:
        assert name not in prompt
    assert "score" not in prompt.lower()


def test_score_from_transcript_prompt_embeds_the_given_transcript():
    transcript = "Agent: Hello! Customer: Hi there."
    prompt = build_score_from_transcript_prompt(transcript)
    assert transcript in prompt
    for name in CRITERION_NAMES:
        assert name in prompt


def test_transcription_result_and_score_from_transcript_schemas_are_disjoint():
    assert set(TranscriptionResult.model_fields) == {"transcript", "customer_tone", "agent_tone"}
    assert set(ScoreFromTranscript.model_fields) == {"score_breakdown", "total_score", "notes"}


@pytest.mark.parametrize("tone", ["friendly", "neutral", "aggressive"])
def test_call_evaluation_accepts_each_valid_tone(tone):
    breakdown = {name: 0 for name in CRITERION_NAMES}
    evaluation = CallEvaluation(
        transcript="x", customer_tone=tone, agent_tone=tone,
        score_breakdown=breakdown, total_score=0, notes="",
    )
    assert evaluation.customer_tone == tone


def test_call_evaluation_rejects_an_invalid_tone():
    breakdown = {name: 0 for name in CRITERION_NAMES}
    with pytest.raises(Exception):
        CallEvaluation(
            transcript="x", customer_tone="furious", agent_tone="neutral",
            score_breakdown=breakdown, total_score=0, notes="",
        )
