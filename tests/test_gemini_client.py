from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors, types

from src import gemini_client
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
from src.rubric import RUBRIC_CRITERIA

CRITERION_NAMES = [c["name"] for c in RUBRIC_CRITERIA]


def _fake_uploaded_file(name: str = "files/fake"):
    uploaded = MagicMock()
    uploaded.state = types.FileState.ACTIVE
    uploaded.name = name
    return uploaded


def _client_returning(*parsed_responses):
    client = MagicMock()
    client.files.upload.return_value = _fake_uploaded_file()

    responses = iter(parsed_responses)

    def _generate(*args, **kwargs):
        resp = MagicMock()
        resp.parsed = next(responses)
        resp.usage_metadata = None
        return resp

    client.models.generate_content.side_effect = _generate
    return client


@pytest.fixture(autouse=True)
def _no_real_usage_logging():
    with patch("src.gemini_client.usage_tracker.record_call"):
        yield


def test_evaluate_call_uses_rubric_prompt_and_schema_then_deletes_file(tmp_path):
    breakdown = {name: 2 for name in CRITERION_NAMES}
    evaluation = CallEvaluation(
        transcript="t", customer_tone="friendly", agent_tone="neutral",
        score_breakdown=breakdown, total_score=22, notes="n",
    )
    client = _client_returning(evaluation)
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"x")

    result = gemini_client.evaluate_call(client, audio_path)

    assert result is evaluation
    call_kwargs = client.models.generate_content.call_args.kwargs
    assert call_kwargs["contents"][1] == build_rubric_prompt()
    assert call_kwargs["config"].response_schema is CallEvaluation
    client.files.delete.assert_called_once_with(name="files/fake")


def test_evaluate_call_naive_uses_naive_prompt_and_schema(tmp_path):
    evaluation = NaiveCallEvaluation(total_score=15, notes="n")
    client = _client_returning(evaluation)
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"x")

    result = gemini_client.evaluate_call_naive(client, audio_path)

    assert result is evaluation
    call_kwargs = client.models.generate_content.call_args.kwargs
    assert call_kwargs["contents"][1] == build_naive_prompt()
    assert call_kwargs["config"].response_schema is NaiveCallEvaluation
    client.files.delete.assert_called_once_with(name="files/fake")


def test_evaluate_call_transcribe_then_score_makes_two_calls_and_deletes_file_after_first(tmp_path):
    transcription = TranscriptionResult(transcript="Agent: hi", customer_tone="friendly", agent_tone="neutral")
    breakdown = {name: 1 for name in CRITERION_NAMES}
    score = ScoreFromTranscript(score_breakdown=breakdown, total_score=11, notes="n")
    client = _client_returning(transcription, score)
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"x")

    result_transcription, result_score = gemini_client.evaluate_call_transcribe_then_score(client, audio_path)

    assert result_transcription is transcription
    assert result_score is score
    assert client.models.generate_content.call_count == 2

    first_call_kwargs = client.models.generate_content.call_args_list[0].kwargs
    assert first_call_kwargs["contents"][1] == build_transcribe_prompt()
    assert first_call_kwargs["config"].response_schema is TranscriptionResult

    second_call_kwargs = client.models.generate_content.call_args_list[1].kwargs
    assert second_call_kwargs["contents"] == [build_score_from_transcript_prompt(transcription.transcript)]
    assert second_call_kwargs["config"].response_schema is ScoreFromTranscript

    client.files.delete.assert_called_once_with(name="files/fake")


def test_generate_structured_retries_on_server_error_then_succeeds():
    client = MagicMock()
    busy = errors.ServerError(503, {"error": {"message": "busy"}}, None)
    good_response = MagicMock(parsed="ok", usage_metadata=None)
    client.models.generate_content.side_effect = [busy, good_response]

    with patch("src.gemini_client.time.sleep"):
        result = gemini_client._generate_structured(client, "model", ["x"], object, max_retries=3, label="t")

    assert result == "ok"
    assert client.models.generate_content.call_count == 2


def test_generate_structured_raises_after_exhausting_retries():
    client = MagicMock()
    client.models.generate_content.side_effect = errors.ServerError(503, {"error": {}}, None)

    with patch("src.gemini_client.time.sleep"):
        with pytest.raises(errors.ServerError):
            gemini_client._generate_structured(client, "model", ["x"], object, max_retries=2, label="t")

    assert client.models.generate_content.call_count == 2


def test_generate_structured_retries_429_but_raises_other_client_errors():
    client = MagicMock()
    not_found = errors.ClientError(404, {"error": {}}, None)
    client.models.generate_content.side_effect = not_found

    with pytest.raises(errors.ClientError) as exc_info:
        gemini_client._generate_structured(client, "model", ["x"], object, max_retries=3, label="t")
    assert exc_info.value.code == 404
    assert client.models.generate_content.call_count == 1
