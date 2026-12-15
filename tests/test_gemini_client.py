from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors, types

from src import config, gemini_client
from src.prompts import build_schema, reference_parts
from src.scoring.knowledge import load_knowledge

k = load_knowledge(config.SAMPLE_KB_DIR)
KW = dict(model="m", max_retries=3, timeout_sec=1)


def _fake_uploaded_file(name: str = "files/fake"):
    uploaded = MagicMock()
    uploaded.state = types.FileState.ACTIVE
    uploaded.name = name
    return uploaded


def _answer(schema, **over):
    """A parsed answer instance of `schema` with every required field filled in."""
    levels = {f"kpi_{x.number}": {"level": x.levels[0], "evidence": "e", "reason": "r"} for x in k.kpis}
    data = dict(transcript="Agent: hi", customer_tone="neutral", agent_tone="friendly",
                fields={"f0": "x"}, do_not_score="none", grades=levels, special_cases=[],
                critical_fails=[], coaching_notes=[], instruction_attempt="")
    data.update(over)
    return schema.model_validate({n: v for n, v in data.items() if n in schema.model_fields})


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
    with patch("src.gemini_client.usage_tracker.record_call"), patch("src.gemini_client.time.sleep"):
        yield


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "call.wav"
    p.write_bytes(b"x")
    return p


def test_m1_returns_dict_with_system_instruction_and_reference(wav):
    client = _client_returning(_answer(build_schema(k)))
    out = gemini_client.evaluate(client, wav, k, "M1", **KW)
    assert out["transcript"] and out["grades"]["kpi_1"]["level"] == "Poor"
    kwargs = client.models.generate_content.call_args.kwargs
    assert "Quartzfern" in kwargs["config"].system_instruction
    assert kwargs["contents"][-1] is client.files.upload.return_value
    client.files.delete.assert_called_once_with(name="files/fake")


def test_b2_uses_schema_without_transcript_or_evidence(wav):
    client = _client_returning(_answer(build_schema(k, with_transcript=False, with_evidence=False)))
    out = gemini_client.evaluate(client, wav, k, "B2", **KW)
    assert "transcript" not in out and out["grades"]["kpi_1"] == {"level": "Poor"}
    assert "Quartzfern" not in client.models.generate_content.call_args.kwargs["config"].system_instruction


def test_m3_passes_features(wav):
    client = _client_returning(_answer(build_schema(k)))
    gemini_client.evaluate(client, wav, k, "M3", features_text="silence_ratio=0.12", **KW)
    assert "silence_ratio=0.12" in client.models.generate_content.call_args.kwargs["config"].system_instruction


def test_m2_makes_two_requests_and_merges(wav):
    from src.prompts import TranscriptOnly
    t = _answer(TranscriptOnly, transcript="Agent: hello", customer_tone="aggressive")
    g = _answer(build_schema(k, with_transcript=False))
    client = _client_returning(t, g)
    out = gemini_client.evaluate(client, wav, k, "M2", **KW)
    first, second = client.models.generate_content.call_args_list
    assert out["transcript"] == "Agent: hello" and out["customer_tone"] == "aggressive"
    assert out["grades"]["kpi_1"]["level"]
    assert client.files.upload.return_value in first.kwargs["contents"]
    assert "Agent: hello" in second.kwargs["contents"][-1]
    assert client.files.upload.return_value not in second.kwargs["contents"]
    client.files.delete.assert_called_once_with(name="files/fake")


def test_unparsed_response_raises_naming_file(wav):
    client = _client_returning(None)
    with pytest.raises(RuntimeError, match="call.wav"):
        gemini_client.evaluate(client, wav, k, "M1", **KW)


def test_retries_on_503_then_succeeds(wav):
    client = _client_returning()
    ok = MagicMock(parsed=_answer(build_schema(k)), usage_metadata=None)
    client.models.generate_content.side_effect = [errors.ServerError(503, {"error": {}}, None), ok]
    gemini_client.evaluate(client, wav, k, "M1", **KW)
    assert client.models.generate_content.call_count == 2


def test_retries_429_then_exhausts(wav):
    client = _client_returning()
    client.models.generate_content.side_effect = errors.ClientError(429, {"error": {}}, None)
    with pytest.raises(errors.ClientError):
        gemini_client.evaluate(client, wav, k, "M1", model="m", max_retries=2, timeout_sec=1)
    assert client.models.generate_content.call_count == 2


def test_non_429_client_error_raises(wav):
    client = _client_returning()
    client.models.generate_content.side_effect = errors.ClientError(404, {"error": {}}, None)
    with pytest.raises(errors.ClientError):
        gemini_client.evaluate(client, wav, k, "M1", **KW)
    assert client.models.generate_content.call_count == 1


def test_uploaded_file_deleted_on_failure(wav):
    client = MagicMock()
    client.files.upload.return_value = _fake_uploaded_file()
    client.models.generate_content.side_effect = errors.ClientError(400, {"error": {}}, None)
    with pytest.raises(errors.ClientError):
        gemini_client.evaluate(client, wav, k, "M1", **KW)
    client.files.delete.assert_called_once_with(name="files/fake")


def test_m1_and_m3_send_reference_and_same_upload(wav):
    sent = {}
    for method, extra in (("M1", {}), ("M3", {"features_text": "silence_ratio=0.12"})):
        client = _client_returning(_answer(build_schema(k)))
        gemini_client.evaluate(client, wav, k, method, **extra, **KW)
        sent[method] = (client.models.generate_content.call_args.kwargs["contents"], client.files.upload.call_args)
        assert sent[method][0][:-1] == reference_parts(k)
    assert sent["M1"][1] == sent["M3"][1]
