import wave
from pathlib import Path

import numpy as np
import pytest

from src import config, results
from src.pipeline import run_scoring
from src.pipeline.run_scoring import CallRow
from src.scoring.knowledge import load_knowledge


def _rows(*ids):
    return [CallRow(i, "A" + i, Path("x.wav")) for i in ids]


def _ok(row):
    return {"id": row.id, "ok": True}


def test_rerun_skips_scored_calls(tmp_path):
    out = tmp_path / "r.jsonl"
    rows = _rows("1", "2", "3")
    assert run_scoring.score_calls(rows, "B1", out, _ok) == {"scored": 3, "skipped": 0, "failed": 0}
    assert run_scoring.score_calls(rows, "B1", out, _ok) == {"scored": 0, "skipped": 3, "failed": 0}


def test_crash_mid_file_rescores_cut_call(tmp_path):
    out = tmp_path / "r.jsonl"
    results.append(out, {"id": "1"})
    results.append(out, {"id": "2"})
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "3", "gr')
    seen = []

    def scorer(row):
        seen.append(row.id)
        return _ok(row)

    counts = run_scoring.score_calls(_rows("1", "2", "3"), "B1", out, scorer)
    assert seen == ["3"] and counts["scored"] == 1 and counts["skipped"] == 2
    assert results.load(out)["3"]["ok"] is True


def test_exception_becomes_failed_record(tmp_path):
    out = tmp_path / "r.jsonl"

    def boom(row):
        raise RuntimeError("boom")

    base = {"method": "M1", "model": "m", "run": "1", "kb_fingerprint": "f"}
    counts = run_scoring.score_calls(_rows("1"), "M1", out, boom, base=base)
    rec = results.load(out)["1"]
    assert counts["failed"] == 1
    assert rec["ok"] is False and rec["reason"] == "llm_call_failed"
    assert rec["method"] == "M1" and rec["kb_fingerprint"] == "f" and rec["grades"] == {}


@pytest.fixture
def wav_30s(tmp_path):
    p = tmp_path / "rec" / "a.wav"
    p.parent.mkdir()
    rng = np.random.default_rng(0)
    t = np.arange(30 * 16000) / 16000
    x = (np.sin(2 * np.pi * 220 * t) * (t % 3 < 2) * 8000 + rng.normal(0, 200, t.size)).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    return p


class _S:
    def getint(self, *a, **k):
        return k.get("fallback")


def test_b1_record_has_only_audio_kpis(tmp_path, wav_30s, monkeypatch):
    monkeypatch.setattr(config, "RECORDINGS_DIR", wav_30s.parent)
    monkeypatch.setattr(config, "INTERIM_DIR", tmp_path / "interim")
    k = load_knowledge(config.SAMPLE_KB_DIR)
    row = CallRow("1", "A1", wav_30s)
    rec = run_scoring.score_one(row, "B1", k, client=None, model="audio", run="1", settings=_S())
    assert rec["ok"] and rec["model"] == "audio" and rec["points"] is None
    assert set(rec["grades"]) == {str(n) for n in k.audio_kpis}
    assert rec["features"] and rec["do_not_score"] == "none"


def test_missing_recording_is_recorded_not_raised(tmp_path):
    k = load_knowledge(config.SAMPLE_KB_DIR)
    row = CallRow("1", "A1", tmp_path / "nope.wav")
    rec = run_scoring.score_one(row, "B1", k, client=None, model="audio", run="1", settings=_S())
    assert rec["ok"] is False and rec["reason"] == "recording_not_found"
    assert rec["id"] == "1" and rec["grades"] == {}


def test_failed_llm_call_is_retried_on_rerun(tmp_path):
    out = tmp_path / "r.jsonl"
    results.append(out, {"id": "1", "ok": False, "reason": "llm_call_failed"})
    results.append(out, {"id": "2", "ok": False, "reason": "audio_prep_failed"})
    seen = []

    def scorer(row):
        seen.append(row.id)
        return _ok(row)

    run_scoring.score_calls(_rows("1", "2"), "M1", out, scorer)
    assert seen == ["1"]
    assert results.load(out)["1"]["ok"] is True


def test_load_rows_empty_agent_is_empty_string(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path)
    csv = tmp_path / "w.csv"
    csv.write_text("Id,Agent,RecordingFile\n1,,a.wav\n2,A2,b.wav\n", encoding="utf-8")
    rows = run_scoring.load_rows(csv)
    assert [r.agent for r in rows] == ["", "A2"]


def _good_raw(k):
    return {
        "grades": {f"kpi_{x.number}": {"level": x.levels[-1], "evidence": "e"} for x in k.kpis},
        "do_not_score": "none", "special_cases": [], "transcript": "hi",
    }


@pytest.fixture
def gem(tmp_path, wav_30s, monkeypatch):
    monkeypatch.setattr(config, "RECORDINGS_DIR", wav_30s.parent)
    monkeypatch.setattr(config, "INTERIM_DIR", tmp_path / "interim")
    calls = []
    k = load_knowledge(config.SAMPLE_KB_DIR)
    state = {"raw": _good_raw(k)}

    def fake(client, audio_path, k, method, **kw):
        calls.append((audio_path, method, kw))
        return state["raw"]

    monkeypatch.setattr(run_scoring.gemini_client, "evaluate", fake)
    return k, calls, state, CallRow("1", "A1", wav_30s)


def test_m3_sends_original_recording_with_features(gem, tmp_path):
    k, calls, _, row = gem
    rec = run_scoring.score_one(row, "M3", k, client=None, model="m", run="1", settings=_S())
    assert rec["ok"] and rec["features"] and rec["transcript"] == "hi"
    path, method, kw = calls[0]
    assert path == row.recording and method == "M3" and kw["features_text"]


@pytest.mark.parametrize("method", ["B2", "M1", "M2"])
def test_gemini_methods_skip_wav_cache(gem, tmp_path, method):
    k, calls, _, row = gem
    rec = run_scoring.score_one(row, method, k, client=None, model="m", run="1", settings=_S())
    assert rec["ok"] and rec["features"] is None and calls[0][2]["features_text"] is None
    assert not (tmp_path / "interim").exists()


def test_agent_type_from_knowledge_base(gem):
    k, calls, _, row = gem
    k.agent_types["A1"] = "SM"
    run_scoring.score_one(CallRow("1", " A1 ", row.recording), "M1", k, client=None, model="m", run="1", settings=_S())
    run_scoring.score_one(CallRow("2", "A9", row.recording), "M1", k, client=None, model="m", run="1", settings=_S())
    assert [c[2]["agent_type"] for c in calls] == ["SM", "unknown"]


def test_invalid_answer_is_llm_response_invalid(gem):
    k, _, state, row = gem
    state["raw"] = {"grades": None}
    rec = run_scoring.score_one(row, "M1", k, client=None, model="m", run="1", settings=_S())
    assert rec["ok"] is False and rec["reason"] == "llm_response_invalid"


@pytest.mark.parametrize("method", ["M1", "M3"])
def test_gemini_missing_recording(gem, tmp_path, method):
    k, calls, _, _ = gem
    row = CallRow("1", "A1", tmp_path / "nope.wav")
    rec = run_scoring.score_one(row, method, k, client=None, model="m", run="1", settings=_S())
    assert rec["reason"] == "recording_not_found" and not calls


def test_record_from_other_knowledge_base_is_rescored(tmp_path):
    out = tmp_path / "r.jsonl"
    results.append(out, {"id": "1", "ok": True, "kb_fingerprint": "old"})
    results.append(out, {"id": "2", "ok": True, "kb_fingerprint": "new"})
    seen = []

    def scorer(row):
        seen.append(row.id)
        return {"id": row.id, "ok": True, "kb_fingerprint": "new"}

    run_scoring.score_calls(_rows("1", "2"), "M1", out, scorer, base={"kb_fingerprint": "new"})
    assert seen == ["1"] and results.load(out)["1"]["kb_fingerprint"] == "new"


def test_audio_prep_failure_keeps_detail(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path)
    monkeypatch.setattr(config, "INTERIM_DIR", tmp_path / "interim")
    p = tmp_path / "short.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000 * 5)
    k = load_knowledge(config.SAMPLE_KB_DIR)
    for method in ("B1", "M3"):
        rec = run_scoring.score_one(CallRow("1", "A1", p), method, k, client=None, model="m", run="1", settings=_S())
        assert rec["reason"] == "audio_prep_failed" and rec["flags"] == ["duration 5.0s below minimum 20.0s"]
