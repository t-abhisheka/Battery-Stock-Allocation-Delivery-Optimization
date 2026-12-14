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
