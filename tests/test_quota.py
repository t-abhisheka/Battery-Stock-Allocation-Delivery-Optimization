from datetime import datetime, timedelta, timezone

import pytest

from src import gemini_client as gc
from src.pipeline import run_scoring
from src.pipeline.run_scoring import CallRow


@pytest.fixture
def log(tmp_path, monkeypatch):
    p = tmp_path / "sent.log"
    monkeypatch.setattr(gc, "SENT_LOG", p)
    slept = []
    monkeypatch.setattr(gc.time, "sleep", slept.append)
    return p, slept


def _write(p, times, model="m"):
    p.write_text("".join(f"{t.isoformat()} {model}\n" for t in times), encoding="utf-8")


def test_under_limit_does_not_wait_and_logs(log):
    p, slept = log
    gc._wait_for_quota("m")
    assert slept == [] and p.read_text().strip().endswith(" m")


def test_full_minute_waits_for_oldest_to_expire(log):
    p, slept = log
    now = datetime.now(timezone.utc)
    _write(p, [now - timedelta(seconds=50)] * 15 + [now - timedelta(seconds=120)] * 3)
    gc._wait_for_quota("m")
    assert len(slept) == 1 and 9 < slept[0] < 13


def test_other_model_does_not_count(log):
    p, slept = log
    _write(p, [datetime.now(timezone.utc)] * 20, model="other")
    gc._wait_for_quota("m")
    assert slept == []


def test_daily_limit_raises_and_stops_scoring(log, tmp_path):
    p, _ = log
    now = datetime.now(timezone.utc)
    _write(p, [now - timedelta(minutes=2)] * gc.RPD_LIMIT)
    with pytest.raises(gc.DailyLimitReached):
        gc._wait_for_quota("m")

    def scorer(row):
        gc._wait_for_quota("m")
        return {"id": row.id, "ok": True}
    rows = [CallRow(i, "A", tmp_path / "x.mp3") for i in "12"]
    assert run_scoring.score_calls(rows, "M1", tmp_path / "r.jsonl", scorer) == {"scored": 0, "skipped": 0, "failed": 0}
    assert not (tmp_path / "r.jsonl").exists()
