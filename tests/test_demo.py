from pathlib import Path

import pandas as pd

from src import config, demo
from src.pipeline.run_scoring import CallRow
from src.scoring.knowledge import load_knowledge

K = load_knowledge(config.SAMPLE_KB_DIR)


def fake(method):
    def scorer(row):
        if method == "M1":
            return {"id": row.id, "ok": False, "reason": "llm_call_failed", "grades": {}, "kb_fingerprint": K.fingerprint}
        feats = {"duration_sec": 61.5} if method == "B1" else None
        return {"id": row.id, "ok": True, "kb_fingerprint": K.fingerprint, "grades": {"1": "Poor"}, "features": feats,
                "points": {"total": 3, "max_total": 9}}
    return scorer


def test_run_demo_stages(tmp_path):
    rows = [CallRow("7", "Nimal", Path("a.wav"))]
    scorers = {m: (fake(m), tmp_path / f"{m}.jsonl") for m in ("B1", "B2", "M1")}
    gold = pd.DataFrame([{"Id": "7", "kpi_1": "Excellent"}])
    lines = []
    demo.run_demo(rows, K, scorers, gold, out=lines.append)
    text = "\n".join(lines)
    heads = ["1. Call", "2. Audio", "3. B1", "4. B2", "5. M1", "Human grade"]
    pos = [text.index(h) for h in heads]
    assert pos == sorted(pos)
    assert "Nimal" not in text and "A01" in text
    assert "61.5" in text and "kpi_1=Poor" in text and "3/9" in text
    assert "failed: llm_call_failed" in text and "kpi_1=Excellent" in text
    # second run reuses the files: nothing is scored again
    demo.run_demo(rows, K, {m: (lambda r: 1 / 0, p) for m, (_, p) in scorers.items()}, None, out=lines.append)
    assert "Human grade: not graded yet" in lines[-1] or any("not graded yet" in l for l in lines)


def test_demo_shows_audio_prep_detail(tmp_path):
    rec = {"id": "7", "ok": False, "reason": "audio_prep_failed", "grades": {},
           "flags": ["duration 12.7s below minimum 20.0s"], "kb_fingerprint": K.fingerprint}
    rows = [CallRow("7", "Nimal", Path("a.wav"))]
    lines = []
    demo.run_demo(rows, K, {"B1": (lambda r: rec, tmp_path / "B1.jsonl")}, None, out=lines.append)
    text = "\n".join(lines)
    assert "failed: audio_prep_failed (duration 12.7s below minimum 20.0s)" in text
    assert "audio not usable: audio_prep_failed (duration 12.7s below minimum 20.0s)" in text
