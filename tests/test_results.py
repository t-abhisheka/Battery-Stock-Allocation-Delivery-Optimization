from src import config, results


def test_result_path_name_and_sanitising():
    p = results.result_path("M1", "a/b\\c", "2")
    assert p.parent == config.RESULTS_DIR
    assert p.name == "M1_a_b_c_run2.jsonl"
    assert results.result_path("B1", "audio", "1").name == "B1_audio_run1.jsonl"


def test_round_trip(tmp_path):
    p = tmp_path / "sub" / "r.jsonl"
    results.append(p, {"id": "1", "note": "caf\u00e9"})
    results.append(p, {"id": "2", "ok": True})
    got = results.load(p)
    assert set(got) == {"1", "2"}
    assert got["1"]["note"] == "caf\u00e9"


def test_truncated_last_line_is_skipped(tmp_path):
    p = tmp_path / "r.jsonl"
    results.append(p, {"id": "1"})
    results.append(p, {"id": "2"})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"id": "3", "gr')
    assert set(results.load(p)) == {"1", "2"}


def test_missing_file(tmp_path):
    assert results.load(tmp_path / "none.jsonl") == {}


def test_default_evaluate_files_skip_demo_runs(tmp_path, monkeypatch):
    from src import main
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    for n in ("M1_m_run1.jsonl", "M1_m_rundemo.jsonl"):
        (tmp_path / n).write_text("")
    assert [p.name for p in main.default_result_files()] == ["M1_m_run1.jsonl"]
