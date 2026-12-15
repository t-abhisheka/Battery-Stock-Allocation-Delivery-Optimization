import shutil

import pytest

from src import config
from src.scoring.knowledge import Knowledge, KnowledgeError, load_knowledge


def _copy_kb(tmp_path, edit=lambda t: t):
    shutil.copytree(config.SAMPLE_KB_DIR, tmp_path, dirs_exist_ok=True)
    f = tmp_path / "01_KPIs" / "Scoring.md"
    f.write_text(edit(f.read_text(encoding="utf-8")), encoding="utf-8")
    return tmp_path


def test_sample_kb_loads():
    k = load_knowledge(config.SAMPLE_KB_DIR)
    assert [p.number for p in k.kpis] == list(range(1, 12))
    assert k.audio_kpis == {5: "talk_balance", 6: "silence", 9: "pace"}
    assert k.points[1] == (4, 2, 1, 0)


def test_audio_kpis_optional(tmp_path):
    root = _copy_kb(tmp_path, lambda t: t.split("## Audio KPIs")[0])
    assert load_knowledge(root).audio_kpis == {}


def test_unknown_signal_rejected(tmp_path):
    root = _copy_kb(tmp_path, lambda t: t.replace("| 5 | talk_balance |", "| 5 | loudness |"))
    with pytest.raises(KnowledgeError, match="loudness"):
        load_knowledge(root)


def test_audio_kpi_must_exist(tmp_path):
    root = _copy_kb(tmp_path, lambda t: t.replace("| 5 | talk_balance |", "| 99 | pace |"))
    with pytest.raises(KnowledgeError, match="99"):
        load_knowledge(root)


def test_fingerprint_survives_json_round_trip():
    k = load_knowledge(config.SAMPLE_KB_DIR)
    assert Knowledge.from_json(k.to_json()).fingerprint == k.fingerprint


def test_knowledge_dir_resolves_relative_and_override(tmp_path):
    assert config.knowledge_dir("kb_sample") == config.PROJECT_ROOT / "kb_sample"
    assert config.knowledge_dir(str(tmp_path)) == tmp_path


def test_readme_is_not_reference(tmp_path):
    root = _copy_kb(tmp_path)
    (root / "02_Reference").mkdir(exist_ok=True)
    (root / "02_Reference" / "README.md").write_text("notes for humans", encoding="utf-8")
    assert not any("README" in name for name, _ in load_knowledge(root).reference)
