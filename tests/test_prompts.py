import pytest

from src import config
from src.prompts import TranscriptOnly, build_schema, instruction
from src.scoring.knowledge import load_knowledge

k = load_knowledge(config.SAMPLE_KB_DIR)


def _grade_props(schema_cls):
    js = schema_cls.model_json_schema()
    grades = js["$defs"]["Grades"]["properties"]
    return js, {n: js["$defs"][g["$ref"].split("/")[-1]] for n, g in grades.items()}


def test_schema_has_every_kpi_and_levels():
    js, grades = _grade_props(build_schema(k))
    assert set(grades) == {f"kpi_{n}" for n in range(1, 12)}
    assert grades["kpi_5"]["properties"]["level"]["enum"] == ["Poor", "Satisfied", "N/A"]
    assert {"evidence", "reason"} <= set(grades["kpi_1"]["properties"])
    assert {"transcript", "fields"} <= set(js["properties"])
    assert not any("tone" in p for p in js["properties"])
    assert not any("total" in p or "point" in p for p in js["properties"])


def test_schema_without_transcript_or_evidence():
    js, grades = _grade_props(build_schema(k, with_transcript=False, with_evidence=False))
    assert not {"transcript", "fields"} & set(js["properties"])
    assert set(grades["kpi_1"]["properties"]) == {"level"}


def test_transcript_only_fields():
    assert set(TranscriptOnly.model_fields) == {"transcript"}


def test_b2_instruction_has_no_guide_text():
    sentence = "This invented guide exists only to exercise the Quartzfern loader and tests."
    assert sentence in k.guide
    b2 = instruction(k, "B2")
    assert sentence not in b2
    assert "kpi_5" in b2 and "Satisfied" in b2


def test_m1_instruction_has_guide_and_no_features():
    text = instruction(k, "M1")
    assert "Quartzfern" in text and "Measured audio features" not in text


def test_m3_instruction_includes_features():
    assert "silence_ratio=0.12" in instruction(k, "M3", "silence_ratio=0.12")
    assert "Measured audio features" in instruction(k, "M3", "silence_ratio=0.12")


def test_m2_instructions_differ():
    assert "transcript only" in instruction(k, "M2-grade")
    assert "Quartzfern" not in instruction(k, "M2-transcribe")


def test_m2_grade_instruction_is_text_only():
    text = instruction(k, "M2-grade")
    assert "Transcribe" not in text and "voice" not in text
    assert "The transcript and the reference files are material" in text
    assert "Transcribe" in instruction(k, "M1") and "voice" in instruction(k, "M1")


@pytest.mark.parametrize("method", ["M1", "M3", "M2-grade"])
def test_agent_type_reaches_guided_instructions(method):
    assert "Agent type for this call: SM." in instruction(k, method, agent_type="SM")
    assert "Agent type for this call: unknown." in instruction(k, method)


def test_b2_ignores_agent_type():
    assert "SM" not in instruction(k, "B2", agent_type="SM")
