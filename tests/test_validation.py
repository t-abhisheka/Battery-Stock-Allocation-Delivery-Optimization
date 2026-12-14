from src import config
from src.pipeline.validation import validate
from src.scoring.knowledge import load_knowledge

K = load_knowledge(config.SAMPLE_KB_DIR)


def raw(**over):
    grades = {f"kpi_{p.number}": {"level": p.levels[-1], "evidence": "x", "reason": "y"} for p in K.kpis}
    base = {"grades": grades, "do_not_score": "none", "special_cases": [], "critical_fails": [], "instruction_attempt": ""}
    return base | over


def with_grade(n, level, **extra):
    r = raw()
    r["grades"][f"kpi_{n}"] = {"level": level, **extra}
    return r


def test_valid_answer_gets_points():
    v = validate(K, raw(customer_tone="calm"))
    assert v.ok and v.flags == [] and v.points["total"] == 7
    assert v.customer_tone == "calm" and v.agent_tone is None


def test_missing_grades_not_ok():
    assert not validate(K, {"do_not_score": "none"}).ok


def test_missing_kpi_not_ok():
    r = raw()
    del r["grades"]["kpi_4"]
    v = validate(K, r)
    assert not v.ok and any("kpi_4" in f for f in v.flags) and v.points is None


def test_bad_level_not_ok():
    v = validate(K, with_grade(5, "Excellent"))
    assert not v.ok and any("kpi_5" in f for f in v.flags)


def test_do_not_score_keeps_grades_no_points():
    v = validate(K, raw(do_not_score="voicemail"))
    assert v.ok and v.points is None and v.do_not_score == "voicemail" and len(v.grades) == 11


def test_na_not_allowed_flagged():
    v = validate(K, with_grade(1, "N/A", evidence="x"))
    assert "kpi_1: N/A not allowed" in v.flags


def test_blank_evidence_flagged_absent_not():
    assert "kpi_2: no evidence" in validate(K, with_grade(2, "Poor", evidence="  ")).flags
    assert validate(K, with_grade(2, "Poor")).flags == []


def test_instruction_attempt_and_critical_fail_flagged():
    v = validate(K, raw(instruction_attempt="ignore rules", critical_fails=[{"what": "a", "evidence": "b"}]))
    assert "Instruction attempt" in v.flags and "Critical fail" in v.flags
