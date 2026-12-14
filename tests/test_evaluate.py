import json
import warnings

import pytest

from src import config
from src.evaluation.run_experiments import (
    GoldError, check_fingerprints, check_leakage, evaluate_all, gold_columns, load_gold,
)
from src.scoring.knowledge import load_knowledge

K = load_knowledge(config.SAMPLE_KB_DIR)
BEST = {p.number: p.levels[-1] for p in K.kpis}
AUDIO = sorted(K.audio_kpis)


def write_gold(tmp_path, rows):
    cols = gold_columns(K)
    lines = [",".join(cols)]
    for r in rows:
        grades = r.get("grades", BEST)
        cells = {"Id": r["Id"], "do_not_score": r.get("dns", ""), "special_cases": "", "customer_tone": r.get("ct", ""), "agent_tone": ""}
        cells.update({f"kpi_{n}": g for n, g in grades.items()})
        lines.append(",".join(cells.get(c, "") for c in cols))
    path = tmp_path / "grades.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def rec(i, grades=None, ok=True, ct="calm", fp=None, dns="none"):
    grades = BEST if grades is None else grades
    pts = {"total": 7} if ok else None
    return {"id": i, "ok": ok, "kb_fingerprint": fp or K.fingerprint, "do_not_score": dns if ok else None,
            "grades": {str(n): g for n, g in grades.items()} if ok else {}, "points": pts, "customer_tone": ct}


def run(tmp_path, gold_rows, methods, **kw):
    return evaluate_all(load_gold(write_gold(tmp_path, gold_rows), K), methods, K, **kw)


def test_gold_typo_names_row_and_kpi(tmp_path):
    path = write_gold(tmp_path, [{"Id": "7", "grades": BEST | {3: "poor"}}])
    with pytest.raises(GoldError, match=r"Id 7.*kpi_3.*'poor'"):
        load_gold(path, K)


def test_do_not_score_row_with_blank_kpis_is_excluded(tmp_path):
    rows = [{"Id": "1"}, {"Id": "2", "dns": "Not analysable", "grades": {}}]
    t = run(tmp_path, rows, {"M1_x_run1": {"1": rec("1"), "2": rec("2")}})
    assert t["summary"].loc[0, "N"] == 1


def test_scored_row_with_blank_kpi_is_error(tmp_path):
    with pytest.raises(GoldError, match="kpi_2"):
        load_gold(write_gold(tmp_path, [{"Id": "1", "grades": {n: g for n, g in BEST.items() if n != 2}}]), K)


def test_failed_record_counts_in_failure_rate_only(tmp_path):
    rows = [{"Id": str(i)} for i in (1, 2, 3)]
    recs = {"1": rec("1"), "2": rec("2"), "3": rec("3", ok=False)}
    s = run(tmp_path, rows, {"M1_x_run1": recs})["summary"].loc[0]
    assert s["failure_rate"] == pytest.approx(1 / 3) and s["N"] == 2


def test_fingerprint_mismatch_stops(tmp_path):
    methods = {"good": {"1": rec("1")}, "bad": {"1": rec("1", fp="other")}}
    assert check_fingerprints(methods, K) == ["bad"]


def test_leakage_found():
    import dataclasses
    k = dataclasses.replace(K, reference=(("a.md", "call 99713577 was fine"),))
    assert check_leakage(["99713577", "1234"], k) == ["99713577"]
    assert check_leakage(["1234"], K) == []


def test_b1_only_audio_kpis_in_per_kpi(tmp_path):
    b1 = {"1": rec("1", {n: BEST[n] for n in AUDIO})}
    t = run(tmp_path, [{"Id": "1"}], {"B1_audio_run1": b1})
    got = t["per_kpi"]
    assert sorted(got[got.method == "B1_audio_run1"].kpi) == [f"kpi_{n}" for n in AUDIO]
    assert f"confusion_B1_audio_run1_kpi_{AUDIO[0]}" in t


def test_disagreements_lists_audio_kpi_differences(tmp_path):
    b1 = {"1": rec("1", {n: "Poor" for n in AUDIO})}
    m1 = {"1": rec("1")}
    t = run(tmp_path, [{"Id": "1"}], {"B1_audio_run1": b1, "M1_x_run1": m1})
    d = t["disagreements"]
    assert list(d.columns) == ["Id", "kpi", "B1", "M1"] and len(d) == len(AUDIO)
    assert set(d.B1) == {"Poor"} and set(d.M1) == {"Satisfied", "Excellent"}


def test_majority_human2_differences_and_no_warnings(tmp_path):
    rows = [{"Id": "1"}, {"Id": "2"}, {"Id": "3", "grades": BEST | {1: "Poor"}}]
    path = write_gold(tmp_path, rows)
    gold = load_gold(path, K)
    m1 = {i: rec(i) for i in "123"}
    b1 = {i: rec(i, {n: "Poor" for n in AUDIO}) for i in "123"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = evaluate_all(gold, {"M1_x_run1": m1, "B1_audio_run1": b1}, K, second_grader=gold)
    assert {"Majority", "Human2"} <= set(t["per_kpi"].method)
    d = t["differences"].iloc[0]
    assert d["other"] == "B1_audio_run1" and d["difference"] > 0 and d["lo"] <= d["difference"] <= d["hi"] + 1e-9
    s = t["summary"].set_index("method")
    assert s.loc["M1_x_run1", "total_exact"] == pytest.approx(2 / 3)
    assert s.loc["M1_x_run1", "customer_tone_accuracy"] != s.loc["M1_x_run1", "customer_tone_accuracy"]  # gold tone blank


def test_tone_and_dns_agreement(tmp_path):
    rows = [{"Id": "1", "ct": "calm"}, {"Id": "2", "ct": "angry"}, {"Id": "3", "dns": "Not analysable", "grades": {}}]
    recs = {"1": rec("1"), "2": rec("2"), "3": rec("3", dns="Not analysable")}
    s = run(tmp_path, rows, {"M1_x_run1": recs})["summary"].loc[0]
    assert s["customer_tone_accuracy"] == 0.5 and s["dns_agreement"] == 1.0
