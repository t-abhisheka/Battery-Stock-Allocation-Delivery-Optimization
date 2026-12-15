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


def rec(i, grades=None, ok=True, ct="friendly", fp=None, dns="none"):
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
    rows = [{"Id": "1"}, {"Id": "2", "dns": "Unclear recording", "grades": {}}]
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
    k2 = dataclasses.replace(K, reference=(("a.md", "call 1234 was fine"),))
    assert check_leakage(["123"], k2) == [] and check_leakage(["1234"], k2) == ["1234"]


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
    rows = [{"Id": "1", "ct": "friendly"}, {"Id": "2", "ct": "aggressive"}, {"Id": "3", "dns": "Unclear recording", "grades": {}}]
    recs = {"1": rec("1"), "2": rec("2"), "3": rec("3", dns="Unclear recording")}
    s = run(tmp_path, rows, {"M1_x_run1": recs})["summary"].loc[0]
    assert s["customer_tone_accuracy"] == 0.5 and s["dns_agreement"] == 1.0


def test_gold_cells_are_stripped(tmp_path):
    path = write_gold(tmp_path, [{"Id": " 1 ", "grades": {n: g + " " for n, g in BEST.items()}}])
    s = evaluate_all(load_gold(path, K), {"M1_x_run1": {"1": rec("1")}}, K)["summary"].loc[0]
    assert s["mean_accuracy"] == 1.0 and s["total_exact"] == 1.0


def test_gold_dns_and_special_flags_validated(tmp_path):
    with pytest.raises(GoldError, match=r"Id 1.*do_not_score.*'Bogus'"):
        load_gold(write_gold(tmp_path, [{"Id": "1", "dns": "Bogus"}]), K)
    assert load_gold(write_gold(tmp_path, [{"Id": "1", "dns": "NONE"}]), K).loc[0, "do_not_score"] == "none"
    p = write_gold(tmp_path, [{"Id": "1"}])

    df = load_gold(p, K)
    df.loc[0, "special_cases"] = "Call transferred"
    df.to_csv(p, index=False)
    assert load_gold(p, K).loc[0, "special_cases"] == "Call transferred"
    df.loc[0, "special_cases"] = "Call transferred;Nope"
    df.to_csv(p, index=False)
    with pytest.raises(GoldError, match=r"Id 1.*special_cases.*'Nope'"):
        load_gold(p, K)


def test_result_file_without_common_calls_does_not_raise(tmp_path):
    t = run(tmp_path, [{"Id": "1"}], {"M1_x_run1": {"9": rec("9")}, "B1_a_run1": {"9": rec("9", {n: BEST[n] for n in AUDIO})}})
    assert list(t["summary"].N) == [0, 0]
    assert not [n for n in t if n.startswith("confusion_")]


def test_missing_predicted_tone_is_nan(tmp_path):
    s = run(tmp_path, [{"Id": "1", "ct": "friendly"}], {"B1_a_run1": {"1": rec("1", {n: BEST[n] for n in AUDIO}, ct=None)}})["summary"].loc[0]
    assert s["customer_tone_accuracy"] != s["customer_tone_accuracy"]


def test_summary_has_intervals(tmp_path):
    rows = [{"Id": str(i), "grades": BEST | {1: "Poor" if i % 2 else "Excellent"}} for i in range(1, 7)]
    recs = {str(i): rec(str(i), BEST | {1: "Poor" if i <= 3 else "Excellent"}) for i in range(1, 7)}
    s = run(tmp_path, rows, {"M1_x_run1": recs})["summary"].loc[0]
    for c in ("mean_kappa", "total_exact", "total_mae", "dns_agreement"):
        assert s[c + "_lo"] == s[c + "_lo"] and s[c + "_hi"] == s[c + "_hi"], c


def test_fast_kappa_matches_metrics():
    from src.evaluation.metrics import kpi_metrics
    from src.evaluation.run_experiments import _fast_kappa
    g, p = ["Poor", "Satisfied", "Excellent", "Poor", "Excellent"], ["Poor", "Excellent", "Excellent", "Satisfied", "Satisfied"]
    lv = ("Poor", "Satisfied", "Excellent")
    assert _fast_kappa(g, p, lv) == pytest.approx(kpi_metrics(g, p, lv)["kappa"])


def test_gold_tone_lowercased_and_validated(tmp_path):
    assert load_gold(write_gold(tmp_path, [{"Id": "1", "ct": "Friendly"}]), K).loc[0, "customer_tone"] == "friendly"
    with pytest.raises(GoldError, match=r"Id 1.*customer_tone.*'happy'"):
        load_gold(write_gold(tmp_path, [{"Id": "1", "ct": "happy"}]), K)


def test_constant_prediction_has_zero_kappa_in_both_functions():
    from src.evaluation.metrics import kpi_metrics
    from src.evaluation.run_experiments import _fast_kappa
    g, p, lv = ["Satisfied"] * 45 + ["Poor"] * 5, ["Satisfied"] * 50, ("Poor", "Satisfied", "Excellent")
    assert kpi_metrics(g, p, lv)["kappa"] == 0.0 and _fast_kappa(g, p, lv) == 0.0
    assert _fast_kappa(["Poor"] * 5, ["Poor"] * 5, lv) != _fast_kappa(["Poor"] * 5, ["Poor"] * 5, lv)  # one gold class: nan


def test_majority_kappa_zero_and_human2_summary_and_b1_dns_nan(tmp_path):
    rows = [{"Id": "1", "grades": BEST | {1: "Poor"}}, {"Id": "2"}, {"Id": "3"}]
    gold = load_gold(write_gold(tmp_path, rows), K)
    b1 = {i: rec(i, {n: BEST[n] for n in AUDIO}) for i in "123"}
    t = evaluate_all(gold, {"B1_audio_run1": b1}, K, second_grader=gold)
    maj = t["per_kpi"][(t["per_kpi"].method == "Majority") & (t["per_kpi"].kpi == "kpi_1")].iloc[0]
    assert maj["kappa"] == 0.0
    s = t["summary"].set_index("method")
    assert s.loc["Human2", "mean_accuracy"] == 1.0 and s.loc["Human2", "mean_kappa"] == s.loc["Human2", "mean_kappa"]
    assert s.loc["Human2", "mean_accuracy_lo"] == s.loc["Human2", "mean_accuracy_lo"]
    assert s.loc["B1_audio_run1", "dns_agreement"] != s.loc["B1_audio_run1", "dns_agreement"]
