import openpyxl

from src import config, report
from src.scoring.knowledge import load_knowledge

K = load_knowledge(config.SAMPLE_KB_DIR)


def rec(i, agent, level, total=5, ok=True):
    grades = {str(p.number): p.levels[0 if level == "fail" else -1] for p in K.kpis}
    return {"id": i, "agent": agent, "ok": ok, "grades": grades if ok else {}, "flags": ["x"],
            "points": {"categories": {"1": 3, "2": 1}, "total": total, "max_total": 9, "needs_review": []} if ok else None}


def test_agent_codes():
    assert report.agent_codes(["9", "3", "9"]) == {"3": "A01", "9": "A02"}


def test_workbook_sheets_and_no_raw_agent(tmp_path):
    records = {"1": rec("1", "Nimal", "fail", 2), "2": rec("2", "Nimal", "pass", 6),
               "3": rec("3", "Kamal", "pass", 8), "4": rec("4", "Kamal", "pass", ok=False)}
    path = tmp_path / "r.xlsx"
    report.build_report(records, K, path)
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Calls", "By agent"]
    cells = [str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None]
    assert not any("Nimal" in c or "Kamal" in c for c in cells)
    by = {r[0].value: [c.value for c in r] for r in wb["By agent"].iter_rows(min_row=2)}
    assert by["A02"][1:3] == [2, 4.0]  # Nimal: 2 calls, mean of 2 and 6
    assert by["A02"][3] == 0.5  # first KPI: failed 1 of 2
    assert by["A01"][1:3] == [2, 8.0]  # Kamal: failed record has no points
