import openpyxl

from src.evaluation.import_sheet import read_sheet


def test_read_sheet_layout(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None, "ANNA", 3, "BEN", None])
    ws.append([None, "Rec_01", None, "Rec_02", None])
    for n in range(1, 4):
        ws.append([f"KPI {n}", "Poor" if n == 2 else "Satisfied", None, " N/A ", None])
    ws.append([None, None, 5, None, None])
    path = tmp_path / "g.xlsx"
    wb.save(path)
    a, b = read_sheet(path, 3)
    assert (a["Id"], a["Agent"], a["levels"], a["sheet_total"]) == ("Rec_01", "ANNA", {1: "Satisfied", 2: "Poor", 3: "Satisfied"}, 5)
    assert (b["Id"], b["Agent"], b["levels"][1], b["sheet_total"]) == ("Rec_02", "BEN", "N/A", None)
