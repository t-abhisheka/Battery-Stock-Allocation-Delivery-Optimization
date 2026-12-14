"""Excel report from one result file: a Calls sheet and a By agent sheet. Agents appear only as codes."""
from pathlib import Path

import pandas as pd


def agent_codes(agents: list[str]) -> dict[str, str]:
    return {a: f"A{i:02d}" for i, a in enumerate(sorted(set(agents)), 1)}


def build_report(records: dict[str, dict], k, path: Path) -> None:
    codes = agent_codes([r.get("agent") or "" for r in records.values()])
    cats = sorted(k.points)
    rows = []
    for r in records.values():
        grades, pts = r.get("grades") or {}, r.get("points") or {}
        row = {"Id": r["id"], "Agent": codes[r.get("agent") or ""], "OK": bool(r.get("ok"))}
        row.update({f"kpi_{p.number}": grades.get(str(p.number)) for p in k.kpis})
        row.update({f"points_cat_{c}": (pts.get("categories") or {}).get(str(c), (pts.get("categories") or {}).get(c)) for c in cats})
        row.update({"Total": pts.get("total"), "Max": pts.get("max_total"), "Flags": "; ".join(r.get("flags") or [])})
        rows.append(row)
    calls = pd.DataFrame(rows)

    by = []
    for code, g in calls.groupby("Agent"):
        row = {"Agent": code, "Calls": len(g), "Mean total": g["Total"].mean()}
        for p in k.kpis:
            graded = g.loc[g["OK"], f"kpi_{p.number}"].dropna()
            graded = graded[graded != "N/A"]
            row[f"kpi_{p.number} fail rate"] = (graded == p.levels[0]).mean() if len(graded) else None
        by.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="xlsxwriter") as w:
        calls.drop(columns="OK").to_excel(w, sheet_name="Calls", index=False)
        pd.DataFrame(by).to_excel(w, sheet_name="By agent", index=False)
        for ws in w.sheets.values():
            ws.freeze_panes(1, 0)
