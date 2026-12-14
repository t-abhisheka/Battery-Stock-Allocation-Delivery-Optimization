"""Checks a model's level answer against the knowledge base, then computes points in code."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.scoring.knowledge import Knowledge
from src.scoring.points import score


@dataclass
class Validated:
    ok: bool
    grades: dict[int, str] = field(default_factory=dict)
    do_not_score: str = "none"
    special_cases: list[str] = field(default_factory=list)
    points: dict | None = None
    customer_tone: str | None = None
    agent_tone: str | None = None
    flags: list[str] = field(default_factory=list)


def validate(k: Knowledge, raw: dict) -> Validated:
    v = Validated(
        ok=True,
        do_not_score=raw.get("do_not_score") or "none",
        special_cases=list(raw.get("special_cases") or []),
        customer_tone=raw.get("customer_tone"),
        agent_tone=raw.get("agent_tone"),
    )
    given = raw.get("grades")
    if not isinstance(given, dict):
        v.ok = False
        v.flags.append("grades missing")
        return v
    for kpi in k.kpis:
        g = given.get(f"kpi_{kpi.number}")
        level = g.get("level") if isinstance(g, dict) else None
        if level not in (*kpi.levels, "N/A"):
            v.ok = False
            v.flags.append(f"kpi_{kpi.number}: missing or invalid level {level!r}")
            continue
        v.grades[kpi.number] = level
        if level == "N/A" and not kpi.na_allowed:
            v.flags.append(f"kpi_{kpi.number}: N/A not allowed")
        if "evidence" in g and not str(g["evidence"] or "").strip():
            v.flags.append(f"kpi_{kpi.number}: no evidence")
    if str(raw.get("instruction_attempt") or "").strip():
        v.flags.append("Instruction attempt")
    if raw.get("critical_fails"):
        v.flags.append("Critical fail")
    if v.ok and v.do_not_score == "none":
        v.points = score(k, v.grades, v.special_cases)
    return v
