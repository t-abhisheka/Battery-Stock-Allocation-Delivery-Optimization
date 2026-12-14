"""Points are computed here, never by the model."""
from src.scoring.knowledge import Knowledge


def score(k: Knowledge, grades: dict[int, str], specials: list[str]) -> dict:
    na_fails = {n for s in k.specials if s.flag in specials for n in s.na_fails}
    failed = {category: 0 for category in sorted({kpi.category for kpi in k.kpis})}
    needs_review = []
    for kpi in k.kpis:
        grade = grades[kpi.number]
        if grade == "N/A" and not kpi.na_allowed:
            needs_review.append(kpi.number)
        if grade == kpi.levels[0] or (grade == "N/A" and kpi.number in na_fails):
            failed[kpi.category] += 1
    categories = {c: k.points[c][min(n, len(k.points[c]) - 1)] for c, n in failed.items()}
    return {
        "categories": categories,
        "total": sum(categories.values()),
        "max_total": sum(max(k.points[c]) for c in categories),
        "needs_review": needs_review,
    }
