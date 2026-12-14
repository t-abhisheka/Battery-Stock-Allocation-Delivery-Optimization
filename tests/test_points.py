from src import config
from src.scoring.knowledge import load_knowledge
from src.scoring.points import score


def test_points_all_pass_and_failures():
    k = load_knowledge(config.SAMPLE_KB_DIR)
    best = {p.number: p.levels[-1] for p in k.kpis}
    assert score(k, best, [])["total"] == 7 and score(k, best, [])["max_total"] == 7
    two_fails = {**best, 1: "Poor", 2: "Poor"}
    assert score(k, two_fails, [])["categories"][1] == 1


def test_na_not_allowed_needs_review():
    k = load_knowledge(config.SAMPLE_KB_DIR)
    grades = {p.number: p.levels[-1] for p in k.kpis} | {1: "N/A"}
    assert score(k, grades, [])["needs_review"] == [1]
