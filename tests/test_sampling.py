import pandas as pd
import pytest

from src.sampling import (
    _compute_quota,
    filter_eligible_calls,
    population_summary,
    preview_agent_coverage,
    sample_calls_per_agent,
)


def _calls(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _call(agent: str, event: str = "CALL_COMPLETED", total_time: int = 60) -> dict:
    return {"Agent": agent, "Event": event, "Total Time": total_time}


# ---------------------------------------------------------------------------
# filter_eligible_calls
# ---------------------------------------------------------------------------

def test_filter_keeps_only_completed_calls_above_min_duration():
    df = _calls(
        [
            _call("A", event="CALL_COMPLETED", total_time=30),
            _call("A", event="MISSED", total_time=60),
            _call("A", event="CALL_COMPLETED", total_time=10),
        ]
    )
    eligible = filter_eligible_calls(df, min_duration_sec=20)
    assert len(eligible) == 1
    assert eligible.iloc[0]["Total Time"] == 30


def test_filter_boundary_duration_is_inclusive():
    df = _calls([_call("A", total_time=20)])
    eligible = filter_eligible_calls(df, min_duration_sec=20)
    assert len(eligible) == 1


def test_filter_resets_index():
    df = _calls([_call("A"), _call("B", event="MISSED"), _call("C")])
    eligible = filter_eligible_calls(df, min_duration_sec=20)
    assert list(eligible.index) == list(range(len(eligible)))


# ---------------------------------------------------------------------------
# population_summary
# ---------------------------------------------------------------------------

def test_population_summary_counts_and_event_breakdown():
    df = _calls(
        [
            _call("A", total_time=60),
            _call("A", total_time=60),
            _call("B", event="MISSED", total_time=60),
        ]
    )
    summary = population_summary(df, min_duration_sec=20)
    assert summary["total_records"] == 3
    assert summary["eligible_records"] == 2
    assert summary["excluded_records"] == 1
    assert summary["event_counts"] == {"CALL_COMPLETED": 2, "MISSED": 1}
    assert summary["unique_agents_eligible"] == 1
    assert summary["calls_per_agent_max"] == 2


def test_population_summary_handles_empty_eligible_set():
    df = _calls([_call("A", event="MISSED")])
    summary = population_summary(df, min_duration_sec=20)
    assert summary["eligible_records"] == 0
    assert summary["unique_agents_eligible"] == 0
    assert summary["calls_per_agent_min"] == 0
    assert summary["calls_per_agent_mean"] == 0.0
    assert summary["top_agents"] == []


# ---------------------------------------------------------------------------
# _compute_quota
# ---------------------------------------------------------------------------

def test_compute_quota_proportional_allocation_sums_to_target():
    agent_counts = pd.Series({"A": 80, "B": 20})
    quota = _compute_quota(agent_counts, target_total=10)
    assert quota.sum() == 10
    assert quota["A"] > quota["B"]


def test_compute_quota_never_exceeds_agent_capacity():
    agent_counts = pd.Series({"A": 2, "B": 100})
    quota = _compute_quota(agent_counts, target_total=50)
    assert quota["A"] <= 2
    assert (quota <= agent_counts).all()


def test_compute_quota_zero_target_gives_everyone_zero():
    agent_counts = pd.Series({"A": 10, "B": 10})
    quota = _compute_quota(agent_counts, target_total=0)
    assert (quota == 0).all()


def test_compute_quota_empty_agents_returns_empty():
    agent_counts = pd.Series(dtype=int)
    quota = _compute_quota(agent_counts, target_total=10)
    assert quota.empty


def test_compute_quota_min_per_agent_guarantees_small_agents_when_budget_allows():
    agent_counts = pd.Series({"A": 1, "B": 1, "C": 100})
    quota = _compute_quota(agent_counts, target_total=10, min_per_agent=1)
    assert quota["A"] >= 1
    assert quota["B"] >= 1
    assert quota.sum() == 10


def test_compute_quota_min_per_agent_prioritizes_smaller_agents_when_budget_is_short():
    # 3 agents each wanting >=1, but target_total=2 can't cover all three.
    agent_counts = pd.Series({"A": 1, "B": 5, "C": 10})
    quota = _compute_quota(agent_counts, target_total=2, min_per_agent=1)
    assert quota.sum() == 2
    assert quota["A"] == 1  # smallest agent prioritized first
    assert quota["C"] == 0  # largest agent gets covered last and misses out


# ---------------------------------------------------------------------------
# preview_agent_coverage
# ---------------------------------------------------------------------------

def test_preview_agent_coverage_reports_excluded_agents_when_target_too_small():
    df = _calls([_call("A")] * 50 + [_call("B")] * 2)
    coverage = preview_agent_coverage(df, target_total=5)
    assert coverage["agents_total"] == 2
    assert coverage["agents_excluded"] >= 0
    assert coverage["actual_total"] <= 5


def test_preview_agent_coverage_empty_df():
    coverage = preview_agent_coverage(pd.DataFrame(columns=["Agent"]), target_total=10)
    assert coverage == {"agents_total": 0, "agents_covered": 0, "agents_excluded": 0, "actual_total": 0}


def test_preview_agent_coverage_min_per_agent_covers_everyone_when_feasible():
    df = _calls([_call("A")] * 5 + [_call("B")] * 5 + [_call("C")] * 5)
    coverage = preview_agent_coverage(df, target_total=9, min_per_agent=1)
    assert coverage["agents_excluded"] == 0
    assert coverage["agents_covered"] == 3


# ---------------------------------------------------------------------------
# sample_calls_per_agent
# ---------------------------------------------------------------------------

def test_sample_respects_target_total():
    df = _calls([_call("A")] * 50 + [_call("B")] * 50)
    sampled = sample_calls_per_agent(df, target_total=20, random_seed=42)
    assert len(sampled) == 20


def test_sample_never_exceeds_available_rows():
    df = _calls([_call("A")] * 3)
    sampled = sample_calls_per_agent(df, target_total=100, random_seed=1)
    assert len(sampled) == 3


def test_sample_is_reproducible_with_the_same_seed():
    df = _calls([_call(f"A{i % 5}") for i in range(50)])
    first = sample_calls_per_agent(df, target_total=10, random_seed=7)
    second = sample_calls_per_agent(df, target_total=10, random_seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_sample_differs_with_a_different_seed():
    df = _calls([_call(f"A{i % 5}") for i in range(50)])
    first = sample_calls_per_agent(df, target_total=10, random_seed=1)
    second = sample_calls_per_agent(df, target_total=10, random_seed=2)
    assert not first.equals(second)


def test_sample_empty_dataframe_returns_empty():
    df = pd.DataFrame(columns=["Agent", "Event", "Total Time"])
    sampled = sample_calls_per_agent(df, target_total=10)
    assert sampled.empty


def test_sample_min_per_agent_guarantees_representation():
    df = _calls([_call("A")] * 1 + [_call("B")] * 1 + [_call("C")] * 50)
    sampled = sample_calls_per_agent(df, target_total=5, random_seed=3, min_per_agent=1)
    assert "A" in sampled["Agent"].values
    assert "B" in sampled["Agent"].values
    assert len(sampled) == 5
