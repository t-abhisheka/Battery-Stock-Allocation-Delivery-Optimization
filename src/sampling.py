"""Stage 3: eligibility filtering and per-agent random sampling.

Eligibility (per the spec): exclude missed/abandoned calls and calls under
the configured minimum duration. Only CALL_COMPLETED events are considered
"completed" calls; this whitelist also covers any other non-completed
event label (e.g. MISSED) without needing to enumerate every exclusion.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("callgrade")

VALID_EVENTS = ("CALL_COMPLETED",)


def filter_eligible_calls(df: pd.DataFrame, min_duration_sec: int = 20) -> pd.DataFrame:
    eligible = df[df["Event"].isin(VALID_EVENTS)].copy()
    eligible = eligible[eligible["Total Time"] >= min_duration_sec]
    return eligible.reset_index(drop=True)


def population_summary(df: pd.DataFrame, min_duration_sec: int = 20) -> dict:
    """Describes the pool a sample would be drawn from: how many records
    exist in total, how many are eligible, and the per-agent spread —
    so a sample-size decision can be made with the actual numbers in front
    of you instead of guessing."""
    eligible = filter_eligible_calls(df, min_duration_sec=min_duration_sec)
    agent_counts = eligible.groupby("Agent").size().sort_values(ascending=False) if not eligible.empty else pd.Series(dtype=int)

    return {
        "total_records": len(df),
        "eligible_records": len(eligible),
        "excluded_records": len(df) - len(eligible),
        "event_counts": df["Event"].value_counts().to_dict() if "Event" in df.columns else {},
        "unique_agents_total": int(df["Agent"].nunique()) if "Agent" in df.columns else 0,
        "unique_agents_eligible": int(agent_counts.size),
        "calls_per_agent_min": int(agent_counts.min()) if not agent_counts.empty else 0,
        "calls_per_agent_max": int(agent_counts.max()) if not agent_counts.empty else 0,
        "calls_per_agent_mean": float(agent_counts.mean()) if not agent_counts.empty else 0.0,
        "calls_per_agent_median": float(agent_counts.median()) if not agent_counts.empty else 0.0,
        "top_agents": list(agent_counts.head(10).items()),
    }


# ---------------------------------------------------------------------------
# PLACEHOLDER: per-agent random sampling rule.
#
# This is intentionally isolated so the exact business rule (e.g. a fixed
# quota per agent, stratification by time-of-day/queue, minimum-per-agent
# guarantees, etc.) can be swapped in later without touching the rest of
# the pipeline. The current default is a reasonable baseline: allocate the
# target total proportionally to each agent's share of eligible calls,
# then sample within each agent group without replacement. A small
# target_total relative to the number of agents can proportionally round
# some agents down to zero — min_per_agent (see below) exists for that.
# ---------------------------------------------------------------------------
def _compute_quota(agent_counts: pd.Series, target_total: int, min_per_agent: int = 0) -> pd.Series:
    """How many calls each agent gets, without drawing the actual sample.
    Shared by sample_calls_per_agent (to draw rows) and
    preview_agent_coverage (to report coverage before committing)."""
    num_agents = len(agent_counts)
    if num_agents == 0 or target_total <= 0:
        return pd.Series(0, index=agent_counts.index, dtype=int)

    if min_per_agent > 0:
        desired_guarantee = agent_counts.clip(upper=min_per_agent)
        if int(desired_guarantee.sum()) <= target_total:
            guaranteed = desired_guarantee
        else:
            # The budget can't cover every agent's minimum (e.g. more
            # agents than target_total). Prioritize agents with fewer
            # eligible calls first — those are exactly the ones plain
            # proportional allocation would otherwise round down to zero —
            # so coverage is maximized instead of spreading the shortfall
            # evenly and covering no one fully.
            guaranteed = pd.Series(0, index=agent_counts.index, dtype=int)
            remaining_budget = target_total
            for agent, want in desired_guarantee.sort_values().items():
                if remaining_budget <= 0:
                    break
                give = min(int(want), remaining_budget)
                guaranteed.loc[agent] = give
                remaining_budget -= give
    else:
        guaranteed = pd.Series(0, index=agent_counts.index, dtype=int)

    remaining_total = target_total - int(guaranteed.sum())
    remaining_capacity = agent_counts - guaranteed

    if remaining_total > 0 and remaining_capacity.sum() > 0:
        raw_quota = (remaining_capacity / remaining_capacity.sum()) * remaining_total
        extra = np.floor(raw_quota).astype(int)
        shortfall = remaining_total - int(extra.sum())
        if shortfall > 0:
            fractional = (raw_quota - extra).sort_values(ascending=False)
            top_up_agents = fractional.index[:shortfall]
            extra.loc[top_up_agents] += 1
        extra = extra.clip(upper=remaining_capacity)
    else:
        extra = pd.Series(0, index=agent_counts.index, dtype=int)

    return guaranteed + extra


def preview_agent_coverage(df: pd.DataFrame, target_total: int, min_per_agent: int = 0) -> dict:
    """Reports how many agents a given target_total (and optional
    per-agent minimum) would actually cover, without drawing a sample —
    so a sample-size decision can be checked before committing to it.
    `df` should already be filtered to eligible calls."""
    if df.empty:
        return {"agents_total": 0, "agents_covered": 0, "agents_excluded": 0, "actual_total": 0}

    agent_counts = df.groupby("Agent").size()
    target_total = min(target_total, len(df))
    quota = _compute_quota(agent_counts, target_total, min_per_agent=min_per_agent)
    covered = int((quota > 0).sum())
    return {
        "agents_total": int(len(agent_counts)),
        "agents_covered": covered,
        "agents_excluded": int(len(agent_counts)) - covered,
        "actual_total": int(quota.sum()),
    }


def sample_calls_per_agent(
    df: pd.DataFrame,
    target_total: int = 1000,
    random_seed: int | None = None,
    min_per_agent: int = 0,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    rng = np.random.default_rng(random_seed)
    agent_counts = df.groupby("Agent").size()
    total_eligible = len(df)

    target_total = min(target_total, total_eligible)
    quota = _compute_quota(agent_counts, target_total, min_per_agent=min_per_agent)

    sampled_frames = []
    for agent, n in quota.items():
        if n <= 0:
            continue
        agent_rows = df[df["Agent"] == agent]
        n = min(n, len(agent_rows))
        idx = rng.choice(agent_rows.index, size=n, replace=False)
        sampled_frames.append(agent_rows.loc[idx])

    sampled = pd.concat(sampled_frames) if sampled_frames else df.iloc[0:0]
    return sampled.sample(frac=1, random_state=random_seed).reset_index(drop=True)
