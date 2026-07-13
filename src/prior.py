"""Bayesian prior on team strengths derived from FIFA rankings.

Why this exists
---------------
A maximum-likelihood fit on the (small) historical World Cup corpus
treats teams with no data as league-average. Cape Verde, Curaçao, and
Uzbekistan are all in that bucket — and a model that thinks they are
average will systematically over-rate them, because the real prior on
their strength is "below average" (FIFA ranks them 40+).

This module turns a FIFA ranking into a per-team log-space prior on
attack and defense. The prior is blended with the MLE in `run.py`
weighted by how much data we have on each team.

Mapping
-------
FIFA ranking points are roughly comparable to Elo. We map them to an
implied goals-per-match, then convert to log-space alpha/beta relative
to the league mean.

    implied_goals = clip(0.6, 2.4, 1.0 + (points - 1500) / 600)
    alpha_prior  = log(implied_goals / league_mean)

For defense the same mapping is used in the opposite direction (more
points -> lower xGA -> negative beta), so a top team gets negative beta
(concedes less than average).

The output is `attack_prior[tid]` and `defense_prior[tid]` in the
same log-space units as `model.attack[tid]`.
"""
from __future__ import annotations

import math
from typing import Iterable

# These constants are tunable. The 1500 anchor matches an Elo scale;
# 600 controls the steepness (a 600-point gap doubles the implied
# goals). 1.0 anchors the mid-table.
ELO_ANCHOR = 1500.0
ELO_SCALE = 600.0
MIN_GOALS = 0.6
MAX_GOALS = 2.4
LEAGUE_MEAN_GOALS = 1.3


def points_to_implied_goals(points: float) -> float:
    return max(MIN_GOALS, min(MAX_GOALS, 1.0 + (points - ELO_ANCHOR) / ELO_SCALE))


def build_priors(
    rankings: Iterable[dict],
    league_mean: float = LEAGUE_MEAN_GOALS,
) -> tuple[dict[int, float], dict[int, float]]:
    """Return (attack_prior, defense_prior) keyed by team_id.

    `rankings` is the list of {team_id, rank, points, ...} records from
    the bundled FIFA ranking JSON.
    """
    attack_prior: dict[int, float] = {}
    defense_prior: dict[int, float] = {}
    for r in rankings:
        tid = r.get("team_id")
        pts = r.get("points")
        if tid is None or pts is None:
            continue
        implied = points_to_implied_goals(float(pts))
        # log-space relative to the league mean. Centers the prior so
        # an average team gets a zero offset, matching the MLE's
        # sum-to-zero convention (after re-centering).
        attack_prior[tid] = math.log(implied / league_mean)
        # Defensive prior: a stronger team concedes less, so beta is
        # negative. The mapping is symmetric in magnitude.
        defense_prior[tid] = -attack_prior[tid]
    return attack_prior, defense_prior


def data_confidence(
    appearances: int,
    high_threshold: int = 8,
    low_threshold: int = 2,
) -> str:
    """Bucket a team's data coverage into high / medium / low.

    `appearances` is the count of historical World Cup matches the team
    appears in. The buckets control how much the prior vs the MLE
    dominates the blended estimate.
    """
    if appearances >= high_threshold:
        return "high"
    if appearances >= low_threshold:
        return "medium"
    return "low"


def count_appearances(matches: Iterable[dict], team_ids: Iterable[int]) -> dict[int, int]:
    """Count how many historical matches each team appears in."""
    counts: dict[int, int] = {tid: 0 for tid in team_ids}
    for m in matches:
        for k in ("home_team_id", "away_team_id"):
            tid = m.get(k)
            if tid in counts:
                counts[tid] += 1
    return counts


def blend_with_prior(
    mle_attack: dict[int, float],
    mle_defense: dict[int, float],
    prior_attack: dict[int, float],
    prior_defense: dict[int, float],
    appearances: dict[int, int],
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Bayesian blend of MLE and prior.

    For each team, the blended estimate is a precision-weighted
    average of the two signals. We use `appearances + 1` as a soft
    count of "data points" for the MLE, and a constant prior weight
    `PRIOR_WEIGHT = 3` (tunable) for the prior. The blend is:

        w_mle   = appearances / (appearances + PRIOR_WEIGHT)
        w_prior = PRIOR_WEIGHT / (appearances + PRIOR_WEIGHT)

    With 0 appearances, the prior fully dominates (w_prior = 1.0).
    With 9+ appearances, the MLE dominates (>0.75 weight).

    Returns:
        (blended_attack, blended_defense, weights_used) where
        `weights_used[tid] = w_mle` (the MLE's weight, in [0, 1]).
    """
    PRIOR_WEIGHT = 3.0
    out_a: dict[int, float] = {}
    out_d: dict[int, float] = {}
    out_w: dict[int, float] = {}
    for tid in set(mle_attack) | set(prior_attack):
        n = max(0, appearances.get(tid, 0))
        w_mle = n / (n + PRIOR_WEIGHT)
        w_prior = 1.0 - w_mle
        a_mle = mle_attack.get(tid, 0.0)
        a_prior = prior_attack.get(tid, 0.0)
        d_mle = mle_defense.get(tid, 0.0)
        d_prior = prior_defense.get(tid, 0.0)
        out_a[tid] = w_mle * a_mle + w_prior * a_prior
        out_d[tid] = w_mle * d_mle + w_prior * d_prior
        out_w[tid] = w_mle
    return out_a, out_d, out_w
