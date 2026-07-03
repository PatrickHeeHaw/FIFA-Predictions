"""Team-strength feature engineering.

For each team we compute:
  - attack:  expected goals scored per match (xG per match)
  - defense: expected goals conceded per match (xGA per match)
  - squad_value: sum of player rating (proxy for squad quality)
  - form: exponential moving average of recent team-match rating

These flow into the Poisson goal model in `model.py`.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def _avg(values: Iterable[float], default: float) -> float:
    values = list(values)
    return float(np.mean(values)) if values else default


def compute_team_strengths(
    teams: list[dict],
    matches: list[dict],
    team_match_stats: list[dict] | None = None,
    players: list[dict] | None = None,
) -> dict[int, dict]:
    """Return {team_id: {"attack": float, "defense": float, "squad_value": float, "form": float}}.

    Falls back gracefully if optional inputs (team_match_stats, players) are
    missing — using only completed matches for the xG estimate.
    """
    players = players or []
    team_match_stats = team_match_stats or []

    # xG/xGA per team from team_match_stats, if present.
    xg_for: dict[int, list[float]] = defaultdict(list)
    xg_against: dict[int, list[float]] = defaultdict(list)
    for s in team_match_stats:
        tid = s.get("team_id")
        if tid is None:
            continue
        if "xg" in s:
            xg_for[tid].append(float(s["xg"]))
        if "xga" in s:
            xg_against[tid].append(float(s["xga"]))

    # Form: average of recent team-match rating (last 3 matches).
    team_recent_ratings: dict[int, list[float]] = defaultdict(list)
    for s in sorted(team_match_stats, key=lambda r: r.get("match_id", 0)):
        tid = s.get("team_id")
        rating = s.get("rating") or s.get("avg_rating")
        if tid is not None and rating is not None:
            team_recent_ratings[tid].append(float(rating))

    # Squad value: sum of player ratings.
    squad_value: dict[int, float] = defaultdict(float)
    # Position-specific sums for attack vs defense proxy.
    attack_rating: dict[int, float] = defaultdict(float)
    defense_rating: dict[int, float] = defaultdict(float)
    for p in players:
        tid = p.get("team_id")
        if tid is None:
            continue
        r = float(p.get("rating", 0.0))
        squad_value[tid] += r
        pos = p.get("position", "MID")
        if pos in ("FWD", "MID"):
            attack_rating[tid] += r
        if pos in ("DEF", "GK"):
            defense_rating[tid] += r

    # Build the result. Use sensible defaults where data is missing.
    out: dict[int, dict] = {}
    for t in teams:
        tid = t["id"]
        # Defensive priors: roughly 1.3 goals/match scored, 1.3 conceded
        # for an average team. The Poisson model re-anchors via MLE on
        # historical data anyway.
        attack = _avg(xg_for.get(tid, []), 1.3)
        defense = _avg(xg_against.get(tid, []), 1.3)

        squad_v = squad_value.get(tid, 0.0)
        # If we have no xG data for this team, fall back to a
        # squad-rating-based proxy split by position. Player ratings are
        # 0-10; we map them to xG/xGA per match around the 1.3 mean.
        if not xg_for.get(tid) and squad_v > 0:
            # Empirical mapping: an "average" forward group (~30 rating
            # points) gets 1.3 xG/match; +10 points -> +0.3.
            attack = max(0.6, min(2.2, 0.7 + attack_rating.get(tid, 0.0) / 30.0))
            # For defense, lower is better (fewer xGA). Same scale.
            defense = max(0.6, min(2.2, 0.7 + defense_rating.get(tid, 0.0) / 30.0))
        # Recent form (EMA of last 3). Default to 0 (neutral).
        recent = team_recent_ratings.get(tid, [])
        if recent:
            weights = np.array([0.5, 0.3, 0.2])[: len(recent)][::-1]
            weights = weights / weights.sum()
            form = float(np.dot(np.array(recent[-3:][::-1]), weights))
        else:
            form = 0.0
        out[tid] = {
            "attack": attack,
            "defense": defense,
            "squad_value": float(squad_value.get(tid, 0.0)),
            "form": form,
        }
    return out
