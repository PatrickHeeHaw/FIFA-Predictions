"""Injury list -> per-team fitness multiplier.

The injury API returns records of the form
    {player_id, team_id, position, status, injury_type, updated_at, ...}

Status is one of "OUT", "GTD", "DAY_TO_DAY", "PROBABLE" (and similar). We
collapse the priority to a weight in [0, 1].

Approach: each injured player contributes a fraction of the team's
*available squad value* proportional to their rating. A team whose
best striker is OUT takes a much bigger hit than a team missing a
backup fullback.

Output: a per-team multiplier in [0, 1] used to dampen attack and
defense strengths.
"""
from __future__ import annotations

from typing import Iterable

POSITION_WEIGHT = {
    "GK": 1.3,    # hardest to replace
    "DEF": 1.1,
    "MID": 1.0,
    "FWD": 1.1,
}

STATUS_WEIGHT = {
    "OUT": 1.0,
    "DAY_TO_DAY": 0.7,
    "GTD": 0.5,           # game-time decision
    "GAME_TIME_DECISION": 0.5,
    "PROBABLE": 0.2,
    "QUESTIONABLE": 0.5,
    "DOUBTFUL": 0.7,
}

UNKNOWN_STATUS_WEIGHT = 0.3


def _status_weight(status: str | None) -> float:
    if not status:
        return UNKNOWN_STATUS_WEIGHT
    return STATUS_WEIGHT.get(status.upper().replace("-", "_"), UNKNOWN_STATUS_WEIGHT)


def compute_injury_penalty(
    injuries: Iterable[dict],
    players_by_id: dict[int, dict],
) -> dict[int, float]:
    """Return {team_id: penalty in [0, 1]} per team.

    `players_by_id` maps player_id -> player dict. The dict must have
    `rating` and `team_id`. If a player is missing we skip them.
    """
    # First pass: sum total squad rating per team.
    squad_rating_total: dict[int, float] = {}
    for p in players_by_id.values():
        squad_rating_total[p["team_id"]] = squad_rating_total.get(p["team_id"], 0.0) + float(p.get("rating", 0.0))

    # Second pass: accumulate weighted injury contribution per team.
    per_team: dict[int, float] = {}
    for inj in injuries:
        pid = inj.get("player_id")
        player = players_by_id.get(pid)
        if player is None:
            continue  # player not in our roster snapshot
        team_id = player["team_id"]
        denom = squad_rating_total.get(team_id, 1.0)
        if denom <= 0:
            continue
        sw = _status_weight(inj.get("status"))
        if sw == 0:
            continue
        pw = POSITION_WEIGHT.get(player.get("position", "MID"), 1.0)
        contrib = (float(player.get("rating", 0.0)) / denom) * sw * pw
        per_team[team_id] = per_team.get(team_id, 0.0) + contrib

    # Clamp to [0, 1]. In practice this should be small (<0.4 even for a
    # team with three starters out).
    return {tid: min(1.0, max(0.0, v)) for tid, v in per_team.items()}


def apply_injury_to_strengths(
    attack: dict[int, float],
    defense: dict[int, float],
    penalty: dict[int, float],
) -> tuple[dict[int, float], dict[int, float]]:
    """Dampen attack fully and defense partially (system cushions)."""
    a = dict(attack)
    d = dict(defense)
    for tid, p in penalty.items():
        a[tid] = a.get(tid, 1.0) * (1.0 - p)
        d[tid] = d.get(tid, 1.0) * (1.0 - 0.7 * p)
    return a, d
