"""Knockout-bracket Monte Carlo simulator.

Reads the current state of the 2026 World Cup (group stage complete,
Round of 32 underway as of July 2, 2026) and simulates the rest of the
tournament N times.

Approach
--------
The 2026 knockout structure is:

    Round of 32  ->  8 winners
    Round of 16  ->  4 winners
    Quarter-final -> 2 winners
    Semi-final   -> 1 winner (per side, 2 total)
    Final        -> 1 champion

We treat any matches that exist in the input as either "completed"
(pinned) or "scheduled" (the live bracket order). Pending future
rounds are *generated* dynamically: R32 match #1 vs #2 -> R16 slot
#1, etc. (Standard bracket ordering: match i in round r feeds slot
floor(i/2) in round r+1.)

For each simulation:
  1. For each round, compute the list of (home, away) team IDs.
     - For round 0 (R32): pull from the input matches list.
       Completed matches pin their winner; scheduled matches are
       sampled from the model.
     - For round r > 0: pair off winners from round r-1 in order
       (slot 0 vs slot 1, slot 2 vs slot 3, ...).
  2. Sample the winner of each match in the round.
  3. Carry the winners forward.
  4. Record the final-round winner as the champion.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .model import PoissonGoalModel


ROUND_ORDER = [
    "Round of 32",
    "Round of 16",
    "Quarter-final",
    "Semi-final",
    "Final",
]


@dataclass
class Match:
    id: int
    round_name: str
    round_number: int
    home_team_id: int
    away_team_id: int
    home_score: int | None
    away_score: int | None
    status: str
    home_score_penalties: int | None = None
    away_score_penalties: int | None = None


def _round_sort_key(round_name: str) -> int:
    try:
        return ROUND_ORDER.index(round_name)
    except ValueError:
        return 99


def parse_matches(raw_matches: list[dict]) -> list[Match]:
    out = []
    for m in raw_matches:
        if m.get("stage") != "knockout":
            continue
        out.append(
            Match(
                id=int(m["id"]),
                round_name=m.get("round_name", ""),
                round_number=int(m.get("round_number", 1)),
                home_team_id=int(m["home_team_id"]),
                away_team_id=int(m["away_team_id"]),
                home_score=m.get("home_score"),
                away_score=m.get("away_score"),
                status=m.get("status", "scheduled"),
                home_score_penalties=m.get("home_score_penalties"),
                away_score_penalties=m.get("away_score_penalties"),
            )
        )
    return out


def _round_initial_pairings(
    parsed: list[Match],
) -> list[list[tuple[int, int]]]:
    """Return a list of rounds, each a list of (home, away) team IDs.

    Only the first round (the lowest-round match present in the input)
    is sourced from the input. Subsequent rounds are placeholders and
    are filled in dynamically by pairing winners.
    """
    by_round: dict[str, list[Match]] = defaultdict(list)
    for m in parsed:
        by_round[m.round_name].append(m)

    rounds_present = sorted(by_round.keys(), key=_round_sort_key)
    if not rounds_present:
        return []

    initial_round = rounds_present[0]
    pairings: list[list[tuple[int, int]]] = []
    initial = sorted(by_round[initial_round], key=lambda m: m.id)
    pairings.append([(m.home_team_id, m.away_team_id) for m in initial])

    # Add empty pairings for every subsequent round that exists, up to Final.
    last_idx = _round_sort_key(initial_round)
    for r in ROUND_ORDER[last_idx + 1:]:
        pairings.append([])
    return pairings


def simulate_tournament(
    parsed_matches: list[Match],
    model: PoissonGoalModel,
    n_sims: int = 20_000,
    seed: int | None = 42,
) -> dict:
    """Run N Monte Carlo simulations of the knockout bracket.

    Returns:
        {
          "win_counts": {team_id: int},
          "round_counts": {round_name: {team_id: int}},
          "n_sims": int,
        }
    """
    rng = np.random.default_rng(seed)

    pairings = _round_initial_pairings(parsed_matches)
    if not pairings:
        return {"win_counts": {}, "round_counts": {}, "n_sims": n_sims}

    # The first round is the only one sourced from the input. The
    # pinned-vs-pending determination is per-match in that round.
    initial_round_name = ROUND_ORDER[_round_sort_key(
        # find the lowest round_name in pairings
        next(r for r in ROUND_ORDER if any(p == r for p in [
            "Round of 32", "Round of 16", "Quarter-final", "Semi-final", "Final"
        ]))
    )] if False else None  # placeholder; we'll use a different approach

    # We need to know which round name corresponds to pairings[0].
    # Find it from the parsed matches directly.
    first_round_name = None
    for m in parsed_matches:
        if first_round_name is None or _round_sort_key(m.round_name) < _round_sort_key(first_round_name):
            first_round_name = m.round_name
    if first_round_name is None:
        return {"win_counts": {}, "round_counts": {}, "n_sims": n_sims}

    # Build lookup: (home, away) -> Match for the initial round (used
    # to check completed status and pull scores/penalties).
    initial_round_matches: dict[tuple[int, int], Match] = {}
    for m in parsed_matches:
        if m.round_name == first_round_name:
            initial_round_matches[(m.home_team_id, m.away_team_id)] = m

    # Round names corresponding to pairings (i.e. the input's first
    # round plus the static ROUND_ORDER remainder).
    all_round_names = [first_round_name] + [
        r for r in ROUND_ORDER if _round_sort_key(r) > _round_sort_key(first_round_name)
    ]

    win_counts: dict[int, int] = defaultdict(int)
    round_counts: dict[str, dict[int, int]] = {r: defaultdict(int) for r in all_round_names}

    for _ in range(n_sims):
        # `current_winners[round_idx] = [team_id, ...]`
        current_winners: list[list[int]] = [[] for _ in pairings]

        for r_idx, round_pairings in enumerate(pairings):
            round_name = all_round_names[r_idx]
            if r_idx == 0:
                # Use the input matches for this round.
                for home, away in round_pairings:
                    m = initial_round_matches.get((home, away))
                    if m is None:
                        # Should not happen — input match missing.
                        winner = home if rng.random() < 0.5 else away
                    elif m.status == "completed":
                        if m.home_score is None or m.away_score is None:
                            winner = home if rng.random() < 0.5 else away
                        elif m.home_score > m.away_score:
                            winner = home
                        elif m.away_score > m.home_score:
                            winner = away
                        else:
                            # Draw -> use penalties if present, else 50/50.
                            hp, ap = m.home_score_penalties, m.away_score_penalties
                            if hp is not None and ap is not None:
                                winner = home if hp > ap else away
                            else:
                                winner = home if rng.random() < 0.5 else away
                    else:
                        winner = model.sample_winner(home, away, neutral=True, rng=rng)
                    current_winners[r_idx].append(winner)
                    round_counts[round_name][winner] += 1
            else:
                # Pair off winners from the prior round.
                prev = current_winners[r_idx - 1]
                for i in range(0, len(prev) - 1, 2):
                    home, away = prev[i], prev[i + 1]
                    winner = model.sample_winner(home, away, neutral=True, rng=rng)
                    current_winners[r_idx].append(winner)
                    round_counts[round_name][winner] += 1

        # The last round's single winner is the champion.
        last = current_winners[-1]
        if last:
            champion = last[0]
            win_counts[champion] += 1

    return {
        "win_counts": dict(win_counts),
        "round_counts": {r: dict(c) for r, c in round_counts.items()},
        "n_sims": n_sims,
    }


def format_predictions(
    result: dict,
    team_lookup: dict[int, dict],
    confidence_lookup: dict[int, str] | None = None,
) -> list[dict]:
    """Return a sorted list of {team, win_prob, ...} dicts for reporting."""
    n_sims = result["n_sims"]
    confidence_lookup = confidence_lookup or {}
    rows = []
    for tid, wins in result["win_counts"].items():
        team = team_lookup.get(tid, {"name": f"Team {tid}"})
        row = {
            "team_id": tid,
            "team": team.get("name", f"Team {tid}"),
            "abbr": team.get("abbreviation", ""),
            "win_prob": wins / n_sims,
            "confidence": confidence_lookup.get(tid, "low"),
        }
        for r, counts in result["round_counts"].items():
            row[f"reach_{r}"] = counts.get(tid, 0) / n_sims
        rows.append(row)
    rows.sort(key=lambda r: r["win_prob"], reverse=True)
    return rows
