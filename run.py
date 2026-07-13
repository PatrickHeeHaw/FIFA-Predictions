"""Entry point. Pulls data, fits the model, simulates the bracket, writes output.

Run with:
    python run.py [--sims 20000] [--seed 42] [--report output/report.md]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Make `src` importable when running as `python run.py`.
sys.path.insert(0, str(Path(__file__).parent))

from src.api import APIClient  # noqa: E402
from src.features import compute_team_strengths  # noqa: E402
from src.injuries import apply_injury_to_strengths, compute_injury_penalty  # noqa: E402
from src.model import PoissonGoalModel  # noqa: E402
from src.simulate import format_predictions, parse_matches, simulate_tournament  # noqa: E402


SEASON = 2026


def _load(client: APIClient) -> dict:
    """Pull everything we need (live or fallback)."""
    teams = client.fetch("teams", {"seasons[]": SEASON})
    players = client.fetch("players", {"seasons[]": SEASON, "per_page": 100})
    injuries = client.fetch("player_injuries", {"seasons[]": SEASON, "per_page": 100})
    matches = client.fetch("matches", {"seasons[]": SEASON, "per_page": 100})
    team_match_stats = client.fetch("team_match_stats", {"per_page": 100})
    return {
        "teams": teams,
        "players": players,
        "injuries": injuries,
        "matches": matches,
        "team_match_stats": team_match_stats,
    }


def _print_table(rows: list[dict]) -> None:
    cols = [
        ("team", 24),
        ("win_prob", 9),
        ("reach_Round of 16", 14),
        ("reach_Quarter-final", 18),
        ("reach_Semi-final", 16),
        ("reach_Final", 12),
    ]
    header = "  ".join(f"{name:>{w}}" if name.startswith("win") or name.startswith("reach") else f"{name:<{w}}" for name, w in cols)
    print(header)
    print("-" * len(header))
    for r in rows[:10]:
        cells = []
        for name, w in cols:
            val = r.get(name, 0)
            if isinstance(val, float):
                s = f"{val*100:5.1f}%"
            else:
                s = str(val)
            cells.append(f"{s:>{w}}" if name.startswith("win") or name.startswith("reach") else f"{s:<{w}}")
        print("  ".join(cells))


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = ["team", "abbr", "win_prob"]
    # Add reach_* keys
    for r in rows:
        for k in r:
            if k.startswith("reach_") and k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k, 0) for k in keys}
            w.writerow(out)


def _write_report(rows: list[dict], path: Path, n_sims: int, used_fallback: bool) -> None:
    lines = [
        "# FIFA World Cup 2026 — Winner Prediction",
        "",
        f"Generated with `{n_sims:,}` Monte Carlo simulations.",
        f"Data source: {'bundled fallback (set BALLDONTLIE_API_KEY for live data)' if used_fallback else 'live BallDontLie FIFA API'}.",
        "",
        "## Top 10",
        "",
        "| Rank | Team | Champion | R16 | QF | SF | Final |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows[:10], 1):
        lines.append(
            f"| {i} | {r['team']} | {r['win_prob']*100:5.1f}% | "
            f"{r.get('reach_Round of 16', 0)*100:5.1f}% | "
            f"{r.get('reach_Quarter-final', 0)*100:5.1f}% | "
            f"{r.get('reach_Semi-final', 0)*100:5.1f}% | "
            f"{r.get('reach_Final', 0)*100:5.1f}% |"
        )
    lines += ["", "## Full table", ""]
    for r in rows:
        lines.append(f"- {r['team']}: {r['win_prob']*100:.2f}%")
    path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=str, default="output/report.md")
    parser.add_argument("--csv", type=str, default="output/predictions.csv")
    args = parser.parse_args()

    np.random.seed(args.seed)  # also for any direct numpy.random calls

    # 1) Pull data
    client = APIClient()
    used_fallback = not client.has_key
    data = _load(client)
    print(
        f"[load] teams={len(data['teams'])} players={len(data['players'])} "
        f"injuries={len(data['injuries'])} matches={len(data['matches'])} "
        f"team_stats={len(data['team_match_stats'])} "
        f"({'fallback' if used_fallback else 'live'})"
    )

    # 2) Build a quick lookups
    team_lookup = {t["id"]: t for t in data["teams"]}
    players_by_id = {p["id"]: p for p in data["players"]}

    # 3) Compute team strengths
    strengths = compute_team_strengths(
        data["teams"],
        data["matches"],
        data["team_match_stats"] or None,
        data["players"] or None,
    )

    # 4) Apply injury penalty
    penalty = compute_injury_penalty(data["injuries"], players_by_id)
    attack = {tid: s["attack"] for tid, s in strengths.items()}
    defense = {tid: s["defense"] for tid, s in strengths.items()}
    attack_adj, defense_adj = apply_injury_to_strengths(attack, defense, penalty)

    if penalty:
        print("[injuries] top penalties:")
        for tid, p in sorted(penalty.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {team_lookup.get(tid, {}).get('name', tid)}: {p*100:5.1f}%")

    # 5) Fit the Poisson model on historical data
    hist_path = Path(__file__).parent / "src" / "data" / "historical_2018_2022.json"
    historical = json.loads(hist_path.read_text())["data"]
    model = PoissonGoalModel().fit(
        historical,
        team_ids=[t["id"] for t in data["teams"]],
    )
    print(f"[model] league avg goals/team/match = {math.exp(model.mu):.3f}; fitted {len(model.attack)} teams")

    # 6) Combine fitted alphas/beta with the per-team live attack/defense
    #    as a multiplicative boost: stronger-than-average 2026 teams keep
    #    a positive residual, weaker ones go negative. The injury-adjusted
    #    live strengths are the primary signal; the historical fit is a
    #    regularizer for teams with thin 2026 data.
    blend = 0.7  # weight on live data (higher = trust 2026 form more)
    for tid, s in strengths.items():
        # Live ratios relative to the league-average 1.3 goals/match.
        # Use the *injury-adjusted* strengths here.
        live_a = attack_adj.get(tid, 1.3) / 1.3
        live_d = defense_adj.get(tid, 1.3) / 1.3
        fitted_a = model.attack.get(tid, 0.0)
        fitted_d = model.defense.get(tid, 0.0)
        # In log-space, multiply live ratio's log by blend.
        # Center so fitted baseline is preserved.
        model.attack[tid] = (1 - blend) * fitted_a + blend * math.log(max(live_a, 0.05))
        model.defense[tid] = (1 - blend) * fitted_d + blend * math.log(max(live_d, 0.05))
    # Re-center.
    aa = np.array(list(model.attack.values()))
    bb = np.array(list(model.defense.values()))
    a_mean = aa.mean()
    b_mean = bb.mean()
    for tid in list(model.attack):
        model.attack[tid] -= a_mean
        model.defense[tid] -= b_mean

    # 7) Build match objects and simulate
    matches = parse_matches(data["matches"])
    print(f"[sim] {len(matches)} knockout matches loaded; running {args.sims:,} sims")
    result = simulate_tournament(matches, model, n_sims=args.sims, seed=args.seed)

    # 8) Format and emit
    rows = format_predictions(result, team_lookup)
    _print_table(rows)
    # If the user passed an absolute path, honor it; otherwise drop
    # into ./output/ alongside the script.
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(exist_ok=True)
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = out_dir / csv_path.name
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = out_dir / report_path.name
    _write_csv(rows, csv_path)
    _write_report(rows, report_path, args.sims, used_fallback)
    print(f"\n[output] {csv_path}")
    print(f"[output] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
