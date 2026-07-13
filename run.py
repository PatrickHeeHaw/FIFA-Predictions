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
from src.prior import (  # noqa: E402
    blend_with_prior,
    build_priors,
    count_appearances,
    data_confidence,
)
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
        ("confidence", 11),
        ("reach_Round of 16", 14),
        ("reach_Quarter-final", 18),
        ("reach_Semi-final", 16),
        ("reach_Final", 12),
    ]
    def _right(name, w):
        return f"{name:>{w}}"
    def _left(name, w):
        return f"{name:<{w}}"
    def _fmt(name, w, val):
        if name in ("win_prob",) or name.startswith("reach_"):
            if isinstance(val, float):
                return f"{val*100:5.1f}%"
            return f"{val!s}"
        return str(val)
    header = "  ".join(
        _right(name, w) if name in ("win_prob", "confidence") or name.startswith("reach_")
        else _left(name, w)
        for name, w in cols
    )
    print(header)
    print("-" * len(header))
    for r in rows[:10]:
        cells = []
        for name, w in cols:
            val = r.get(name, 0)
            s = _fmt(name, w, val)
            cells.append(
                _right(name, w) if name in ("win_prob", "confidence") or name.startswith("reach_")
                else _left(name, w)
            )
            cells[-1] = (
                f"{s:>{w}}" if name in ("win_prob", "confidence") or name.startswith("reach_")
                else f"{s:<{w}}"
            )
        print("  ".join(cells))


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = ["team", "abbr", "confidence", "win_prob"]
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
        "Confidence levels indicate how much the team's win probability is anchored in data vs. the FIFA-rank prior:",
        "  - **high**: team has 8+ historical World Cup matches; estimate is MLE-driven.",
        "  - **medium**: 2–7 matches; estimate blends MLE and prior roughly equally.",
        "  - **low**: 0–1 matches; estimate is dominated by the FIFA-rank prior.",
        "",
        "## Top 10",
        "",
        "| Rank | Team | Confidence | Champion | R16 | QF | SF | Final |",
        "|---:|---|:---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows[:10], 1):
        lines.append(
            f"| {i} | {r['team']} | {r.get('confidence', 'low')} | {r['win_prob']*100:5.1f}% | "
            f"{r.get('reach_Round of 16', 0)*100:5.1f}% | "
            f"{r.get('reach_Quarter-final', 0)*100:5.1f}% | "
            f"{r.get('reach_Semi-final', 0)*100:5.1f}% | "
            f"{r.get('reach_Final', 0)*100:5.1f}% |"
        )
    lines += ["", "## Full table", ""]
    for r in rows:
        lines.append(
            f"- {r['team']:24} [{r.get('confidence', 'low')}] {r['win_prob']*100:6.2f}%"
        )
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

    # 6) Build a FIFA-rank prior and blend it with the fitted MLE so
    #    that teams with no World Cup history (Cape Verde, Curaçao,
    #    Uzbekistan) aren't treated as league-average. The blend weight
    #    on the MLE is `appearances / (appearances + 3)`, so:
    #       - 0 appearances -> prior fully dominates
    #       - 9+ appearances -> MLE dominates (>0.75 weight)
    rankings_path = Path(__file__).parent / "src" / "data" / "fifa_rankings_2026.json"
    rankings = json.loads(rankings_path.read_text())["data"]
    prior_a, prior_d = build_priors(rankings, league_mean=math.exp(model.mu))
    appearances = count_appearances(historical, [t["id"] for t in data["teams"]])

    # Count matches per team in the fitted MLE so we can drive the
    # data-confidence column in the report.
    confidence = {tid: data_confidence(n) for tid, n in appearances.items()}

    # Blend MLE with prior.
    fit_attack = {tid: model.attack.get(tid, 0.0) for tid in [t["id"] for t in data["teams"]]}
    fit_defense = {tid: model.defense.get(tid, 0.0) for tid in [t["id"] for t in data["teams"]]}
    blended_a, blended_d, mle_weight = blend_with_prior(
        fit_attack, fit_defense, prior_a, prior_d, appearances
    )

    # Now lightly mix in the live 2026 signals (injury-adjusted xG,
    # squad ratings) on top of the MLE+prior blend. The live blend
    # weight is small because the prior has already absorbed most of
    # the small-data teams; live data is most useful for teams we've
    # already seen a lot of (it captures current form / injuries).
    live_blend = 0.3
    for tid, s in strengths.items():
        live_a = attack_adj.get(tid, 1.3) / 1.3
        live_d = defense_adj.get(tid, 1.3) / 1.3
        blended_a[tid] = (1 - live_blend) * blended_a.get(tid, 0.0) + live_blend * math.log(max(live_a, 0.05))
        blended_d[tid] = (1 - live_blend) * blended_d.get(tid, 0.0) + live_blend * math.log(max(live_d, 0.05))

    # Apply the MLE+prior blend result to the model and re-center.
    for tid in [t["id"] for t in data["teams"]]:
        model.attack[tid] = blended_a.get(tid, 0.0)
        model.defense[tid] = blended_d.get(tid, 0.0)
    # Re-center to keep sum-to-zero identifiability.
    aa = np.array(list(model.attack.values()))
    bb = np.array(list(model.defense.values()))
    a_mean = aa.mean()
    b_mean = bb.mean()
    for tid in list(model.attack):
        model.attack[tid] -= a_mean
        model.defense[tid] -= b_mean

    # Report confidence distribution.
    from collections import Counter
    conf_dist = Counter(confidence.values())
    print(
        f"[prior] data confidence: "
        f"high={conf_dist.get('high', 0)}, "
        f"med={conf_dist.get('medium', 0)}, "
        f"low={conf_dist.get('low', 0)}"
    )
    # Show a few specific teams for transparency.
    for tid in (8, 32, 48, 1, 16):  # Cape Verde, Paraguay, Uzbekistan, Argentina, France
        team = next((t for t in data["teams"] if t["id"] == tid), None)
        if team is None:
            continue
        n = appearances.get(tid, 0)
        print(
            f"  {team['name']:18} appearances={n:2d}  "
            f"prior_a={prior_a.get(tid, 0.0):+.2f}  "
            f"final_a={model.attack.get(tid, 0.0):+.2f}  "
            f"confidence={confidence.get(tid, 'low')}"
        )

    # 7) Build match objects and simulate
    matches = parse_matches(data["matches"])
    print(f"[sim] {len(matches)} knockout matches loaded; running {args.sims:,} sims")
    result = simulate_tournament(matches, model, n_sims=args.sims, seed=args.seed)

    # 8) Format and emit
    rows = format_predictions(result, team_lookup, confidence_lookup=confidence)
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
