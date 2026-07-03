# FIFA World Cup 2026 Winner Prediction

A model that uses the [BallDontLie FIFA World Cup API](https://www.balldontlie.io/openapi/fifa.yml) — including the **injuries endpoint** — to estimate each remaining team's chance of winning the 2026 World Cup.

The tournament is currently in progress (group stage complete, Round of 32 underway as of July 2, 2026). The model treats completed matches as known and simulates the rest of the knockout bracket.

## How it works

1. **Pull data** — teams, players, injuries, group standings, matches, and per-team xG/xGA stats (live from the API, or from the bundled `src/data/*.json` snapshot if no API key is set).
2. **Build team-strength features** — attack (xG/match), defense (xGA/match), squad value (player rating × minutes), depth, and recent form.
3. **Adjust for injuries** — an OUT-rated player at a critical position (GK, central defense, attack) costs more than a backup midfielder. See `src/injuries.py` for the weighting scheme.
4. **Fit a Dixon-Coles / Poisson goal model** on 2018 + 2022 World Cup group-stage results.
5. **Monte-Carlo simulate** the remaining knockout bracket 20,000 times.
6. **Report** each team's win probability in `output/predictions.csv` and `output/report.md`.

## Run it

```bash
# 1. (Optional) install deps
python -m pip install -r requirements.txt

# 2. (Optional) set your API key — without it the bundled fallback dataset is used
export BALLDONTLIE_API_KEY=...

# 3. Run
python run.py
```

CLI flags:

- `--sims 20000` — number of Monte-Carlo simulations (default 20,000)
- `--seed 42` — numpy seed for reproducibility
- `--report output/report.md` — path to the Markdown report

## Output

A top-10 table printed to stdout:

```
team        win_prob  r16  qf   sf   final  champion
Brazil      0.187     ...  ...  ...  ...    ...
France      0.143     ...  ...  ...  ...    ...
...
```

Plus `output/predictions.csv` (full table) and `output/report.md` (with the top teams' round-by-round progression probabilities).

## Project layout

```
src/
├── api.py         # typed client for the BallDontLie FIFA endpoints
├── features.py    # team-strength feature engineering
├── injuries.py    # injury list → squad-strength penalty
├── model.py       # Dixon-Coles / Poisson goal model
├── simulate.py    # knockout-bracket Monte Carlo
└── data/          # bundled fallback snapshot
```

## Limitations

- The bundled fallback dataset is a static snapshot, not a live feed. Win probabilities from it are illustrative.
- Penalty shootouts are modeled as 50/50 — in reality they tilt slightly toward the better-ranked team, but the effect is small.
- No player-prop / bookmaker prior is used. The model is bookmaker-free.
