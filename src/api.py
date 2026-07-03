"""Typed client for the BallDontLie FIFA World Cup API.

If `BALLDONTLIE_API_KEY` is unset, the 401 fallback to bundled JSON in
`src/data/` is used automatically — the rest of the pipeline can be
exercised end-to-end without a key.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import requests

BASE_URL = "https://api.balldontlie.io"
DATA_DIR = Path(__file__).parent / "data"

# Endpoints that work on the base tier (no GOAT subscription needed).
OPEN_ENDPOINTS = {"teams", "stadiums", "group_standings"}

# Endpoints that require a paid subscription. The fallback data covers the
# fields the model actually needs.
PAID_ENDPOINTS = {
    "players",
    "player_injuries",
    "rosters",
    "matches",
    "match_lineups",
    "match_events",
    "player_match_stats",
    "team_match_stats",
    "match_shots",
    "match_momentum",
    "match_best_players",
    "match_avg_positions",
    "match_team_form",
    "odds",
    "odds/opening",
    "odds/futures",
    "odds/player_props",
    "odds/player_props/opening",
}

# Mapping: endpoint name -> fallback JSON filename (under src/data/).
_FALLBACK_FILES = {
    "teams": "teams_2026.json",
    "players": "players_2026.json",
    "player_injuries": "injuries_2026.json",
    "rosters": "rosters_2026.json",
    "group_standings": "group_standings_2026.json",
    "matches": "matches_2026.json",
    "odds/futures": "odds_futures_2026.json",
}
# team_match_stats has no bundled fallback — it's optional; the model
# falls back to a league-average xG when the data is missing.


class APIClient:
    """Thin client. Auto-paginates and falls back to bundled JSON on 401 / no key."""

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.environ.get("BALLDONTLIE_API_KEY")
        self.timeout = timeout
        self.session = requests.Session()
        if self.api_key:
            self.session.headers["Authorization"] = self.api_key

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    def _get(self, endpoint: str, params: dict | None = None) -> dict:
        url = f"{BASE_URL}/fifa/worldcup/v1/{endpoint}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        if resp.status_code == 401:
            raise PermissionError(f"401 from {endpoint}")
        resp.raise_for_status()
        return resp.json()

    def _paginate(self, endpoint: str, params: dict | None = None) -> Iterator[dict]:
        params = dict(params or {})
        cursor: str | None = None
        while True:
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            payload = self._get(endpoint, page_params)
            for row in payload.get("data", []):
                yield row
            cursor = payload.get("meta", {}).get("next_cursor")
            if not cursor:
                return

    def _load_fallback(self, endpoint: str) -> list[dict]:
        fname = _FALLBACK_FILES.get(endpoint)
        if fname is None:
            # Endpoints with no bundled fallback (e.g. team_match_stats)
            # are optional; treat as empty so the model can still run.
            return []
        path = DATA_DIR / fname
        if not path.exists():
            return []
        with path.open() as f:
            return json.load(f).get("data", [])

    def fetch(self, endpoint: str, params: dict | None = None) -> list[dict]:
        """Fetch all records for an endpoint, paginating as needed.

        Falls back to bundled JSON if no API key is set or auth fails.
        """
        if not self.has_key:
            return self._load_fallback(endpoint)
        try:
            return list(self._paginate(endpoint, params))
        except PermissionError:
            return self._load_fallback(endpoint)


def all_team_ids() -> list[int]:
    """Convenience: read team IDs from the bundled teams file."""
    with (DATA_DIR / "teams_2026.json").open() as f:
        return [t["id"] for t in json.load(f)["data"]]
