"""Dixon-Coles-style Poisson goal model.

For a match between teams A and B, both at neutral venue:

    goals_A ~ Poisson(lambda_A)
    goals_B ~ Poisson(lambda_B)
    log lambda_A = mu + alpha_A - beta_B
    log lambda_B = mu + alpha_B - beta_A

where mu is the league-average goal rate per team per match, alpha is
attack strength (positive = scores more) and beta is defensive
weakness (positive = concedes more). The standard sum-to-zero
identifiability constraint is applied:

    sum_t alpha_t = 0
    sum_t beta_t = 0

The model is fit by maximum likelihood on historical match data. The
likelihood for a single match is:

    L = P(goals_A | lambda_A) * P(goals_B | lambda_B)

We use scipy.optimize for the MLE. If scipy is unavailable, fall back
to a coarse grid search.

The model exposes a `predict_match(home, away)` API that returns the
2D goal-probability matrix up to a configurable max goals, and from
that the per-team win / draw / loss probabilities.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def _poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


@dataclass
class PoissonGoalModel:
    """Fitted Dixon-Coles Poisson model."""

    mu: float = 1.3                       # league-average goals per team per match
    attack: dict[int, float] = field(default_factory=dict)   # team_id -> alpha
    defense: dict[int, float] = field(default_factory=dict) # team_id -> beta
    home_advantage: float = 1.05          # multiplicative on lambda for the home side
    max_goals: int = 6                    # truncate goal grid at this

    # --- fitting --------------------------------------------------------

    def fit(
        self,
        matches: Sequence[dict],
        team_ids: Sequence[int],
        neutral_venue_default: bool = True,
    ) -> "PoissonGoalModel":
        """Fit mu, attack, defense by MLE on a list of historical matches.

        Each match dict needs: home_team_id, away_team_id, home_goals, away_goals.
        Optional: neutral_venue (bool). If neutral, no home_advantage is applied.
        """
        teams = sorted(set(team_ids))
        team_index = {tid: i for i, tid in enumerate(teams)}
        n = len(teams)
        if n == 0 or not matches:
            return self

        # Parameters: mu, then alpha[0..n-1], then beta[0..n-1].
        # We'll reparameterize to drop the sum-to-zero constraints:
        #   alpha[0] is free; alpha[i] = alpha[i-1] + delta_alpha[i-1] for i > 0
        # Same for beta. This guarantees sum-to-zero implicitly.
        n_params = 1 + 2 * n

        def unpack(theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            mu = float(theta[0])
            delta_a = theta[1 : 1 + n - 1]
            delta_b = theta[1 + n - 1 : 1 + 2 * (n - 1)]
            a = np.zeros(n)
            b = np.zeros(n)
            a[0] = 0.0  # anchor
            if n > 1:
                a[1:] = np.cumsum(delta_a)
                # re-center
                a = a - a.mean()
                b[1:] = np.cumsum(delta_b)
                b = b - b.mean()
            return mu, a, b

        def neg_log_lik(theta: np.ndarray) -> float:
            mu, a, b = unpack(theta)
            if mu <= 0:
                return 1e9
            ll = 0.0
            for m in matches:
                hi = m["home_team_id"]
                ai = m["away_team_id"]
                if hi not in team_index or ai not in team_index:
                    continue
                hg = int(m["home_goals"])
                ag = int(m["away_goals"])
                neutral = m.get("neutral_venue", neutral_venue_default)
                ha = 1.0 if neutral else self.home_advantage
                la = math.exp(mu + a[team_index[hi]] - b[team_index[ai]]) * ha
                lb = math.exp(mu + a[team_index[ai]] - b[team_index[hi]]) * (1.0 / ha)
                ll += math.log(max(_poisson_pmf(hg, la), 1e-12))
                ll += math.log(max(_poisson_pmf(ag, lb), 1e-12))
            return -ll

        # Initial guess: mu=1.3, alphas/betas near 0.
        x0 = np.zeros(n_params)
        x0[0] = math.log(1.3)

        theta_hat = self._minimize(neg_log_lik, x0)
        mu_hat, a_hat, b_hat = unpack(theta_hat)
        self.mu = float(mu_hat)
        self.attack = {tid: float(a_hat[team_index[tid]]) for tid in teams}
        self.defense = {tid: float(b_hat[team_index[tid]]) for tid in teams}
        return self

    @staticmethod
    def _minimize(fn, x0: np.ndarray) -> np.ndarray:
        """Use scipy if available, else a simple coordinate-descent fallback."""
        try:
            from scipy.optimize import minimize
            result = minimize(fn, x0, method="L-BFGS-B", options={"maxiter": 200})
            return result.x
        except Exception:
            # Naive fallback: very slow but works without scipy.
            theta = x0.copy()
            step = 0.05
            for _ in range(2000):
                improved = False
                for i in range(len(theta)):
                    for sign in (-1, 1):
                        trial = theta.copy()
                        trial[i] += sign * step
                        if fn(trial) < fn(theta):
                            theta = trial
                            improved = True
                if not improved:
                    step *= 0.5
                    if step < 1e-4:
                        break
            return theta

    # --- prediction -----------------------------------------------------

    def expected_goals(self, home: int, away: int, neutral: bool = True) -> tuple[float, float]:
        """Return (lambda_home, lambda_away) for a given matchup."""
        a_h = self.attack.get(home, 0.0)
        b_h = self.defense.get(home, 0.0)
        a_a = self.attack.get(away, 0.0)
        b_a = self.defense.get(away, 0.0)
        ha = 1.0 if neutral else self.home_advantage
        la = math.exp(self.mu + a_h - b_a) * ha
        lb = math.exp(self.mu + a_a - b_h) * (1.0 / ha)
        return la, lb

    def predict_match(
        self,
        home: int,
        away: int,
        neutral: bool = True,
    ) -> dict:
        """Return probabilities for a match.

        Output:
            {
                "lambda_home": float, "lambda_away": float,
                "p_home": float, "p_draw": float, "p_away": float,
                "p_home_et_or_pen": float,  # conditional on being level after 90
                "matrix": ndarray of shape (max_goals+1, max_goals+1),
            }
        """
        la, lb = self.expected_goals(home, away, neutral=neutral)
        m = self.max_goals
        matrix = np.zeros((m + 1, m + 1))
        for i in range(m + 1):
            for j in range(m + 1):
                matrix[i, j] = _poisson_pmf(i, la) * _poisson_pmf(j, lb)

        p_home = float(np.tril(matrix, -1).sum())      # i > j
        p_draw = float(np.diag(matrix).sum())
        p_away = float(np.triu(matrix, 1).sum())       # i < j

        return {
            "lambda_home": la,
            "lambda_away": lb,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "matrix": matrix,
        }

    def sample_winner(self, home: int, away: int, neutral: bool = True, rng: np.random.Generator | None = None) -> int:
        """Draw a winner ID (home or away) from the predictive distribution.

        Draws go to extra time / penalties, modeled as 50/50.
        """
        if rng is None:
            rng = np.random.default_rng()
        probs = self.predict_match(home, away, neutral=neutral)
        r = rng.random()
        if r < probs["p_home"]:
            return home
        if r < probs["p_home"] + probs["p_draw"]:
            return home if rng.random() < 0.5 else away
        return away
