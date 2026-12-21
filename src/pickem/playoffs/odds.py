"""Playoff strengths fitted from bookmaker odds, the same way as the Swiss stages.

The sheet has one row per playoff team in seed order (seed k is bracket index k - 1)::

    seed,team,vrs_points,qf_opponent,qf_odds,reach_final_odds,win_major_odds

Margins are removed with the power method: each quarterfinal pair sums to 1, the reach-final
market to 2 and the win-Major market to 1 (the 8 playoff teams are the whole field). The fit is a
MAP least-squares on logit residuals, as in ``pickem.probs.fit``:

    quarterfinal  logit p_hat(i beats j) ~ logit P_BO3(i beats j | s)   sd sigma_match
    reach final   logit r_hat_i          ~ logit P(reach final | s)     sd sigma_qualify
    win Major     logit w_hat_i          ~ logit P(champion | s)        sd sigma_major
    prior         s_i ~ N(b (VRS_i - mean) / 100, prior_sd^2), b ~ N(vrs_slope, vrs_slope_sd^2)

The outright probabilities come from the exact enumeration of the 256 bracket outcomes, so the
fit uses the real format (BO3 quarter- and semifinals, BO5 final). Strengths are logit per map,
like the Swiss fits; the covariance is the Laplace approximation at the optimum.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import logit

from pickem.playoffs.bracket import (
    N_TEAMS,
    QF_SEEDS,
    MatchProbabilities,
    PlayoffFormat,
    outcome_probabilities,
    team_odds,
)
from pickem.probs.fit import FitConfig
from pickem.probs.margin import remove_margin
from pickem.probs.strength import StrengthModel, bo1_matrix

COLUMNS = (
    "seed",
    "team",
    "vrs_points",
    "qf_opponent",
    "qf_odds",
    "reach_final_odds",
    "win_major_odds",
)
_EPS = 1e-6


@dataclass(frozen=True)
class PlayoffSheet:
    teams: tuple[str, ...]
    """Bracket order: seed 1 first."""
    vrs_points: NDArray[np.float64]
    qf_odds: NDArray[np.float64]
    reach_final_odds: NDArray[np.float64]
    win_major_odds: NDArray[np.float64]


def load_playoff_sheet(path: str | Path) -> PlayoffSheet:
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    if not rows or set(COLUMNS) - set(rows[0]):
        raise ValueError(f"{path}: columns must include {', '.join(COLUMNS)}")
    rows.sort(key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in rows] != list(range(1, N_TEAMS + 1)):
        raise ValueError(f"{path}: needs seeds 1-{N_TEAMS}, one row each")
    teams = tuple(r["team"].strip() for r in rows)
    for a, b in QF_SEEDS:
        if rows[a - 1]["qf_opponent"].strip() != teams[b - 1]:
            raise ValueError(
                f"{path}: seed {a} ({teams[a - 1]}) should play seed {b} ({teams[b - 1]}) in the "
                f"quarterfinals, but its qf_opponent is {rows[a - 1]['qf_opponent']!r}"
            )
        if rows[b - 1]["qf_opponent"].strip() != teams[a - 1]:
            raise ValueError(f"{path}: {teams[b - 1]}'s qf_opponent should be {teams[a - 1]}")

    def column(name: str) -> NDArray[np.float64]:
        try:
            values = np.array([float(r[name]) for r in rows])
        except ValueError as exc:
            raise ValueError(f"{path}: every {name} must be a number") from exc
        return values

    sheet = PlayoffSheet(
        teams,
        column("vrs_points"),
        column("qf_odds"),
        column("reach_final_odds"),
        column("win_major_odds"),
    )
    for name in ("qf_odds", "reach_final_odds", "win_major_odds"):
        if not np.all(getattr(sheet, name) > 1.0):
            raise ValueError(f"{path}: {name} must be decimal odds above 1")
    return sheet


@dataclass(frozen=True)
class MarketProbabilities:
    """Margin-free book probabilities, per bracket team."""

    qf: NDArray[np.float64]
    reach_final: NDArray[np.float64]
    champion: NDArray[np.float64]
    overround: dict[str, float]


def market_probabilities(sheet: PlayoffSheet) -> MarketProbabilities:
    qf = np.zeros(N_TEAMS)
    over = []
    for a, b in QF_SEEDS:
        pair = sheet.qf_odds[[a - 1, b - 1]]
        qf[[a - 1, b - 1]] = remove_margin(pair, total=1.0)
        over.append(float((1 / pair).sum() - 1))
    return MarketProbabilities(
        qf=qf,
        reach_final=remove_margin(sheet.reach_final_odds, total=2.0),
        champion=remove_margin(sheet.win_major_odds, total=1.0),
        overround={
            "quarterfinals": float(np.mean(over)),
            "reach final": float((1 / sheet.reach_final_odds).sum() / 2 - 1),
            "win Major": float((1 / sheet.win_major_odds).sum() - 1),
        },
    )


def exact_odds(
    strengths: NDArray[np.float64], fmt: PlayoffFormat
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """(P(win QF), P(reach final), P(champion)) per bracket team for fixed strengths."""
    probs = MatchProbabilities.from_maps(bo1_matrix(strengths)[None])
    odds = team_odds(outcome_probabilities(probs, fmt)[0], fmt)
    return odds.win_qf, odds.reach_final, odds.champion


@dataclass(frozen=True)
class PlayoffFit:
    teams: tuple[str, ...]
    strengths: NDArray[np.float64]
    covariance: NDArray[np.float64]
    vrs_slope: float
    market: MarketProbabilities
    model_qf: NDArray[np.float64]
    model_reach_final: NDArray[np.float64]
    model_champion: NDArray[np.float64]
    residual_rms: dict[str, float]
    config: FitConfig

    def strength_model(self, spread: float = 1.0) -> StrengthModel:
        return StrengthModel(self.strengths, self.covariance, spread=spread)

    def report(self) -> dict[str, object]:
        return {
            "teams": list(self.teams),
            "strengths": self.strengths.tolist(),
            "covariance": self.covariance.tolist(),
            "vrs_slope_per_100": self.vrs_slope,
            "residual_rms": self.residual_rms,
            "overround": self.market.overround,
            "config": asdict(self.config),
        }


def fit_playoffs(
    sheet: PlayoffSheet, fmt: PlayoffFormat, config: FitConfig | None = None
) -> PlayoffFit:
    config = config or FitConfig()
    market = market_probabilities(sheet)
    z = (sheet.vrs_points - sheet.vrs_points.mean()) / 100.0
    favourites = [a - 1 for a, _ in QF_SEEDS]
    qf_target = logit(np.clip(market.qf[favourites], _EPS, 1 - _EPS))
    rf_target = logit(np.clip(market.reach_final, _EPS, 1 - _EPS))
    w_target = logit(np.clip(market.champion, _EPS, 1 - _EPS))

    def parts(theta: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        s, b = theta[:N_TEAMS], theta[N_TEAMS]
        win_qf, reach, champ = exact_odds(s, fmt)

        def clip(p: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(logit(np.clip(p, _EPS, 1 - _EPS)), dtype=np.float64)

        return {
            "quarterfinals": (qf_target - clip(win_qf[favourites])) / config.sigma_match,
            "reach final": (rf_target - clip(reach)) / config.sigma_qualify,
            "win Major": (w_target - clip(champ)) / config.sigma_major,
            "prior": np.concatenate(
                [(s - b * z) / config.prior_sd, [(b - config.vrs_slope_mean) / config.vrs_slope_sd]]
            ),
        }

    def residuals(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.concatenate(list(parts(theta).values()))

    start = np.concatenate([np.zeros(N_TEAMS), [config.vrs_slope_mean]])
    solution = least_squares(residuals, start, method="trf", x_scale="jac")
    if not solution.success:
        raise ValueError(f"the playoff odds fit did not converge: {solution.message}")
    jac = np.asarray(solution.jac, dtype=np.float64)
    covariance = np.linalg.inv(jac.T @ jac)[:N_TEAMS, :N_TEAMS]
    s = solution.x[:N_TEAMS]
    win_qf, reach, champ = exact_odds(s, fmt)
    final = parts(solution.x)
    return PlayoffFit(
        teams=sheet.teams,
        strengths=s,
        covariance=(covariance + covariance.T) / 2.0,
        vrs_slope=float(solution.x[N_TEAMS]),
        market=market,
        model_qf=win_qf,
        model_reach_final=reach,
        model_champion=champ,
        residual_rms={
            k: float(math.sqrt(float(np.mean(v**2)))) for k, v in final.items() if k != "prior"
        },
        config=config,
    )


def match_probabilities_from_fit(
    fit: PlayoffFit, *, spread: float = 1.0, draws: int = 20_000, rng: np.random.Generator
) -> MatchProbabilities:
    if spread == 0:
        return MatchProbabilities.from_maps(bo1_matrix(fit.strengths)[None])
    model = fit.strength_model(spread)
    factor = model.factor()
    strengths = np.stack([model.sample(rng, spread, factor) for _ in range(draws)])
    return MatchProbabilities.from_maps(np.stack([bo1_matrix(x) for x in strengths]))
