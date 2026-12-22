"""pickem-backtest: how good were the frozen pre-lock probabilities?

    pickem-backtest [--root .] [--sims 20000]

Scores every Singapore 2026 match (3 Swiss stages and the playoffs) with the win probability
each frozen snapshot gave before the stage started, next to three baselines:

- coin flip: 50% for everyone;
- VRS (prior slope): strengths from VRS points alone at 0.4 logit per 100 points, the prior mean
  I set before the event;
- VRS (fitted in-sample): the same, with the slope that fits these very results best. It has
  seen the answers, so it flatters the baseline.

Round 1 of each stage and the playoff quarterfinals are reported apart: their odds were inputs
to the fit, so the model is close to the market there by construction. Later rounds had no
match odds in the fit at all.

Team outcomes are scored too: P(3-0), P(advance), P(0-3) and P(qualify) per team per stage,
from simulating the stage, against what happened.

Results come from Liquipedia pages saved in tests/fixtures/liquipedia/.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from pickem.data.stage_file import load_stage
from pickem.playoffs.odds import load_playoff_sheet, market_probabilities
from pickem.playoffs.results import liquipedia_matches
from pickem.probs.next_stage import replay_from_liquipedia
from pickem.probs.odds_csv import fair_probabilities, load_odds_csv
from pickem.probs.strength import bo1_matrix, bo3_from_bo1, bo5_from_bo1
from pickem.swiss import StageInput, simulate_swiss
from pickem.swiss.replay import StageReplay
from pickem.swiss.rules import is_bo3

PRIOR_SLOPE = 0.4
FIXTURES = Path("tests/fixtures/liquipedia")
STAGES: tuple[tuple[str, str, dict[str, str]], ...] = (
    ("singapore_stage1", "singapore_2026_stage_1.wiki", {}),
    ("singapore_stage2", "singapore_2026_stage_2.wiki", {}),
    ("singapore_stage3", "singapore_2026_stage_3.wiki", {"betboom": "bb team"}),
)
PLAYOFFS = ("singapore_playoffs", "singapore_2026_playoffs.wiki", {"navi": "Natus Vincere"})


@dataclass(frozen=True)
class Match:
    stage: str
    group: str
    """'odds input' for matches whose odds went into the fit, else 'no match odds'."""
    best_of: int
    winner_first: bool
    p_model: float
    """P(first-listed team wins) from the frozen snapshot."""
    vrs_gap: float
    """VRS points of the first team minus the second, in hundreds."""
    p_market: float | None = None
    """Margin-free book price for the first team, where the sheet had one."""


def series(p_map: NDArray[np.float64] | float, best_of: int) -> NDArray[np.float64]:
    p = np.asarray(p_map, dtype=np.float64)
    if best_of == 1:
        return p
    return bo3_from_bo1(p) if best_of == 3 else bo5_from_bo1(p)


def swiss_matches(
    root: Path, name: str, page: str, aliases: dict[str, str]
) -> tuple[list[Match], StageReplay, NDArray[np.float64], NDArray[np.float64]]:
    stage = load_stage(root / "snapshots" / f"{name}.json").stage
    sheet = load_odds_csv(root / "snapshots" / f"{name}_odds.csv")
    market = fair_probabilities(sheet).r1
    if tuple(sheet.teams) != tuple(stage.teams):
        raise ValueError(f"{name}: snapshot and odds sheet list different teams")
    text = (root / FIXTURES / page).read_text(encoding="utf-8")
    replay = replay_from_liquipedia(stage.teams, text, aliases)
    index = {t: i for i, t in enumerate(stage.teams)}
    wins = dict.fromkeys(stage.teams, 0)
    losses = dict.fromkeys(stage.teams, 0)
    out = []
    for r, matches in enumerate(replay.rounds, start=1):
        for m in matches:
            a, b = index[m.team1], index[m.team2]
            best_of = 3 if is_bo3((wins[m.team1], losses[m.team1])) else 1
            p = stage.p_bo3[a, b] if best_of == 3 else stage.p_bo1[a, b]
            out.append(
                Match(
                    stage=name,
                    group="odds input" if r == 1 else "no match odds",
                    best_of=best_of,
                    winner_first=m.winner == m.team1,
                    p_model=float(p),
                    vrs_gap=float(sheet.vrs_points[a] - sheet.vrs_points[b]) / 100.0,
                    p_market=float(market[a]) if r == 1 and not np.isnan(market[a]) else None,
                )
            )
        for m in matches:
            wins[m.winner] += 1
            losses[m.loser] += 1
    return out, replay, np.asarray(sheet.vrs_points, dtype=np.float64), stage.p_bo1


def playoff_matches(root: Path) -> list[Match]:
    name, page, aliases = PLAYOFFS
    snap = json.loads((root / "snapshots" / f"{name}.json").read_text(encoding="utf-8"))
    bracket = list(snap["bracket"])
    sheet = load_playoff_sheet(root / "snapshots" / f"{name}_odds.csv")
    if list(sheet.teams) != bracket:
        raise ValueError(f"{name}: snapshot and odds sheet list different teams")
    market = market_probabilities(sheet).qf
    p_map = bo1_matrix(snap["fit"]["strengths"])
    text = (root / FIXTURES / page).read_text(encoding="utf-8")
    results = liquipedia_matches(text, bracket, {k.casefold(): v for k, v in aliases.items()})
    if len(results) != 8:
        raise ValueError(f"{name}: expected 8 playoff matches on the page, got {len(results)}")
    out = []
    for k, (a, b, w) in enumerate(results):
        i, j = bracket.index(a), bracket.index(b)
        # Page order: 4 quarterfinals, 2 semifinals, the final (BO5), then the third-place match.
        best_of = 5 if k == 6 else 3
        out.append(
            Match(
                stage=name,
                group="odds input" if k < 4 else "no match odds",
                best_of=best_of,
                winner_first=w == a,
                p_model=float(series(p_map[i, j], best_of)),
                vrs_gap=float(sheet.vrs_points[i] - sheet.vrs_points[j]) / 100.0,
                p_market=float(market[i]) if k < 4 else None,
            )
        )
    return out


def vrs_probability(matches: Sequence[Match], slope: float) -> NDArray[np.float64]:
    gaps = np.array([m.vrs_gap for m in matches])
    p_map = 1.0 / (1.0 + np.exp(-slope * gaps))
    return np.array([float(series(p, m.best_of)) for p, m in zip(p_map, matches, strict=True)])


def fitted_slope(matches: Sequence[Match]) -> float:
    y = np.array([m.winner_first for m in matches])

    def nll(slope: float) -> float:
        p = np.clip(vrs_probability(matches, slope), 1e-9, 1 - 1e-9)
        return float(-np.sum(np.where(y, np.log(p), np.log(1 - p))))

    return float(minimize_scalar(nll, bounds=(0.0, 3.0), method="bounded").x)


def scores(p: NDArray[np.float64], y: NDArray[np.bool_]) -> tuple[float, float, float]:
    """Log loss (nats), Brier score and accuracy (a 50% call counts as half right)."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    log_loss = float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))
    brier = float(np.mean((p - y) ** 2))
    hit = np.where(p == 0.5, 0.5, (p > 0.5) == y)
    return log_loss, brier, float(np.mean(hit))


def match_table(matches: Sequence[Match], slope: float) -> list[str]:
    lines = [
        "| Matches | n | Model | VRS (prior slope) | VRS (fitted in-sample) | Coin flip |",
        "|---|---|---|---|---|---|",
    ]
    groups: list[tuple[str, list[Match]]] = [
        ("All", list(matches)),
        ("Round 1 and QF (odds were fit inputs)", [m for m in matches if m.group == "odds input"]),
        ("Later rounds (no match odds)", [m for m in matches if m.group == "no match odds"]),
    ]
    for stage in dict.fromkeys(m.stage for m in matches):
        groups.append((stage, [m for m in matches if m.stage == stage]))
    for label, ms in groups:
        y = np.array([m.winner_first for m in ms])
        cells = []
        for p in (
            np.array([m.p_model for m in ms]),
            vrs_probability(ms, PRIOR_SLOPE),
            vrs_probability(ms, slope),
            np.full(len(ms), 0.5),
        ):
            ll, br, acc = scores(p, y)
            cells.append(f"{ll:.3f} / {br:.3f} / {100 * acc:.0f}%")
        lines.append(f"| {label} | {len(ms)} | " + " | ".join(cells) + " |")
    return lines


def bootstrap_gain(
    p: NDArray[np.float64], q: NDArray[np.float64], y: NDArray[np.bool_], n: int = 10_000
) -> tuple[float, float, float]:
    """Mean log-loss improvement of p over q per match, with a 95% paired bootstrap interval."""
    p, q = np.clip(p, 1e-9, 1 - 1e-9), np.clip(q, 1e-9, 1 - 1e-9)
    gain = np.where(y, np.log(p) - np.log(q), np.log(1 - p) - np.log(1 - q))
    idx = np.random.default_rng(0).integers(0, len(gain), size=(n, len(gain)))
    low, high = np.percentile(gain[idx].mean(axis=1), [2.5, 97.5])
    return float(gain.mean()), float(low), float(high)


def gain_lines(matches: Sequence[Match], slope: float) -> list[str]:
    y = np.array([m.winner_first for m in matches])
    p = np.array([m.p_model for m in matches])
    lines = ["| Model vs | Log-loss gain per match | 95% interval |", "|---|---|---|"]
    for label, q in (
        ("coin flip", np.full(len(matches), 0.5)),
        ("VRS (prior slope)", vrs_probability(matches, PRIOR_SLOPE)),
        ("VRS (fitted in-sample)", vrs_probability(matches, slope)),
    ):
        mean, low, high = bootstrap_gain(p, q, y)
        lines.append(f"| {label} | {mean:+.3f} | {low:+.3f} to {high:+.3f} |")
    priced = [m for m in matches if m.p_market is not None]
    pm = np.array([m.p_market for m in priced], dtype=np.float64)
    ll_m, _, _ = scores(pm, np.array([m.winner_first for m in priced]))
    ll_p, _, _ = scores(
        np.array([m.p_model for m in priced]), np.array([m.winner_first for m in priced])
    )
    lines += [
        "",
        f"On the {len(priced)} matches with a match price, the book itself (margin removed) "
        f"scored log loss {ll_m:.3f} and the model {ll_p:.3f}.",
    ]
    return lines


def team_outcomes(
    replay: StageReplay, p_bo1: NDArray[np.float64], n_sims: int, seed: int
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.bool_]]]:
    """P(event) per team from simulating the stage, and whether it happened."""
    stage = StageInput(replay.teams, replay.seeds, p_bo1, bo3_from_bo1(p_bo1))
    sim = simulate_swiss(stage, n_sims, np.random.default_rng(seed))
    w, lo = sim.wins, sim.losses
    wins, losses = np.array(replay.wins), np.array(replay.losses)
    return {
        "3-0": ((lo == 0).mean(axis=0), losses == 0),
        "advance (3-1, 3-2)": (((w == 3) & (lo > 0)).mean(axis=0), (wins == 3) & (losses > 0)),
        "0-3": ((w == 0).mean(axis=0), wins == 0),
        "qualify": ((w == 3).mean(axis=0), wins == 3),
    }


def team_table(
    stages: Sequence[tuple[StageReplay, NDArray[np.float64], NDArray[np.float64]]],
    slope: float,
    n_sims: int,
) -> list[str]:
    pooled: dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]]]
    pooled = {}
    for k, (replay, vrs, p_bo1) in enumerate(stages):
        vrs_p = bo1_matrix(slope * (vrs - vrs.mean()) / 100.0)
        model = team_outcomes(replay, p_bo1, n_sims, seed=k)
        base = team_outcomes(replay, vrs_p, n_sims, seed=k)
        for event, (p, y) in model.items():
            pooled.setdefault(event, []).append((p, base[event][0], y))
    lines = [
        "| Event | n | Model Brier | VRS (prior slope) Brier | Base rate Brier |",
        "|---|---|---|---|---|",
    ]
    for event, parts in pooled.items():
        p = np.concatenate([a for a, _, _ in parts])
        b = np.concatenate([b for _, b, _ in parts])
        y = np.concatenate([c for _, _, c in parts]).astype(float)
        rate = {"3-0": 2 / 16, "advance (3-1, 3-2)": 6 / 16, "0-3": 2 / 16, "qualify": 0.5}[event]
        lines.append(
            f"| {event} | {len(y)} | {np.mean((p - y) ** 2):.3f} | {np.mean((b - y) ** 2):.3f} | "
            f"{np.mean((rate - y) ** 2):.3f} |"
        )
    return lines


def run(root: Path, n_sims: int = 20_000) -> list[str]:
    matches: list[Match] = []
    stages = []
    for name, page, aliases in STAGES:
        ms, replay, vrs, p_bo1 = swiss_matches(root, name, page, aliases)
        matches += ms
        stages.append((replay, vrs, p_bo1))
    matches += playoff_matches(root)
    slope = fitted_slope(matches)
    return [
        "Each cell: log loss / Brier score / accuracy. Lower is better for the first two.",
        f"VRS slopes: prior {PRIOR_SLOPE:.2f}, fitted in-sample {slope:.2f} logit per 100 "
        "points per map.",
        "",
        *match_table(matches, slope),
        "",
        "Positive gain means the model beat the baseline. Intervals resample matches.",
        "",
        *gain_lines(matches, slope),
        "",
        "Team outcomes per Swiss stage (16 teams x 3 stages), "
        f"from {n_sims:,} simulated stages each:",
        "",
        *team_table(stages, PRIOR_SLOPE, n_sims),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pickem-backtest", description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=".", help="repo folder with snapshots/ and tests/")
    parser.add_argument("--sims", type=int, default=20_000, help="stage sims for team outcomes")
    args = parser.parse_args(argv)
    try:
        lines = run(Path(args.root), args.sims)
    except (OSError, ValueError, KeyError) as exc:
        print(f"pickem-backtest: error: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
