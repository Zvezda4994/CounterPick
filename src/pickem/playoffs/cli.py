"""pickem-playoffs: the best playoff Pick'Em picks for the 8-team bracket, by brute force.

Every legal set of picks is scored exactly against all 256 bracket outcomes, under both rule sets
(bracket-consistent and independent per round). With strength uncertainty, picks are chosen on one
set of strength draws and reported on another.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pickem.data.liquipedia import fetch_wikitext, page_url
from pickem.data.stage_file import load_stage
from pickem.optimizer.compare import resolve_team
from pickem.playoffs.board import PlayoffCard, freeze_playoffs
from pickem.playoffs.bracket import (
    FORMATS,
    QF_SEEDS,
    PlayoffFormat,
    match_probabilities,
    outcome_probabilities,
    playoff_seeds,
    team_odds,
)
from pickem.playoffs.odds import (
    PlayoffFit,
    fit_playoffs,
    load_playoff_sheet,
    match_probabilities_from_fit,
)
from pickem.playoffs.picks import (
    MODES,
    Mode,
    Objective,
    PickScore,
    PlayoffPick,
    best_picks,
    favourites_pick,
    parse_picks,
    picks_for,
    rank,
    score_picks,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickem-playoffs",
        description="Brute-force the best playoff Pick'Em picks for the 8-team bracket.",
    )
    parser.add_argument("--stage", help="Stage 3 stage file (from pickem-odds)")
    parser.add_argument(
        "--odds",
        help="playoff odds sheet (QF lines, reach final, win Major): fit strengths from it "
        "instead of the Stage 3 file; its seed order is the bracket",
    )
    seeding = parser.add_mutually_exclusive_group()
    seeding.add_argument("--results", help="Stage 3 results CSV (round,team1,team2,winner)")
    seeding.add_argument("--liquipedia", metavar="PAGE", help="e.g. PGL/2026/Singapore/Stage_3")
    seeding.add_argument("--bracket", help='8 teams in playoff seed order, "T1,...,T8" (what-if)')
    parser.add_argument("--alias", action="append", default=[], metavar="FROM=TO")
    parser.add_argument("--mode", choices=("both", *MODES), default="both")
    parser.add_argument("--format", choices=tuple(FORMATS), default="singapore")
    parser.add_argument(
        "--spread", type=float, help="strength-uncertainty multiplier (default: file's)"
    )
    parser.add_argument("--draws", type=int, default=20_000, help="strength draws per set")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--min-qf", type=int, default=2)
    parser.add_argument("--min-sf", type=int, default=1)
    parser.add_argument("--min-gf", type=int, default=1)
    parser.add_argument(
        "--min-challenges",
        type=int,
        default=3,
        help="pass at least this many of the QF, SF and GF challenges (default 3 = all)",
    )
    parser.add_argument("--picks", help='score your own picks: "qf: A, B, C, D; sf: A, C; gf: A"')
    parser.add_argument(
        "--card",
        action="append",
        default=[],
        metavar="NAME=PICKS",
        help='score a named card, e.g. "A=qf: A, B, C, D; sf: A, C; gf: A" (repeatable)',
    )
    parser.add_argument("--card-source", default="me-variant", help="source for --card entries")
    parser.add_argument(
        "--freeze",
        metavar="NAME",
        help="with --odds: write snapshots/NAME.json and cards/NAME.csv (top bracket-consistent "
        "cards plus --card entries); never replaces a snapshot",
    )
    parser.add_argument("--note", default="", help="provenance note for --freeze")
    parser.add_argument("--root", default=".", help="folder holding cards/ and snapshots/")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.draws < 2 or args.top < 1:
            raise ValueError("--draws must be at least 2 and --top at least 1")
        fmt = FORMATS[args.format]
        objective = Objective(args.min_qf, args.min_sf, args.min_gf, args.min_challenges)
        rng = np.random.default_rng(args.seed)
        fit: PlayoffFit | None = None
        if args.odds:
            if args.stage or args.results or args.liquipedia or args.bracket:
                raise ValueError("--odds sets the bracket and strengths; drop --stage and seeding")
            fit = fit_playoffs(load_playoff_sheet(args.odds), fmt)
            bracket = fit.teams
            source = f"the seed order in {args.odds}"
            spread = 1.0 if args.spread is None else args.spread
            if spread < 0:
                raise ValueError("spread must be 0 or more")
            search = match_probabilities_from_fit(fit, spread=spread, draws=args.draws, rng=rng)
            report = (
                match_probabilities_from_fit(fit, spread=spread, draws=args.draws, rng=rng)
                if search.n_draws > 1
                else search
            )
            strengths_from = f"the odds fit of {args.odds}"
        else:
            if not args.stage or not (args.results or args.liquipedia or args.bracket):
                raise ValueError(
                    "give --odds, or --stage with --results, --liquipedia or --bracket"
                )
            if args.freeze:
                raise ValueError("--freeze needs --odds")
            stage_file = load_stage(args.stage)
            teams = stage_file.stage.teams
            if args.bracket:
                bracket = tuple(teams[resolve_team(n, teams)] for n in args.bracket.split(","))
                source = "--bracket"
            elif args.results:
                bracket = playoff_seeds(stage_file, results_csv=args.results)
                source = f"Stage 3 results in {args.results}"
            else:
                aliases = dict(item.partition("=")[::2] for item in args.alias)
                bracket = playoff_seeds(
                    stage_file, wikitext=fetch_wikitext(args.liquipedia), aliases=aliases
                )
                source = f"Stage 3 results at {page_url(args.liquipedia)}"
            search = match_probabilities(
                stage_file, bracket, spread=args.spread, draws=args.draws, rng=rng
            )
            report = (
                match_probabilities(
                    stage_file, bracket, spread=args.spread, draws=args.draws, rng=rng
                )
                if search.n_draws > 1
                else search
            )
            strengths_from = args.stage
        user = parse_picks(args.picks, bracket) if args.picks else None
        named = []
        for item in args.card:
            label, sep, text = item.partition("=")
            if not sep or not label.strip():
                raise ValueError(f"--card needs NAME=PICKS, got {item!r}")
            named.append((label.strip(), parse_picks(text, bracket)))
    except (OSError, ValueError) as exc:
        print(f"pickem-playoffs: error: {exc}", file=sys.stderr)
        return 2

    search_draws = outcome_probabilities(search, fmt)
    report_draws = outcome_probabilities(report, fmt)
    modes: tuple[Mode, ...] = MODES if args.mode == "both" else (args.mode,)
    lines = [
        render(
            bracket=bracket,
            source=source,
            stage=strengths_from,
            fmt=fmt,
            objective=objective,
            search_probs=search_draws.mean(axis=0),
            report_draws=report_draws,
            modes=modes,
            top=args.top,
            user=user,
        )
    ]
    report_probs = report_draws.mean(axis=0)
    per_draw = report_draws if report_draws.shape[0] > 1 else None
    if named:
        lines += ["", "Named cards"]
        scores = score_picks([p for _, p in named], report_probs, objective, per_draw)
        for (label, pick), score in zip(named, scores, strict=True):
            rule = "" if pick.consistent else "   (not bracket-consistent)"
            lines += _score_lines(label[:4], score, bracket)
            if rule:
                lines[-1] += rule
    if fit is not None:
        lines += ["", *_market_lines(fit, report_probs, fmt)]
    if args.freeze:
        assert fit is not None
        top = best_picks(
            "consistent", search_draws.mean(axis=0), report_probs, objective, None, args.top
        )
        cards = [
            PlayoffCard(f"Optimizer #{i}", "optimizer", s.pick) for i, s in enumerate(top, start=1)
        ]
        cards += [PlayoffCard(label, args.card_source, pick) for label, pick in named]
        try:
            notes = freeze_playoffs(
                Path(args.root),
                args.freeze,
                odds_path=Path(args.odds),
                fit=fit,
                fmt=fmt,
                objective=objective,
                note=args.note,
                cards=cards,
            )
        except (OSError, ValueError) as exc:
            print("\n".join(lines))
            print(f"pickem-playoffs: error: {exc}", file=sys.stderr)
            return 2
        lines += ["", *notes]
    print("\n".join(lines))
    return 0


def _market_lines(
    fit: PlayoffFit, report_probs: NDArray[np.float64], fmt: PlayoffFormat
) -> list[str]:
    odds = team_odds(report_probs, fmt)
    m = fit.market
    width = max(len(t) for t in fit.teams)
    over = ", ".join(f"{k} {100 * v:.1f}%" for k, v in m.overround.items())
    rms = ", ".join(f"{k} {v:.2f}" for k, v in fit.residual_rms.items())
    lines = [
        f"Odds fit: margins removed (power); overround {over}",
        f"Residual RMS in market SDs: {rms}; VRS slope {fit.vrs_slope:.2f} logit per 100 points",
        "Model (with strength uncertainty) vs margin-free book",
        f"Seed  {'Team':<{width}}  Strength  P(win QF) mdl/book  P(reach final) mdl/book  "
        "P(win Major) mdl/book",
    ]
    for i, team in enumerate(fit.teams):
        lines.append(
            f"{i + 1:>4}  {team:<{width}}  {fit.strengths[i]:+.2f}    "
            f"{_pct(odds.win_qf[i]):>6} / {_pct(m.qf[i]):>6}     "
            f"{_pct(odds.reach_final[i]):>6} / {_pct(m.reach_final[i]):>6}         "
            f"{_pct(odds.champion[i]):>6} / {_pct(m.champion[i]):>6}"
        )
    return lines


def _pct(p: float) -> str:
    return f"{100 * p:.1f}%"


def _pick_line(pick: PlayoffPick, teams: Sequence[str]) -> str:
    d = pick.describe(teams)
    return f"QF: {', '.join(d['QF'])} | SF: {', '.join(d['SF'])} | GF: {d['GF'][0]}"


def _score_lines(label: str, score: PickScore, teams: Sequence[str]) -> list[str]:
    error = f" +/- {100 * score.se:.2f}" if score.se else ""
    qf, sf, gf = score.p_challenges
    return [
        f"{label:<4}P(objective) {_pct(score.p_objective)}{error}   challenges: QF {_pct(qf)}, "
        f"SF {_pct(sf)}, GF {_pct(gf)}   E[QF correct] {score.expected_qf:.2f}   "
        f"E[SF correct] {score.expected_sf:.2f}",
        f"     {_pick_line(score.pick, teams)}",
    ]


def render(
    *,
    bracket: Sequence[str],
    source: str,
    stage: str,
    fmt: PlayoffFormat,
    objective: Objective,
    search_probs: NDArray[np.float64],
    report_draws: NDArray[np.float64],
    modes: Sequence[Mode],
    top: int,
    user: PlayoffPick | None,
) -> str:
    draws = report_draws.shape[0]
    report_probs = report_draws.mean(axis=0)
    per_draw = report_draws if draws > 1 else None
    probabilities = (
        f"strengths from {stage} with uncertainty: best picks chosen on {draws:,} "
        f"strength draws, reported on {draws:,} independent ones"
        if draws > 1
        else f"fixed probabilities from {stage} (exact, no sampling)"
    )
    lines = [
        f"Playoffs: seeded from {source}",
        f"Format: {fmt.description}",
        f"Probabilities: {probabilities}",
        f"Objective: {objective.describe()}",
        "",
        "Bracket",
    ]
    for half, matches in (("A", (0, 1)), ("B", (2, 3))):
        pairs = "   |   ".join(
            f"({a}) {bracket[a - 1]} v ({b}) {bracket[b - 1]}"
            for a, b in (QF_SEEDS[k] for k in matches)
        )
        lines.append(f"  Half {half}: {pairs}")

    odds = team_odds(report_probs, fmt)
    width = max(len(t) for t in bracket)
    third = "P(3rd)" if fmt.third_place else "P(SF loss)"
    lines += [
        "",
        f"Seed  {'Team':<{width}}  P(win QF)  P(reach GF)  P(champion)  {third}",
    ]
    for i, team in enumerate(bracket):
        lines.append(
            f"{i + 1:>4}  {team:<{width}}  {_pct(odds.win_qf[i]):>9}  "
            f"{_pct(odds.reach_final[i]):>11}  {_pct(odds.champion[i]):>11}  "
            f"{_pct(odds.third[i]):>6}"
        )

    best: dict[Mode, PickScore] = {}
    for mode in modes:
        count = len(picks_for(mode))
        label = "bracket-consistent" if mode == "consistent" else "independent per-round"
        scores = best_picks(mode, search_probs, report_probs, objective, per_draw, top)
        best[mode] = scores[0]
        lines += ["", f"Best {label} picks (top {len(scores)} of {count:,})"]
        for i, score in enumerate(scores, start=1):
            lines += _score_lines(f"#{i}", score, bracket)
        favourite = favourites_pick(mode, search_probs)
        (fav_score,) = score_picks([favourite], report_probs, objective, per_draw)
        lines += [f"Favourites ({label}): each slot's most likely winner"]
        lines += _score_lines("", fav_score, bracket)

    if len(best) == 2:
        gap = best["independent"].p_objective - best["consistent"].p_objective
        lines += [
            "",
            f"Independent rules would add {100 * gap:+.1f} points of P(objective) to the best "
            "card.",
        ]

    if user is not None:
        valid = "valid under both rules" if user.consistent else "valid only with independent picks"
        (score,) = score_picks([user], report_probs, objective, per_draw)
        lines += ["", f"Your picks ({valid})"]
        lines += _score_lines("", score, bracket)
        for mode in modes:
            if mode == "consistent" and not user.consistent:
                continue
            ranked = rank(score_picks(picks_for(mode), report_probs, objective))
            position = next(i for i, s in enumerate(ranked, start=1) if s.pick == user)
            lines.append(f"     ranks #{position} of {len(ranked):,} {mode} picks")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
