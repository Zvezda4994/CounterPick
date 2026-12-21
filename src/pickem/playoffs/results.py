"""pickem-playoff-results: score the frozen playoff cards against the real bracket.

    pickem-playoff-results --name singapore_playoffs --liquipedia PGL/2026/Singapore/Playoffs
    pickem-playoff-results --name singapore_playoffs --results bracket.csv [--readme README.md]

Reads ``snapshots/NAME.json`` (from ``pickem-playoffs --freeze``) and ``cards/NAME.csv``. The
results are the 8 matches (4 QF, 2 SF, final, third place) as (team1, team2, winner), from
Liquipedia's bracket (winners from the map scores, as for the Swiss pages) or a CSV with columns
``team1,team2,winner``. They are matched to the frozen bracket by team pair and must form one
consistent bracket. Each card gets its correct picks per round, the challenges it passed, whether
it met the frozen objective, and the pre-lock chance of that, recomputed from the frozen fit
(20,000 strength draws, seed 1). Writes ``leaderboards/NAME.json`` and ``leaderboards/NAME.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pickem.data.liquipedia import _winner_side, fetch_wikitext, page_url
from pickem.optimizer.compare import resolve_team
from pickem.playoffs.bracket import (
    FORMATS,
    N_MATCHES,
    THIRD,
    MatchProbabilities,
    outcome_probabilities,
    outcome_table,
    team_odds,
)
from pickem.playoffs.picks import Objective, PlayoffPick, challenges, correct_counts, hits
from pickem.probs.strength import StrengthModel, bo1_matrix

SCORE_SEED, SCORE_DRAWS = 1, 20_000
DASH = chr(0x2013)


def liquipedia_matches(
    wikitext: str, teams: Sequence[str], aliases: dict[str, str]
) -> list[tuple[str, str, str]]:
    """(team1, team2, winner) for every finished bracket match on the page."""
    out = []
    for chunk in re.split(r"(?=\|R\w+=\{\{Match)", wikitext):
        if not re.match(r"\|R\w+=\{\{Match", chunk):
            continue
        names = re.findall(r"opponent[12]=\{\{TeamOpponent\|([^}|]*)", chunk)
        if len(names) != 2 or not all(n.strip() for n in names):
            raise ValueError("a bracket match on the page has undecided teams")
        side = _winner_side(chunk)
        if side is None:
            raise ValueError(f"{names[0]} v {names[1]} has no result on the page yet")
        resolved = []
        for raw in names:
            name = aliases.get(raw.strip().casefold(), raw.strip())
            try:
                resolved.append(teams[resolve_team(name, teams)])
            except ValueError as exc:
                raise ValueError(f"{exc}; map it with --alias {raw.strip()}=<team>") from exc
        out.append((resolved[0], resolved[1], resolved[side - 1]))
    return out


def csv_matches(path: str | Path, teams: Sequence[str]) -> list[tuple[str, str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    if not rows or {"team1", "team2", "winner"} - set(rows[0]):
        raise ValueError(f"{path}: columns must be team1,team2,winner")
    out = []
    for r in rows:
        a, b, w = (teams[resolve_team(r[c].strip(), teams)] for c in ("team1", "team2", "winner"))
        out.append((a, b, w))
    return out


def bracket_outcome(matches: Sequence[tuple[str, str, str]], bracket: Sequence[str]) -> int:
    """The outcome index (0-255) the results describe; raises if they are not one bracket."""
    index = {t: i for i, t in enumerate(bracket)}
    played: dict[frozenset[int], int] = {}
    for a, b, w in matches:
        pair = frozenset((index[a], index[b]))
        if w not in (a, b) or pair in played or len(pair) != 2:
            raise ValueError(f"bad or repeated result: {a} v {b}, winner {w}")
        played[pair] = index[w]
    if len(played) != N_MATCHES:
        raise ValueError(f"{len(played)} results given; the bracket has {N_MATCHES} matches")
    table = outcome_table()
    for o in range(len(table.winner)):
        games = {
            frozenset((int(table.first[o, k]), int(table.second[o, k]))): int(table.winner[o, k])
            for k in range(N_MATCHES)
        }
        if games == played:
            return o
    raise ValueError("the results do not form one bracket (wrong pairings or missing matches)")


def load_cards(path: Path, bracket: Sequence[str]) -> list[tuple[str, str, PlayoffPick]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    cards = []
    for r in rows:
        ids = [resolve_team(r[c], bracket) for c in ("qf_1", "qf_2", "qf_3", "qf_4")]
        sf = [resolve_team(r[c], bracket) for c in ("sf_1", "sf_2")]
        pick = PlayoffPick(
            (ids[0], ids[1], ids[2], ids[3]), (sf[0], sf[1]), resolve_team(r["gf"], bracket)
        )
        cards.append((r["name"], r["source"], pick))
    return cards


def prelock_probabilities(snapshot: dict[str, Any]) -> np.ndarray:
    """(256,) outcome probabilities from the frozen fit, averaged over strength draws."""
    fit = snapshot["fit"]
    model = StrengthModel(np.array(fit["strengths"]), np.array(fit["covariance"]), spread=1.0)
    rng = np.random.default_rng(SCORE_SEED)
    factor = model.factor()
    strengths = np.stack([model.sample(rng, 1.0, factor) for _ in range(SCORE_DRAWS)])
    probs = MatchProbabilities.from_maps(np.stack([bo1_matrix(s) for s in strengths]))
    result: np.ndarray = outcome_probabilities(probs, FORMATS[snapshot["format"]]).mean(axis=0)
    return result


def score_board(
    snapshot: dict[str, Any],
    cards: Sequence[tuple[str, str, PlayoffPick]],
    outcome: int,
    source: str,
) -> dict[str, Any]:
    bracket = snapshot["bracket"]
    objective = Objective(**snapshot["objective"])
    picks = [p for _, _, p in cards]
    correct = correct_counts(picks)
    met = hits(correct, objective)
    passed = challenges(correct, objective)
    probs = prelock_probabilities(snapshot)
    p_obj = met.astype(float) @ probs
    table = outcome_table()
    odds = team_odds(probs, FORMATS[snapshot["format"]])
    champ = int(table.champion[outcome])
    return {
        "name": snapshot["name"],
        "objective": snapshot["objective"],
        "results": {
            "source": source,
            "added_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "qf_winners": [bracket[t] for t in table.qf_winners[outcome]],
            "sf_winners": [bracket[t] for t in table.sf_winners[outcome]],
            "champion": bracket[champ],
            "third": bracket[int(table.winner[outcome, THIRD])],
            "p_outcome": float(probs[outcome]),
            "p_champion": float(odds.champion[champ]),
        },
        "cards": [
            {
                "name": name,
                "source": src,
                "picks": pick.describe(bracket),
                "p_objective": float(p_obj[i]),
                "qf_correct": int(correct.qf[i, outcome]),
                "sf_correct": int(correct.sf[i, outcome]),
                "gf_correct": bool(correct.gf[i, outcome]),
                "challenges": [bool(c[i, outcome]) for c in passed],
                "met": bool(met[i, outcome]),
            }
            for i, (name, src, pick) in enumerate(cards)
        ],
    }


def render(board: dict[str, Any]) -> list[str]:
    res = board["results"]
    o = board["objective"]
    goal = (
        f"at least {o['min_challenges']} of: >={o['min_qf']} QF, >={o['min_sf']} SF, GF correct"
        if o["min_challenges"] < 3
        else f">={o['min_qf']} QF AND >={o['min_sf']} SF AND GF correct"
    )
    lines = [
        f"Objective: {goal}. Results from {res['source']}: QF {', '.join(res['qf_winners'])}; "
        f"SF {', '.join(res['sf_winners'])}; champion {res['champion']} (pre-lock P "
        f"{100 * res['p_champion']:.1f}%); third {res['third']}.",
        "",
        "| # | Card | Source | Picks (QF / SF / GF) | P(objective) | QF | SF | GF | Challenges "
        "| Met |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    ranked = sorted(board["cards"], key=lambda c: (-c["p_objective"], c["name"].casefold()))
    for rank, c in enumerate(ranked, start=1):
        p = c["picks"]
        picks = f"{', '.join(p['QF'])} / {', '.join(p['SF'])} / {p['GF'][0]}"
        lines.append(
            f"| {rank} | {c['name']} | {c['source']} | {picks} | {100 * c['p_objective']:.1f}% | "
            f"{c['qf_correct']}/4 | {c['sf_correct']}/2 | {'yes' if c['gf_correct'] else 'no'} | "
            f"{sum(c['challenges'])}/3 | {'yes' if c['met'] else 'no'} |"
        )
    met = [c for c in board["cards"] if c["met"]]
    expected = sum(c["p_objective"] for c in board["cards"])
    lines += [
        "",
        f"Cards that met the objective: {len(met)} of {len(board['cards'])} (expected "
        f"{expected:.1f} from the pre-lock P). These cards overlap heavily, so they hit or miss "
        "together.",
    ]
    return lines


def update_readme(readme: Path, name: str, body: Sequence[str]) -> None:
    start, end = f"<!-- leaderboard:{name} -->", f"<!-- /leaderboard:{name} -->"
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"{readme} needs the markers {start} and {end}")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    readme.write_text(before + start + "\n" + "\n".join(body) + "\n" + end + after, "utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickem-playoff-results", description="Score frozen playoff cards against results."
    )
    parser.add_argument("--name", required=True, help="e.g. singapore_playoffs")
    parser.add_argument("--root", default=".", help="folder holding cards/, snapshots/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--liquipedia", metavar="PAGE", help="e.g. PGL/2026/Singapore/Playoffs")
    source.add_argument("--results", help="CSV with team1,team2,winner (8 matches)")
    parser.add_argument("--alias", action="append", default=[], metavar="FROM=TO")
    parser.add_argument("--readme", help="README to update between the leaderboard markers")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root)
    try:
        snapshot = json.loads((root / "snapshots" / f"{args.name}.json").read_text("utf-8"))
        bracket = snapshot["bracket"]
        if args.liquipedia:
            aliases = {
                k.strip().casefold(): v.strip()
                for k, _, v in (a.partition("=") for a in args.alias)
            }
            matches = liquipedia_matches(fetch_wikitext(args.liquipedia), bracket, aliases)
            source = page_url(args.liquipedia)
        else:
            matches = csv_matches(args.results, bracket)
            source = str(args.results)
        outcome = bracket_outcome(matches, bracket)
        cards = load_cards(root / "cards" / f"{args.name}.csv", bracket)
        board = score_board(snapshot, cards, outcome, source)
        out = root / "leaderboards" / f"{args.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(board, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        body = render(board)
        md = root / "leaderboards" / f"{args.name}.md"
        md.write_text(
            f"## Playoff card leaderboard: {args.name}\n\n" + "\n".join(body) + "\n",
            encoding="utf-8",
        )
        if args.readme:
            update_readme(Path(args.readme), args.name, body)
    except (OSError, ValueError, KeyError) as exc:
        print(f"pickem-playoff-results: error: {exc}", file=sys.stderr)
        return 2
    print("\n".join(body))
    return 0


if __name__ == "__main__":
    sys.exit(main())
