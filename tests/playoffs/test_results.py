from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pickem.playoffs.bracket import N_MATCHES, outcome_table
from pickem.playoffs.cli import main as playoffs_main
from pickem.playoffs.results import bracket_outcome, liquipedia_matches, main

from .test_odds import write_sheet

TEAMS = [f"P{i}" for i in range(1, 9)]


def matches_for(o: int, teams: list[str]) -> list[tuple[str, str, str]]:
    t = outcome_table()
    return [
        (teams[t.first[o, k]], teams[t.second[o, k]], teams[t.winner[o, k]])
        for k in range(N_MATCHES)
    ]


@pytest.mark.parametrize("o", [0, 37, 128, 255])
def test_bracket_outcome_round_trips(o: int) -> None:
    rows = matches_for(o, TEAMS)
    assert bracket_outcome(rows[::-1], TEAMS) == o
    swapped = [(b, a, w) for a, b, w in rows]
    assert bracket_outcome(swapped, TEAMS) == o


def test_bracket_outcome_rejects_bad_results() -> None:
    rows = matches_for(5, TEAMS)
    with pytest.raises(ValueError, match="results given"):
        bracket_outcome(rows[:-1], TEAMS)
    a, b, w = rows[0]  # flip a QF winner but keep the later rounds: the loser plays on
    with pytest.raises(ValueError, match="one bracket"):
        bracket_outcome([(a, b, b if w == a else a), *rows[1:]], TEAMS)


def test_liquipedia_matches_reads_scores_and_aliases() -> None:
    page = """
|R1M1={{Match
	|opponent1={{TeamOpponent|p1}}|opponent2={{TeamOpponent|eighth}}
	|map1={{Map|map=A|finished=true|t1t=7|t1ct=6|t2t=5|t2ct=6}}
	|map2={{Map|map=B|finished=true|t1t=3|t1ct=2|t2t=6|t2ct=7}}
	|map3={{Map|map=C|finished=true|t1t=8|t1ct=5|t2t=2|t2ct=3}}
	}}
|RxMTP={{Match
	|opponent1={{TeamOpponent|p2}}|opponent2={{TeamOpponent|p3}}
	|map1={{Map|map=A|finished=true|t1t=1|t1ct=2|t2t=6|t2ct=7}}
	|map2={{Map|map=B|finished=true|t1t=3|t1ct=2|t2t=6|t2ct=7}}
	}}
"""
    got = liquipedia_matches(page, TEAMS, {"eighth": "P8"})
    assert got == [("P1", "P8", "P1"), ("P2", "P3", "P3")]
    with pytest.raises(ValueError, match="--alias eighth"):
        liquipedia_matches(page, TEAMS, {})


def test_results_scores_frozen_cards(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sheet = write_sheet(tmp_path / "o.csv")
    freeze = [
        "--odds", str(sheet), "--draws", "200", "--min-challenges", "2", "--top", "2",
        "--card", "A=qf: P1, P4, P2, P3; sf: P1, P2; gf: P1",
        "--freeze", "t_playoffs", "--root", str(tmp_path), "--note", "test",
    ]  # fmt: skip
    assert playoffs_main(freeze) == 0
    snap = json.loads((tmp_path / "snapshots" / "t_playoffs.json").read_text("utf-8"))
    bracket = snap["bracket"]
    t = outcome_table()
    a = [bracket.index(x) for x in ("P1", "P4", "P2", "P3")]
    target = next(
        o
        for o in range(256)
        if set(t.qf_winners[o]) == set(a)
        and bracket[t.champion[o]] == "P1"
        and {bracket[x] for x in t.sf_winners[o]} == {"P1", "P2"}
    )
    results = tmp_path / "r.csv"
    with results.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["team1", "team2", "winner"])
        w.writerows(matches_for(target, bracket))
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- leaderboard:t_playoffs -->\nold\n<!-- /leaderboard:t_playoffs -->\n")
    args = ["--name", "t_playoffs", "--results", str(results), "--root", str(tmp_path)]
    assert main([*args, "--readme", str(readme)]) == 0
    out = capsys.readouterr().out
    assert "champion P1" in out and "old" not in readme.read_text()
    board = json.loads((tmp_path / "leaderboards" / "t_playoffs.json").read_text("utf-8"))
    card_a = next(c for c in board["cards"] if c["name"] == "A")
    assert (card_a["qf_correct"], card_a["sf_correct"], card_a["gf_correct"]) == (4, 2, True)
    assert card_a["met"] and card_a["challenges"] == [True, True, True]
    assert 0 < card_a["p_objective"] < 1
    assert (tmp_path / "leaderboards" / "t_playoffs.md").exists()
