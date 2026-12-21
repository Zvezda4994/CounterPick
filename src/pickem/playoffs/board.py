"""Playoff snapshot and card file, the playoff counterpart of ``pickem-cards freeze``.

``snapshots/NAME.json`` holds the bracket, format, objective, the odds fit (strengths and
covariance) and a provenance note; ``snapshots/NAME_odds.csv`` is the odds sheet it was fitted
from. A snapshot is never replaced. ``cards/NAME.csv`` lists playoff cards, one per row::

    name,source,link,qf_1,qf_2,qf_3,qf_4,sf_1,sf_2,gf

with QF picks in bracket order (QF 1-4) and SF picks for half A then half B.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pickem.optimizer.leaderboard import code_commit, sha256
from pickem.playoffs.bracket import PlayoffFormat
from pickem.playoffs.odds import PlayoffFit
from pickem.playoffs.picks import Objective, PlayoffPick

CARD_COLUMNS = ("name", "source", "link", "qf_1", "qf_2", "qf_3", "qf_4", "sf_1", "sf_2", "gf")


@dataclass(frozen=True)
class PlayoffCard:
    name: str
    source: str
    pick: PlayoffPick


def append_cards(path: Path, cards: Sequence[PlayoffCard], teams: Sequence[str]) -> None:
    taken: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            taken = {row["name"].casefold() for row in csv.DictReader(handle)}
    clash = [c.name for c in cards if c.name.casefold() in taken]
    if clash or len({c.name.casefold() for c in cards}) != len(cards):
        raise ValueError(f"{path}: card name(s) already used: {', '.join(clash) or 'duplicate'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if new:
            writer.writerow(CARD_COLUMNS)
        for c in cards:
            p = c.pick
            writer.writerow([c.name, c.source, "", *(teams[t] for t in (*p.qf, *p.sf, p.gf))])


def freeze_playoffs(
    root: Path,
    name: str,
    *,
    odds_path: Path,
    fit: PlayoffFit,
    fmt: PlayoffFormat,
    objective: Objective,
    note: str,
    cards: Sequence[PlayoffCard],
) -> list[str]:
    snapshot = root / "snapshots" / f"{name}.json"
    odds_copy = root / "snapshots" / f"{name}_odds.csv"
    for path in (snapshot, odds_copy):
        if path.exists():
            raise FileExistsError(f"{path} already exists; a snapshot is never replaced")
    data = {
        "name": name,
        "bracket": list(fit.teams),
        "format": fmt.name,
        "objective": {
            "min_qf": objective.min_qf,
            "min_sf": objective.min_sf,
            "min_gf": objective.min_gf,
            "min_challenges": objective.min_challenges,
        },
        "fit": fit.report(),
        "provenance": note,
        "frozen": {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "odds": odds_copy.relative_to(root).as_posix(),
            "odds_sha256": sha256(odds_path),
            "code_commit": code_commit(),
        },
    }
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(odds_path, odds_copy)
    cards_path = root / "cards" / f"{name}.csv"
    append_cards(cards_path, cards, fit.teams)
    return [
        f"froze the playoff fit -> {snapshot.relative_to(root).as_posix()}",
        f"copied {odds_path} -> {odds_copy.relative_to(root).as_posix()}",
        f"added {len(cards)} card(s) to {cards_path.relative_to(root).as_posix()}",
    ]
