import csv
from pathlib import Path

import numpy as np
import pytest

from pickem.playoffs.bracket import FORMATS, QF_SEEDS
from pickem.playoffs.cli import main
from pickem.playoffs.odds import exact_odds, fit_playoffs, load_playoff_sheet

TEAMS = tuple(f"P{i}" for i in range(1, 9))
TRUE = np.array([0.5, 0.3, 0.1, 0.6, -0.4, -0.2, 0.0, -0.9])


def write_sheet(path: Path, strengths: np.ndarray = TRUE, margin: float = 0.05) -> Path:
    win_qf, reach, champ = exact_odds(strengths, FORMATS["singapore"])
    opp = {}
    for a, b in QF_SEEDS:
        opp[a - 1], opp[b - 1] = b - 1, a - 1
    rows = ["seed,team,vrs_points,qf_opponent,qf_odds,reach_final_odds,win_major_odds"]
    for i, t in enumerate(TEAMS):
        # proportional margin on every market
        q, r, w = (1 + margin) * win_qf[i], (1 + margin) * reach[i], (1 + margin) * champ[i]
        rows.append(f"{i + 1},{t},1600,{TEAMS[opp[i]]},{1 / q:.4f},{1 / r:.4f},{1 / w:.4f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(("margin", "tolerance"), [(0.0, 0.03), (0.05, 0.1)])
def test_fit_recovers_strengths(tmp_path: Path, margin: float, tolerance: float) -> None:
    # A 5% proportional margin is removed with the power method, so recovery is looser.
    sheet = load_playoff_sheet(write_sheet(tmp_path / "o.csv", margin=margin))
    fit = fit_playoffs(sheet, FORMATS["singapore"])
    assert np.abs(fit.strengths - TRUE).max() < tolerance
    assert np.abs(fit.model_champion - fit.market.champion).max() < 0.02 + margin
    assert np.all(np.diag(fit.covariance) > 0)


def test_sheet_checks_the_quarterfinal_pairs(tmp_path: Path) -> None:
    path = write_sheet(tmp_path / "o.csv")
    text = path.read_text(encoding="utf-8").replace("1,P1,1600,P8", "1,P1,1600,P5")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="should play seed 8"):
        load_playoff_sheet(path)


def test_freeze_writes_snapshot_and_cards_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = write_sheet(tmp_path / "o.csv")
    args = [
        "--odds", str(sheet), "--draws", "200", "--min-challenges", "2", "--top", "3",
        "--card", "A=qf: P1, P4, P2, P3; sf: P1, P2; gf: P1",
        "--freeze", "test_playoffs", "--root", str(tmp_path), "--note", "captured now",
    ]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "at least 2 of" in out and "Named cards" in out and "mdl/book" in out
    snap = tmp_path / "snapshots" / "test_playoffs.json"
    assert snap.exists() and (tmp_path / "snapshots" / "test_playoffs_odds.csv").exists()
    assert '"provenance": "captured now"' in snap.read_text(encoding="utf-8")
    rows = list(csv.DictReader((tmp_path / "cards" / "test_playoffs.csv").open()))
    assert [r["name"] for r in rows] == ["Optimizer #1", "Optimizer #2", "Optimizer #3", "A"]
    assert rows[-1]["source"] == "me-variant" and rows[-1]["gf"] == "P1"
    assert main(args) == 2
    assert "never replaced" in capsys.readouterr().err
