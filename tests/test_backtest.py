from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pickem.backtest import (
    STAGES,
    bootstrap_gain,
    main,
    playoff_matches,
    scores,
    swiss_matches,
    vrs_probability,
)

ROOT = Path(__file__).resolve().parents[1]


def test_scores_on_known_values() -> None:
    y = np.array([True, False])
    log_loss, brier, acc = scores(np.array([0.5, 0.5]), y)
    assert log_loss == pytest.approx(np.log(2)) and brier == pytest.approx(0.25) and acc == 0.5
    _, brier, acc = scores(np.array([0.9, 0.2]), y)
    assert brier == pytest.approx((0.01 + 0.04) / 2) and acc == 1.0


def test_bootstrap_gain_is_zero_against_itself() -> None:
    p = np.array([0.6, 0.3, 0.8])
    assert bootstrap_gain(p, p, np.array([True, False, True])) == (0.0, 0.0, 0.0)


def test_swiss_replay_has_the_right_formats() -> None:
    matches, replay, vrs, _ = swiss_matches(ROOT, *STAGES[0])
    assert len(matches) == 33 and len(vrs) == 16
    # Rounds 1-2 and the 1-1 group of round 3 are BO1; every match that decides a team is BO3.
    assert Counter((m.group, m.best_of) for m in matches) == {
        ("odds input", 1): 8,
        ("no match odds", 1): 12,
        ("no match odds", 3): 13,
    }
    assert all(m.p_market is not None for m in matches if m.group == "odds input")
    assert sorted(w for w in replay.wins).count(3) == 8


def test_playoffs_use_bo5_final_and_known_upset() -> None:
    matches = playoff_matches(ROOT)
    assert [m.best_of for m in matches] == [3, 3, 3, 3, 3, 3, 5, 3]
    upset = matches[1]  # 1win beat Vitality in the quarterfinal
    assert upset.winner_first and upset.p_model < 0.25


def test_vrs_probability_is_symmetric() -> None:
    a, *_ = swiss_matches(ROOT, *STAGES[1])
    p = vrs_probability(a, 0.4)
    flipped = [type(m)(**{**m.__dict__, "vrs_gap": -m.vrs_gap}) for m in a]
    assert np.allclose(p + vrs_probability(flipped, 0.4), 1.0)


def test_cli_prints_tables(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(ROOT), "--sims", "500"]) == 0
    out = capsys.readouterr().out
    assert "| All | 107 |" in out and "coin flip" in out and "| qualify | 48 |" in out
