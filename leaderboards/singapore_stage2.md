## Card leaderboard: singapore_stage2

Scored before lock on `snapshots/singapore_stage2.json` (frozen 2026-11-28T02:20:21+00:00, sha256 8f8a3d01d95a), 100,000 sims with strength uncertainty (spread 1.00), seed 1, code cdd8ea4. Optimal card: Optimizer #1.

Results from https://liquipedia.net/counterstrike/PGL/2026/Singapore/Stage_2 (added 2026-12-01T21:01:04+00:00).

| # | Card | Source | Approach | Overlap | P(≥5) | P(≥6) | E[correct] | Correct | Cleared |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Mine (submitted) | me | optimizer pick | 10/10 | 41.0% | 18.1% | 4.19 | 6 | yes |
| 2 | Optimizer #1 | optimizer | optimizer pick | 10/10 | 41.0% | 18.1% | 4.19 | 6 | yes |
| 3 | Seed chalk | seed chalk | seed chalk | 5/10 | 25.8% | 9.1% | 3.64 | 5 | yes |

Cards that cleared: 3, average P(≥5) 36.0%. Cards that didn't: 0, average P(≥5) n/a.

Expected clears (sum of P(≥5)): 1.1; actual clears: 3. Brier score of P(≥5): 0.415. With this few cards these are anecdotes, not a test of the model.

### Teams: model vs actual

| Seed | Team | P(3-0) | P(3-1/3-2) | P(0-3) | Actual | Model P(actual record) |
|---|---|---|---|---|---|---|
| 1 | FUT | 33.3% | 49.9% | 1.8% | 3-0 | 33.3% |
| 2 | Nemiga | 19.2% | 50.4% | 4.6% | 3-2 | 23.9% |
| 3 | G2 | 16.3% | 47.6% | 5.6% | 3-0 | 16.3% |
| 4 | 1win | 12.3% | 42.1% | 7.5% | 3-1 | 20.5% |
| 5 | Natus Vincere | 35.1% | 54.4% | 1.4% | 3-2 | 20.4% |
| 6 | Astralis | 6.9% | 28.1% | 12.5% | 3-1 | 12.9% |
| 7 | The MongolZ | 17.9% | 46.3% | 4.9% | 2-3 | 18.1% |
| 8 | MIBR | 9.8% | 41.0% | 9.0% | 2-3 | 21.9% |
| 9 | FlyQuest | 2.4% | 16.6% | 27.6% | 2-3 | 22.2% |
| 10 | Ninjas in Pyjamas | 11.1% | 45.5% | 8.5% | 3-1 | 21.7% |
| 11 | Liquid | 8.2% | 37.9% | 11.8% | 1-3 | 20.3% |
| 12 | Eternal Fire | 6.2% | 31.1% | 15.1% | 1-3 | 23.8% |
| 13 | PARIVISION | 10.8% | 50.8% | 8.1% | 1-3 | 14.3% |
| 14 | Imperial | 1.8% | 11.6% | 30.1% | 0-3 | 30.1% |
| 15 | Lynn Vision | 1.3% | 9.4% | 38.2% | 0-3 | 38.2% |
| 16 | 100 Thieves | 7.5% | 37.1% | 13.3% | 3-2 | 20.9% |

### Cards

#### Mine (submitted) (me)

**Approach:** optimizer pick. **Overlap with the optimal card:** 10/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | FUT | 33.3% | 3-0 yes | 33.3% |
| 3-0 | Natus Vincere | 35.1% | 3-2 no | 64.9% |
| 0-3 | Imperial | 30.1% | 0-3 yes | 30.1% |
| 0-3 | Lynn Vision | 38.2% | 0-3 yes | 38.2% |
| Advance | Nemiga | 50.4% | 3-2 yes | 50.4% |
| Advance | G2 | 47.6% | 3-0 no | 52.4% |
| Advance | 1win | 42.1% | 3-1 yes | 42.1% |
| Advance | The MongolZ | 46.3% | 2-3 no | 53.7% |
| Advance | Ninjas in Pyjamas | 45.5% | 3-1 yes | 45.5% |
| Advance | PARIVISION | 50.8% | 1-3 no | 49.2% |

**Identical to the optimal card.**

**Predicted:** P(≥5) 41.0% ± 0.16, P(≥6) 18.1%, E[correct] 4.19. **Actual:** 6 correct, cleared. The model gave exactly 6 correct a 12.4% chance, and 6 or more 18.1%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: FUT v FlyQuest (FUT won). Reversed, it clears in only 47.7% of replays.
- Round 1: The MongolZ v Lynn Vision (The MongolZ won). Reversed, it clears in only 43.9% of replays.
- Round 1: MIBR v 100 Thieves (100 Thieves won). Reversed, it clears in only 45.1% of replays.
- Round 2: Nemiga v Lynn Vision (Nemiga won). Reversed, it clears in only 45.2% of replays.

#### Optimizer #1 (optimizer)

**Approach:** optimizer pick. **Overlap with the optimal card:** 10/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | FUT | 33.3% | 3-0 yes | 33.3% |
| 3-0 | Natus Vincere | 35.1% | 3-2 no | 64.9% |
| 0-3 | Imperial | 30.1% | 0-3 yes | 30.1% |
| 0-3 | Lynn Vision | 38.2% | 0-3 yes | 38.2% |
| Advance | Nemiga | 50.4% | 3-2 yes | 50.4% |
| Advance | G2 | 47.6% | 3-0 no | 52.4% |
| Advance | 1win | 42.1% | 3-1 yes | 42.1% |
| Advance | The MongolZ | 46.3% | 2-3 no | 53.7% |
| Advance | Ninjas in Pyjamas | 45.5% | 3-1 yes | 45.5% |
| Advance | PARIVISION | 50.8% | 1-3 no | 49.2% |

**Identical to the optimal card.**

**Predicted:** P(≥5) 41.0% ± 0.16, P(≥6) 18.1%, E[correct] 4.19. **Actual:** 6 correct, cleared. The model gave exactly 6 correct a 12.4% chance, and 6 or more 18.1%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: FUT v FlyQuest (FUT won). Reversed, it clears in only 47.7% of replays.
- Round 1: The MongolZ v Lynn Vision (The MongolZ won). Reversed, it clears in only 43.9% of replays.
- Round 1: MIBR v 100 Thieves (100 Thieves won). Reversed, it clears in only 45.1% of replays.
- Round 2: Nemiga v Lynn Vision (Nemiga won). Reversed, it clears in only 45.2% of replays.

#### Seed chalk (seed chalk)

**Approach:** seed chalk. **Overlap with the optimal card:** 5/10 identical, plus 2 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | FUT | 33.3% | 3-0 yes | 33.3% |
| 3-0 | Nemiga | 19.2% | 3-2 no | 80.8% |
| 0-3 | Lynn Vision | 38.2% | 0-3 yes | 38.2% |
| 0-3 | 100 Thieves | 13.3% | 3-2 no | 86.7% |
| Advance | G2 | 47.6% | 3-0 no | 52.4% |
| Advance | 1win | 42.1% | 3-1 yes | 42.1% |
| Advance | Natus Vincere | 54.4% | 3-2 yes | 54.4% |
| Advance | Astralis | 28.1% | 3-1 yes | 28.1% |
| Advance | The MongolZ | 46.3% | 2-3 no | 53.7% |
| Advance | MIBR | 41.0% | 2-3 no | 59.0% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +15.2 points of P(≥5):
1. Advance: Astralis → PARIVISION: +5.7 points
2. 0-3: 100 Thieves → Imperial: +4.8 points
3. 3-0: Nemiga → Natus Vincere (Natus Vincere leaves Advance, Nemiga takes its place): +3.2 points
4. Advance: MIBR → Ninjas in Pyjamas: +1.6 points

**Predicted:** P(≥5) 25.8% ± 0.14, P(≥6) 9.1%, E[correct] 3.64. **Actual:** 5 correct, cleared. The model gave exactly 5 correct a 16.7% chance, and 5 or more 25.8%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: FUT v FlyQuest (FUT won). Reversed, it clears in only 9.7% of replays.
- Round 1: The MongolZ v Lynn Vision (The MongolZ won). Reversed, it clears in only 18.6% of replays.
- Round 1: Nemiga v Ninjas in Pyjamas (Ninjas in Pyjamas won). Reversed, it clears in only 45.5% of replays.
- Round 1: Astralis v Imperial (Astralis won). Reversed, it clears in only 36.5% of replays.
- Round 1: 1win v Eternal Fire (1win won). Reversed, it clears in only 48.3% of replays.
- Round 1: Natus Vincere v PARIVISION (Natus Vincere won). Reversed, it clears in only 47.6% of replays.
- Round 1: MIBR v 100 Thieves (100 Thieves won). Reversed, it clears in only 47.0% of replays.
- Round 2: FUT v 100 Thieves (FUT won). Reversed, it clears in only 21.7% of replays.
- Round 2: Natus Vincere v Astralis (Astralis won). Reversed, it clears in only 39.1% of replays.
- Round 2: FlyQuest v PARIVISION (FlyQuest won). Reversed, it clears in only 45.5% of replays.
- Round 3: FUT v Astralis (FUT won). Reversed, it clears in only 8.6% of replays.
- Round 3: Eternal Fire v Lynn Vision (Eternal Fire won). Reversed, it clears in only 36.5% of replays.
