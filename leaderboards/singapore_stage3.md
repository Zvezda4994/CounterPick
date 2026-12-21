## Card leaderboard: singapore_stage3

Scored before lock on `snapshots/singapore_stage3.json` (frozen 2026-12-01T21:02:52+00:00, sha256 f657ad23bc10), 100,000 sims with strength uncertainty (spread 1.00), seed 1, code 9d3ec96+dirty. Optimal card: Optimizer #1.

Results from https://liquipedia.net/counterstrike/PGL/2026/Singapore/Stage_3 (added 2026-12-07T21:46:55+00:00).

| # | Card | Source | Approach | Overlap | P(≥5) | P(≥6) | E[correct] | Correct | Cleared |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Book favourites | common method | optimizer pick | 10/10 | 41.8% | 19.0% | 4.21 | 3 | no |
| 2 | Mine (submitted) | me | optimizer pick | 10/10 | 41.8% | 19.0% | 4.21 | 3 | no |
| 3 | Optimizer #1 | optimizer | optimizer pick | 10/10 | 41.8% | 19.0% | 4.21 | 3 | no |
| 4 | Optimizer #2 | optimizer | one surprise 0-3 | 9/10 | 41.2% | 18.5% | 4.19 | 2 | no |
| 5 | Optimizer #3 | optimizer | one surprise 0-3 | 9/10 | 40.8% | 18.0% | 4.19 | 2 | no |
| 6 | V2 | me-variant | one surprise 0-3 | 9/10 | 40.8% | 18.0% | 4.19 | 2 | no |
| 7 | Optimizer #4 | optimizer | one surprise 0-3 | 9/10 | 40.8% | 18.2% | 4.16 | 2 | no |
| 8 | Optimizer #5 | optimizer | chalk | 9/10 | 40.5% | 17.8% | 4.16 | 3 | no |
| 9 | V6 | me-variant | one surprise 0-3 | 9/10 | 39.3% | 17.1% | 4.13 | 2 | no |
| 10 | V3 | me-variant | chalk | 9/10 | 39.0% | 17.0% | 4.10 | 2 | no |
| 11 | V1 | me-variant | one dark horse to 3-0; 3-0 favourite in Advance | 8/10 | 38.0% | 16.7% | 4.12 | 4 | no |
| 12 | V4 | me-variant | chalk | 9/10 | 35.3% | 14.6% | 3.97 | 3 | no |
| 13 | V5 | me-variant | one dark horse to 3-0; one surprise 0-3; 3-0 favourite in Advance | 6/10 | 34.7% | 14.7% | 3.98 | 2 | no |
| 14 | Me A | me | one dark horse to 3-0; one surprise 0-3; contrarian advances; 3-0 favourite in Advance | 5/10 | 27.8% | 10.6% | 3.71 | 3 | no |
| 15 | Seed chalk | seed chalk | seed chalk | 5/10 | 25.7% | 9.9% | 3.61 | 2 | no |
| 16 | Me B | me | one dark horse to 3-0; one surprise 0-3; 3-0 favourite in Advance | 5/10 | 25.5% | 9.5% | 3.62 | 3 | no |

Cards that cleared: 0, average P(≥5) n/a. Cards that didn't: 16, average P(≥5) 37.2%.

Expected clears (sum of P(≥5)): 5.9; actual clears: 0. Brier score of P(≥5): 0.141. With this few cards these are anecdotes, not a test of the model.

### Teams: model vs actual

| Seed | Team | P(3-0) | P(3-1/3-2) | P(0-3) | Actual | Model P(actual record) |
|---|---|---|---|---|---|---|
| 1 | MOUZ | 25.7% | 55.9% | 2.4% | 2-3 | 9.7% |
| 2 | Vitality | 36.9% | 51.9% | 1.2% | 3-1 | 32.7% |
| 3 | FURIA | 29.3% | 53.1% | 2.0% | 3-0 | 29.3% |
| 4 | Aurora | 12.3% | 45.8% | 6.1% | 2-3 | 20.8% |
| 5 | Spirit | 32.8% | 53.7% | 1.5% | 3-2 | 20.5% |
| 6 | BETBOOM | 7.8% | 37.3% | 9.4% | 1-3 | 20.8% |
| 7 | Falcons | 16.0% | 51.7% | 4.2% | 1-3 | 11.3% |
| 8 | Legacy | 2.8% | 23.7% | 19.7% | 2-3 | 25.1% |
| 9 | FUT | 7.2% | 42.5% | 10.7% | 3-0 | 7.2% |
| 10 | G2 | 2.9% | 24.5% | 21.6% | 3-1 | 9.9% |
| 11 | Ninjas in Pyjamas | 2.4% | 20.6% | 24.9% | 3-2 | 12.4% |
| 12 | 1win | 4.0% | 28.6% | 16.6% | 3-1 | 11.7% |
| 13 | Astralis | 2.0% | 19.0% | 27.1% | 0-3 | 27.1% |
| 14 | Nemiga | 3.5% | 24.2% | 19.3% | 1-3 | 28.3% |
| 15 | 100 Thieves | 2.3% | 19.1% | 26.7% | 0-3 | 26.7% |
| 16 | Natus Vincere | 12.0% | 48.3% | 6.7% | 3-2 | 25.7% |

### Cards

#### Book favourites (common method)

**Approach:** optimizer pick. **Overlap with the optimal card:** 10/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Identical to the optimal card.**

**Predicted:** P(≥5) 41.8% ± 0.16, P(≥6) 19.0%, E[correct] 4.21. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 19.8% chance, and 3 or more 87.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 69.0% of replays.
- Round 2: FUT v G2 (FUT won). Reversed, it clears in 51.1% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 82.0% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 98.1% of replays.

#### Mine (submitted) (me)

**Approach:** optimizer pick. **Overlap with the optimal card:** 10/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Identical to the optimal card.**

**Predicted:** P(≥5) 41.8% ± 0.16, P(≥6) 19.0%, E[correct] 4.21. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 19.8% chance, and 3 or more 87.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 69.0% of replays.
- Round 2: FUT v G2 (FUT won). Reversed, it clears in 51.1% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 82.0% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 98.1% of replays.

#### Optimizer #1 (optimizer)

**Approach:** optimizer pick. **Overlap with the optimal card:** 10/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Identical to the optimal card.**

**Predicted:** P(≥5) 41.8% ± 0.16, P(≥6) 19.0%, E[correct] 4.21. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 19.8% chance, and 3 or more 87.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 69.0% of replays.
- Round 2: FUT v G2 (FUT won). Reversed, it clears in 51.1% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 82.0% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 98.1% of replays.

#### Optimizer #2 (optimizer)

**Approach:** one surprise 0-3. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Ninjas in Pyjamas | 24.9% | 3-2 no | 75.1% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +0.6 points of P(≥5):
1. 0-3: Ninjas in Pyjamas → 100 Thieves: +0.6 points

**Predicted:** P(≥5) 41.2% ± 0.16, P(≥6) 18.5%, E[correct] 4.19. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 10.1% chance, and 2 or more 97.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 56.3% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 64.5% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 65.2% of replays.

#### Optimizer #3 (optimizer)

**Approach:** one surprise 0-3. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Ninjas in Pyjamas | 24.9% | 3-2 no | 75.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +1.1 points of P(≥5):
1. 0-3: Ninjas in Pyjamas → Astralis: +1.1 points

**Predicted:** P(≥5) 40.8% ± 0.16, P(≥6) 18.0%, E[correct] 4.19. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 9.7% chance, and 2 or more 97.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 65.2% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 64.5% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 65.2% of replays.

#### V2 (me-variant)

**Approach:** one surprise 0-3. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Ninjas in Pyjamas | 24.9% | 3-2 no | 75.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +1.1 points of P(≥5):
1. 0-3: Ninjas in Pyjamas → Astralis: +1.1 points

**Predicted:** P(≥5) 40.8% ± 0.16, P(≥6) 18.0%, E[correct] 4.19. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 9.7% chance, and 2 or more 97.5%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 65.2% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 64.5% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 65.2% of replays.

#### Optimizer #4 (optimizer)

**Approach:** one surprise 0-3. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | G2 | 21.6% | 3-1 no | 78.4% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +1.1 points of P(≥5):
1. 0-3: G2 → 100 Thieves: +1.1 points

**Predicted:** P(≥5) 40.8% ± 0.16, P(≥6) 18.2%, E[correct] 4.16. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 10.7% chance, and 2 or more 97.2%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 51.7% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 64.5% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 65.2% of replays.

#### Optimizer #5 (optimizer)

**Approach:** chalk. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +1.3 points of P(≥5):
1. Advance: BETBOOM → FUT: +1.3 points

**Predicted:** P(≥5) 40.5% ± 0.16, P(≥6) 17.8%, E[correct] 4.16. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 20.3% chance, and 3 or more 86.8%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 60.5% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 80.3% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 81.3% of replays.
- Round 3: FURIA v 1win (FURIA won). Reversed, it clears in 53.6% of replays.

#### V6 (me-variant)

**Approach:** one surprise 0-3. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Nemiga | 19.3% | 1-3 no | 80.7% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +2.6 points of P(≥5):
1. 0-3: Nemiga → Astralis: +2.6 points

**Predicted:** P(≥5) 39.3% ± 0.15, P(≥6) 17.1%, E[correct] 4.13. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 10.4% chance, and 2 or more 97.2%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 59.5% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 64.5% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 65.2% of replays.

#### V3 (me-variant)

**Approach:** chalk. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +2.8 points of P(≥5):
1. Advance: BETBOOM → Natus Vincere: +2.8 points

**Predicted:** P(≥5) 39.0% ± 0.15, P(≥6) 17.0%, E[correct] 4.10. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 10.9% chance, and 2 or more 96.8%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 56.6% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 81.2% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 87.4% of replays.

#### V1 (me-variant)

**Approach:** one dark horse to 3-0; 3-0 favourite in Advance. **Overlap with the optimal card:** 8/10 identical, plus 2 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | MOUZ | 25.7% | 2-3 no | 74.3% |
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Spirit | 53.7% | 3-2 yes | 53.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | Natus Vincere | 48.3% | 3-2 yes | 48.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +3.8 points of P(≥5):
1. 3-0: MOUZ → Spirit (Spirit leaves Advance, MOUZ takes its place): +3.8 points

**Predicted:** P(≥5) 38.0% ± 0.15, P(≥6) 16.7%, E[correct] 4.12. **Actual:** 4 correct, did not clear. The model gave exactly 4 correct a 27.2% chance, and 4 or more 65.2%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 57.5% of replays.
- Round 2: FUT v G2 (FUT won). Reversed, it clears in 58.0% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 51.7% of replays.
- Round 3: FURIA v 1win (FURIA won). Reversed, it clears in 61.7% of replays.

#### V4 (me-variant)

**Approach:** chalk. **Overlap with the optimal card:** 9/10 identical.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 3-0 | Spirit | 32.8% | 3-2 no | 67.2% |
| 0-3 | Astralis | 27.1% | 0-3 yes | 27.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | MOUZ | 55.9% | 2-3 no | 44.1% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | G2 | 24.5% | 3-1 yes | 24.5% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +6.5 points of P(≥5):
1. Advance: G2 → Natus Vincere: +6.5 points

**Predicted:** P(≥5) 35.3% ± 0.15, P(≥6) 14.6%, E[correct] 3.97. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 22.2% chance, and 3 or more 84.3%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
- Round 1: Vitality v G2 (G2 won). Reversed, it clears in 60.4% of replays.
- Round 2: Spirit v Nemiga (Spirit won). Reversed, it clears in 50.3% of replays.
- Round 2: FURIA v Natus Vincere (FURIA won). Reversed, it clears in 88.2% of replays.
- Round 3: FUT v Spirit (FUT won). Reversed, it clears in 100.0% of replays.
- Round 3: FURIA v 1win (FURIA won). Reversed, it clears in 64.3% of replays.

#### V5 (me-variant)

**Approach:** one dark horse to 3-0; one surprise 0-3; 3-0 favourite in Advance. **Overlap with the optimal card:** 6/10 identical, plus 2 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | MOUZ | 25.7% | 2-3 no | 74.3% |
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 0-3 | Ninjas in Pyjamas | 24.9% | 3-2 no | 75.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Spirit | 53.7% | 3-2 yes | 53.7% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +7.1 points of P(≥5):
1. 3-0: MOUZ → Spirit (Spirit leaves Advance, MOUZ takes its place): +3.4 points
2. Advance: BETBOOM → Natus Vincere: +2.7 points
3. 0-3: Ninjas in Pyjamas → Astralis: +1.1 points

**Predicted:** P(≥5) 34.7% ± 0.15, P(≥6) 14.7%, E[correct] 3.98. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 11.8% chance, and 2 or more 96.8%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
None: no single result would have changed whether this card cleared.

#### Me A (me)

**Approach:** one dark horse to 3-0; one surprise 0-3; contrarian advances; 3-0 favourite in Advance. **Overlap with the optimal card:** 5/10 identical, plus 2 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | MOUZ | 25.7% | 2-3 no | 74.3% |
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 0-3 | Nemiga | 19.3% | 1-3 no | 80.7% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Spirit | 53.7% | 3-2 yes | 53.7% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | FUT | 42.5% | 3-0 no | 57.5% |
| Advance | G2 | 24.5% | 3-1 yes | 24.5% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +14.0 points of P(≥5):
1. Advance: G2 → Natus Vincere: +6.1 points
2. 3-0: MOUZ → Spirit (Spirit leaves Advance, MOUZ takes its place): +3.1 points
3. 0-3: Nemiga → Astralis: +2.4 points
4. Advance: BETBOOM → Aurora: +2.3 points

**Predicted:** P(≥5) 27.8% ± 0.14, P(≥6) 10.6%, E[correct] 3.71. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 25.9% chance, and 3 or more 80.4%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
None: no single result would have changed whether this card cleared.

#### Seed chalk (seed chalk)

**Approach:** seed chalk. **Overlap with the optimal card:** 5/10 identical, plus 3 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | MOUZ | 25.7% | 2-3 no | 74.3% |
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| 0-3 | Natus Vincere | 6.7% | 3-2 no | 93.3% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Spirit | 53.7% | 3-2 yes | 53.7% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | Legacy | 23.7% | 2-3 no | 76.3% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +16.1 points of P(≥5):
1. Advance: Legacy → Natus Vincere (Natus Vincere leaves 0-3, Legacy takes its place): +9.3 points
2. 3-0: MOUZ → Spirit (Spirit leaves Advance, MOUZ takes its place): +2.9 points
3. 0-3: Legacy → Astralis: +2.6 points
4. Advance: BETBOOM → FUT: +1.3 points

**Predicted:** P(≥5) 25.7% ± 0.14, P(≥6) 9.9%, E[correct] 3.61. **Actual:** 2 correct, did not clear. The model gave exactly 2 correct a 16.7% chance, and 2 or more 94.1%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
None: no single result would have changed whether this card cleared.

#### Me B (me)

**Approach:** one dark horse to 3-0; one surprise 0-3; 3-0 favourite in Advance. **Overlap with the optimal card:** 5/10 identical, plus 3 team(s) in a different slot.

| Slot | Team | P(correct) | Result | Model P(that result) |
|---|---|---|---|---|
| 3-0 | MOUZ | 25.7% | 2-3 no | 74.3% |
| 3-0 | Vitality | 36.9% | 3-1 no | 63.1% |
| 0-3 | 100 Thieves | 26.7% | 0-3 yes | 26.7% |
| 0-3 | Natus Vincere | 6.7% | 3-2 no | 93.3% |
| Advance | FURIA | 53.1% | 3-0 no | 46.9% |
| Advance | Aurora | 45.8% | 2-3 no | 54.2% |
| Advance | Spirit | 53.7% | 3-2 yes | 53.7% |
| Advance | BETBOOM | 37.3% | 1-3 no | 62.7% |
| Advance | Falcons | 51.7% | 1-3 no | 48.3% |
| Advance | G2 | 24.5% | 3-1 yes | 24.5% |

**Differences from the optimal card**, fixed one at a time. Each step makes the change that leaves the best card at that point; because picks interact, a later step can gain more than an earlier one. The gains add up to the full gap of +16.3 points of P(≥5):
1. Advance: G2 → Natus Vincere (Natus Vincere leaves 0-3, G2 takes its place): +10.3 points
2. 3-0: MOUZ → Spirit (Spirit leaves Advance, MOUZ takes its place): +2.9 points
3. 0-3: G2 → Astralis: +1.8 points
4. Advance: BETBOOM → FUT: +1.3 points

**Predicted:** P(≥5) 25.5% ± 0.14, P(≥6) 9.5%, E[correct] 3.62. **Actual:** 3 correct, did not clear. The model gave exactly 3 correct a 26.6% chance, and 3 or more 78.3%.

**Swing matches** (each real result reversed on its own; teams that really met keep their real result, new pairings use the model):
None: no single result would have changed whether this card cleared.
