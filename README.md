# CounterPick

What's the best way to get a Diamond coin?

A calculator, analyst picks and gut feel have gotten me gold.

CounterPick is a Pick'Em optimizer for CS2 Majors. It turns betting odds into team strengths, simulates each Swiss stage 100,000 times under Valve's rulebook, and picks the card most likely to get at least 5 of 10 right. I built it for the PGL Singapore Major (Nov–Dec 2026).

## The scoring is weirder than it looks

Each Swiss stage card has 10 picks: two teams to go 3-0, two to go 0-3, and six to advance at 3-1 or 3-2. You need 5.

If you put a team in an advance slot and they go 3-0, that's a miss. Only two teams can go 3-0, so when someone you didn't pick does it, you usually lose a 3-0 pick and an advance pick off the same result. And 3-0 odds depend a lot on who you play first. Round 1 is seed k vs seed k+8, so an easy opener counts for almost as much as being good.

The coin also doesn't care whether you got 5 or 8. So CounterPick maximizes P(correct ≥ 5), not expected correct picks. Those usually point to similar cards, but not always the same one.

## How it works

```
odds CSV → strength fit → Swiss simulator → card optimizer → card
```

### Strength fit

Bookmakers already price in form, roster changes and map pools, so I start from their odds instead of building a rating model from scratch. Round-1 odds only tell you how each pair compares, not how the pairs compare to each other, so the fit also uses stage qualify odds and outright winner odds, with Valve's VRS points as a weak prior. It's a joint Bradley-Terry model. The bookmaker margin is removed with the power method (winner odds are only used as each team's share within the stage).

The fit isn't certain about every team, and the simulator knows that. Each batch of sims draws team strengths from the fit's covariance, so the results include "the odds might be off" as well as normal match randomness.

### Swiss simulator

This follows the Major rulebook line by line: round-1 seeding, Buchholz difficulty, the pairing priority table for rounds 4 and 5, rematch avoidance, BO1 vs BO3 depending on stakes. It's vectorized in NumPy and runs 100k stages in about 1.1 seconds.

### Optimizer

There are 10,090,080 legal cards. The search builds one greedily, then does local search with swaps inside a category and exchanges between categories, from several starting cards. Moves are scored in batches with matrix-vector products.

The best card always looks a little better on the sims it was picked from, so the top cards get re-scored on a separate holdout batch. Those are the numbers I report.

## Checking that it's right

I replayed all three Swiss stages of the Austin 2025 Major. Given the real seeds and results, the simulator reproduces every pairing across all 15 rounds, every Buchholz score Valve published, and the seeds each stage handed to the next.

For the optimizer, a separate brute-force script scores all 10,090,080 cards on small test stages. The optimizer's top 5 matches it exactly, tiebreaks included.

The odds fit was checked by generating odds from strengths I chose, adding bookmaker margins (5% on match odds, 8% on qualify odds), and fitting them back. Every strength comes back within 0.05 logit.

There's also a slow, plain version of the Swiss rules that the fast one is compared against on the same random draws. 316 tests in total, with strict mypy and ruff.

## Singapore Stage 1: my card vs the optimizer

| | Mine | Optimizer |
|---|---|---|
| 3-0 | 9z, NiP | PARIVISION, 100 Thieves |
| 0-3 | Lynn Vision, Chinggis Warriors | Lynn Vision, Chinggis Warriors |
| Advance | 100T, PARIVISION, FaZe, HEROIC, M80, Liquid | NiP, HEROIC, FaZe, Liquid, M80, GOSH |
| P(≥5) | 40.1% | 45.3% |
| E[correct] | 4.21 | 4.34 |

Expected correct is about the same. P(≥5) isn't, and nearly all of the difference is the 3-0 picks.

I had 9z going 3-0 because of their recent upsets. They do it in 13% of sims. 100 Thieves open against the weakest team in the stage and do it in 27%. Meanwhile I'd put 100 Thieves and PARIVISION in advance slots, where a 3-0 run would have cost me a pick.

The best card is still only 45%. Stage 1 is mostly BO1 (only matches that decide advancement or elimination are BO3) between teams that are close in level, and there isn't a card that fixes that.

## Results

| Stage | Card P(≥5) | Correct | Cleared |
|---|---|---|---|
| Stage 1 | 45.3% | | |
| Stage 2 | | | |
| Stage 3 | | | |
| Playoffs | | | |

I'll fill this in as the event goes.

## Card leaderboard

Every card I can find (analysts, friends, mine, the optimizer, seed chalk) is scored before lock on a frozen snapshot of the inputs, then checked against what actually happened.

### Singapore Stage 1

<!-- leaderboard:singapore_stage1 -->
| # | Card | Source | Approach | Overlap | P(≥5) | P(≥6) | E[correct] | Correct | Cleared |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Mine (submitted) | me | optimizer pick | 10/10 | 41.6% | 18.7% | 4.21 | 1 | no |
| 2 | Optimizer #1 | optimizer | optimizer pick | 10/10 | 41.6% | 18.7% | 4.21 | 1 | no |
| 3 | timsunmey7143 | community | two dark horses to 3-0; 3-0 favourites in Advance | 5/10 | 37.6% | 15.2% | 4.10 | 4 | no |
| 4 | Seed chalk | seed chalk | seed chalk | 6/10 | 37.1% | 15.7% | 4.10 | 4 | no |
| 5 | YouTube sim | analyst | one dark horse to 3-0; 3-0 favourite in Advance | 7/10 | 36.9% | 15.0% | 4.09 | 4 | no |
| 6 | Friend 1 | friend | two dark horses to 3-0; 3-0 favourite in Advance | 5/10 | 34.9% | 13.7% | 3.98 | 2 | no |

Cards that cleared: 0, average P(≥5) n/a. Cards that didn't: 6, average P(≥5) 38.3%.

Expected clears (sum of P(≥5)): 2.3; actual clears: 0. Brier score of P(≥5): 0.147. With this few cards these are anecdotes, not a test of the model.

Full analysis: [leaderboards/singapore_stage1.md](leaderboards/singapore_stage1.md)
<!-- /leaderboard:singapore_stage1 -->

### Singapore Stage 2

<!-- leaderboard:singapore_stage2 -->
| # | Card | Source | Approach | Overlap | P(≥5) | P(≥6) | E[correct] | Correct | Cleared |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Mine (submitted) | me | optimizer pick | 10/10 | 41.0% | 18.1% | 4.19 | 6 | yes |
| 2 | Optimizer #1 | optimizer | optimizer pick | 10/10 | 41.0% | 18.1% | 4.19 | 6 | yes |
| 3 | Seed chalk | seed chalk | seed chalk | 5/10 | 25.8% | 9.1% | 3.64 | 5 | yes |

Cards that cleared: 3, average P(≥5) 36.0%. Cards that didn't: 0, average P(≥5) n/a.

Expected clears (sum of P(≥5)): 1.1; actual clears: 3. Brier score of P(≥5): 0.415. With this few cards these are anecdotes, not a test of the model.

Full analysis: [leaderboards/singapore_stage2.md](leaderboards/singapore_stage2.md)
<!-- /leaderboard:singapore_stage2 -->

### Singapore Stage 3

<!-- leaderboard:singapore_stage3 -->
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

Full analysis: [leaderboards/singapore_stage3.md](leaderboards/singapore_stage3.md)
<!-- /leaderboard:singapore_stage3 -->

### Singapore playoffs

<!-- leaderboard:singapore_playoffs -->
Objective: at least 2 of: >=2 QF, >=1 SF, GF correct. Results from https://liquipedia.net/counterstrike/PGL/2026/Singapore/Playoffs: QF FURIA, 1win, Natus Vincere, G2; SF FURIA, Natus Vincere; champion FURIA (pre-lock P 18.5%); third G2.

| # | Card | Source | Picks (QF / SF / GF) | P(objective) | QF | SF | GF | Challenges | Met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | B | me-variant | FURIA, Vitality, FUT, G2 / Vitality, FUT / Vitality | 62.4% | 2/4 | 0/2 | no | 1/3 | no |
| 2 | Mine (submitted) | me | FURIA, Vitality, FUT, G2 / Vitality, FUT / Vitality | 62.4% | 2/4 | 0/2 | no | 1/3 | no |
| 3 | Optimizer #1 | optimizer | FURIA, Vitality, FUT, G2 / Vitality, FUT / Vitality | 62.4% | 2/4 | 0/2 | no | 1/3 | no |
| 4 | Optimizer #2 | optimizer | Spirit, Vitality, FUT, G2 / Vitality, FUT / Vitality | 62.2% | 1/4 | 0/2 | no | 0/3 | no |
| 5 | Optimizer #3 | optimizer | FURIA, Vitality, FUT, Ninjas in Pyjamas / Vitality, FUT / Vitality | 61.9% | 1/4 | 0/2 | no | 0/3 | no |
| 6 | Optimizer #4 | optimizer | Spirit, Vitality, FUT, Ninjas in Pyjamas / Vitality, FUT / Vitality | 61.5% | 0/4 | 0/2 | no | 0/3 | no |
| 7 | A | me-variant | FURIA, Vitality, FUT, G2 / Vitality, FUT / FUT | 59.7% | 2/4 | 0/2 | no | 1/3 | no |
| 8 | Optimizer #5 | optimizer | FURIA, Vitality, FUT, G2 / Vitality, FUT / FUT | 59.7% | 2/4 | 0/2 | no | 1/3 | no |

Cards that met the objective: 0 of 8 (expected 4.9 from the pre-lock P). These cards overlap heavily, so they hit or miss together.
<!-- /leaderboard:singapore_playoffs -->

## Usage

```bash
uv sync

cp examples/singapore_2026_stage1_odds.csv data/stage1_odds.csv   # then fill in odds
uv run pickem-odds data/stage1_odds.csv --out data/stage1.json
uv run pickem-optimize data/stage1.json --compare-spread

# score any card against the best one (this is "Mine" from the table above)
uv run pickem-optimize data/stage1.json --card "3-0: 9z, NiP; 0-3: Lynn Vision, Chinggis Warriors; advance: 100 Thieves, PARIVISION, FaZe, HEROIC, M80, Liquid"
```

`pickem-next-stage` builds the next stage's odds sheet from the previous stage's results and Valve's VRS file.

`pickem-playoffs` seeds the 8-team playoff bracket from Stage 3's results and brute-forces every bracket pick (both the bracket-consistent and the independent per-round rules) for P(≥2 QF AND ≥1 SF AND GF correct).

`pickem-cards` runs the card leaderboard: `freeze` the stage file at lock, `score` the cards in `cards/<stage>.csv`, add `results` after the stage, and `render` the table into this README.

`pickem-fantasy` picks an HLTV fantasy lineup for a stage. It plays the same simulated stages map by map, gives every player a rating, kills and role stats in each map, and scores lineups with HLTV's rules, padding included. It reports two lineups:

- the one with the most expected points;
- the one with the most expected HLTV season points, against a field drafted the way the league drafts.

`--lineup` scores your own lineup. `--round K --results results.csv` re-plans roles and boosters once the stage has started.

```bash
cp examples/singapore_2026_stage1_fantasy.csv data/stage1_fantasy.csv   # then fill in prices and card stats
uv run pickem-fantasy data/stage1.json --players data/stage1_fantasy.csv
```

## Roadmap

- [x] Swiss simulator
- [x] P(≥5) optimizer with holdout scoring
- [x] Odds layer with strength uncertainty
- [x] Next-stage builder
- [x] Playoff picks (still to confirm in-game whether picks must follow the bracket)
- [x] HLTV fantasy lineups (Swiss stages; playoffs to come)
- [ ] My own rating model (map-level Glicko-2), backtested against the market on Austin, Budapest and Cologne

## Credits

Rules from [ValveSoftware/counter-strike_rules_and_regs](https://github.com/ValveSoftware/counter-strike_rules_and_regs). Seeds and VRS points from [ValveSoftware/counter-strike_regional_standings](https://github.com/ValveSoftware/counter-strike_regional_standings). Match data from [Liquipedia](https://liquipedia.net/counterstrike/) (CC BY-SA). Built with [Claude Code](https://claude.com/claude-code).
