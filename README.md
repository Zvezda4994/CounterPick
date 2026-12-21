# CounterPick

What's the best way to get a Diamond coin?

A calculator, analyst picks and gut feel have gotten me gold.

CounterPick is a Pick'Em optimizer for CS2 Majors. It turns betting odds into team strengths, simulates each Swiss stage 100,000 times under Valve's rulebook, and picks the card most likely to get at least 5 of 10 right. I built it for the PGL Singapore Major (Nov-Dec 2026) and used it for every stage.

Short version of how it went: the cards were fine, the model didn't beat simple baselines by a margin I can measure, and 107 matches is too few to say much either way. Details below.

## The scoring is weirder than it looks

Each Swiss stage card has 10 picks: two teams to go 3-0, two to go 0-3, and six to advance at 3-1 or 3-2. You need 5.

If you put a team in an advance slot and they go 3-0, that's a miss. Only two teams can go 3-0, so when someone you didn't pick does it, you usually lose a 3-0 pick and an advance pick off the same result. And 3-0 odds depend a lot on who you play first. Round 1 is seed k vs seed k+8, so an easy opener counts for almost as much as being good.

The coin also doesn't care whether you got 5 or 8. So I maximize P(correct >= 5), not expected correct picks. Those usually point to similar cards, but not always the same one.

## How it works

```
odds CSV -> strength fit -> Swiss simulator -> card optimizer -> card
```

**Strength fit** (`src/pickem/probs/`). Bookmakers already price in form, roster changes and map pools, so I start from their odds instead of building a rating model. Round-1 odds only say how each pair compares, not how the pairs compare to each other, so the fit also uses the stage qualify odds and outright winner odds, with Valve's VRS points as a weak prior. It's a Bradley-Terry model fit as one penalized least-squares problem. The bookmaker margin is removed with the power method. The fit's covariance goes into the simulator, so every batch of sims draws new strengths and the results include "the odds might be off" as well as match randomness.

**Swiss simulator** (`src/pickem/swiss/`). It follows the Major rulebook line by line: round-1 seeding, Buchholz difficulty, the pairing table for rounds 4 and 5, rematch avoidance, BO1 vs BO3 depending on stakes. It's vectorized in NumPy and runs 100k stages in about 1.2 seconds on my laptop.

**Optimizer** (`src/pickem/optimizer/`). There are 10,090,080 legal cards. The search builds one greedily, then does local search with swaps and exchanges from several starting cards. The best card always looks a bit better on the sims it was picked from, so the top cards are re-scored on a separate batch and those are the numbers I report.

**Playoffs** (`src/pickem/playoffs/`). The 8-team bracket has 256 outcomes, so I enumerate them exactly instead of simulating, and brute-force every pick.

**HLTV fantasy** (`src/pickem/fantasy/`). A side project on the same simulations: it plays each stage map by map, gives every player a rating and role stats, and scores lineups with HLTV's rules. It's untested against real fantasy results (see limitations).

## Checking the code

- The simulator replays all three Swiss stages of the Austin 2025 Major from the real results. It reproduces every pairing, every Buchholz score Valve published, and the seeds each stage handed to the next.
- A slow, plain version of the Swiss rules is compared against the fast one on the same random draws.
- A brute-force script scores all 10,090,080 cards on small test stages, and the optimizer's top 5 matches it exactly.
- The odds fit gets back strengths I chose (within 0.05 logit) from odds I generated with a margin added.

337 tests, strict mypy and ruff. These check that the code does what I meant. They don't say whether the probabilities are any good, which is the next section.

## Results

### Win probabilities vs baselines

`pickem-backtest` takes the snapshot I froze before each stage started and scores every match that was then played: 99 Swiss matches and 8 playoff matches. The baselines:

- coin flip: 50% for everyone.
- VRS (prior slope): strengths from Valve's VRS points only, at the 0.4 logit per 100 points I set as the prior before the event.
- VRS (fitted in-sample): the same with the slope that fits these results best. It has seen the answers, so it's an optimistic baseline.

Each cell is log loss / Brier score / accuracy. Lower is better for the first two.

| Matches | n | Model | VRS (prior slope) | VRS (fitted in-sample) | Coin flip |
|---|---|---|---|---|---|
| All | 107 | 0.677 / 0.240 / 61% | 0.701 / 0.250 / 63% | 0.672 / 0.240 / 63% | 0.693 / 0.250 / 50% |
| Round 1 and QF (odds were fit inputs) | 28 | 0.690 / 0.247 / 57% | 0.771 / 0.281 / 54% | 0.706 / 0.256 / 54% | 0.693 / 0.250 / 50% |
| Later rounds (no match odds) | 79 | 0.672 / 0.238 / 62% | 0.676 / 0.239 / 66% | 0.660 / 0.234 / 66% | 0.693 / 0.250 / 50% |
| Stage 1 | 33 | 0.720 / 0.260 / 52% | 0.709 / 0.255 / 64% | 0.686 / 0.246 / 64% | 0.693 / 0.250 / 50% |
| Stage 2 | 33 | 0.623 / 0.216 / 70% | 0.581 / 0.197 / 76% | 0.628 / 0.218 / 76% | 0.693 / 0.250 / 50% |
| Stage 3 | 33 | 0.689 / 0.246 / 58% | 0.801 / 0.295 / 48% | 0.702 / 0.254 / 48% | 0.693 / 0.250 / 50% |
| Playoffs | 8 | 0.674 / 0.234 / 75% | 0.747 / 0.266 / 62% | 0.673 / 0.241 / 62% | 0.693 / 0.250 / 50% |

How much better the model was per match, in log loss, with a 95% bootstrap interval over matches:

| Model vs | Gain | 95% interval |
|---|---|---|
| coin flip | +0.016 | -0.057 to +0.085 |
| VRS (prior slope) | +0.024 | -0.031 to +0.077 |
| VRS (fitted in-sample) | -0.005 | -0.056 to +0.041 |

Every interval crosses zero. The model was a little better than a coin flip and the prior VRS model overall, and about level with the in-sample VRS model, but I can't tell any of those apart from noise on 107 matches. It was worse than both VRS baselines in Stage 1.

On the 28 matches that had match odds, the book itself (margin removed) scored 0.691 and the model 0.690. That's expected: those odds were inputs to the fit, so the model copies the market there. It's also a reminder that the market was barely better than a coin flip on these matches, which says more about CS2 BO1s than about the model.

Per-team stage outcomes, Brier score over 48 team-stages (16 teams x 3 stages):

| Event | Model | VRS (prior slope) | Base rate |
|---|---|---|---|
| 3-0 | 0.104 | 0.099 | 0.109 |
| Advance (3-1, 3-2) | 0.238 | 0.248 | 0.234 |
| 0-3 | 0.093 | 0.086 | 0.109 |
| Qualify | 0.234 | 0.260 | 0.250 |

The model was best at predicting who qualifies. For 3-0 and 0-3, which are the picks that matter most for the card, VRS alone did slightly better, and for advance the plain base rate did.

### Pick'Em cards

I submitted the optimizer's top card every stage. Seed chalk (seeds 1-2 to go 3-0, seeds 15-16 to go 0-3, seeds 3-8 to advance) is the simple baseline.

| Stage | Optimizer P(>=5) before lock | Optimizer correct | Seed chalk correct |
|---|---|---|---|
| Stage 1 | 41.6% | 1 | 4 |
| Stage 2 | 41.0% | 6 (cleared) | 5 (cleared) |
| Stage 3 | 41.8% | 3 | 2 |
| Playoffs (2 of 3 challenges) | 62.4% | 1 of 3 | - |

Swiss stages: 10 correct for the optimizer, 11 for seed chalk, one clear each. The model expected about 1.9 clears from four cards; I got one. Four outcomes can't tell a good model from a bad one.

Every card I collected (friends, analysts, the optimizer, seed chalk) was scored on a snapshot frozen before lock and then checked against the results. The full tables are in [leaderboards/](leaderboards/): [Stage 1](leaderboards/singapore_stage1.md), [Stage 2](leaderboards/singapore_stage2.md), [Stage 3](leaderboards/singapore_stage3.md), [playoffs](leaderboards/singapore_playoffs.md).

## Limitations

- **Small sample.** One Major, 107 matches, four cards. None of the results above is statistically meaningful.
- **The model mostly repeats the market.** Most of its information is the bookmakers'. Where it adds structure (the Swiss format, the 3-0 and 0-3 maths), I haven't shown that the structure improves predictions, only that the code is right.
- **One snapshot was frozen late.** The Stage 1 odds were captured before lock, but I only wrote the snapshot file after the stage had finished. The provenance in `snapshots/singapore_stage1.json` says so, and a refit from the saved sheet reproduces the pre-lock stage file exactly, but the timing rests on my word.
- **Odds come from one or two books, typed in by hand.** No line-movement history, no closing lines.
- **VRS baselines are mine.** The slope prior is a guess I made before the event, and the in-sample slope is fit on the test data on purpose.
- **Pick'Em scoring isn't in Valve's rules repo.** It follows the in-game rules as I read them. For the playoffs I never confirmed whether picks must follow the bracket, so both rules are supported.
- **The fantasy model is untested.** The player model is fit on IEM Beijing 2026, and I have no out-of-sample check against real HLTV fantasy points. Several of its rates are population defaults.

## Running it

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run pickem-backtest            # the tables above, from the frozen snapshots
```

For a new stage:

```bash
cp examples/singapore_2026_stage1_odds.csv data/stage1_odds.csv   # fill in the odds
uv run pickem-odds data/stage1_odds.csv --out data/stage1.json
uv run pickem-optimize data/stage1.json --compare-spread
uv run pickem-optimize data/stage1.json --card "3-0: 9z, NiP; 0-3: Lynn Vision, Chinggis Warriors; advance: 100 Thieves, PARIVISION, FaZe, HEROIC, M80, Liquid"
```

Other commands:

- `pickem-next-stage` builds the next stage's odds sheet from the last stage's results (a CSV or `--liquipedia PAGE`) and Valve's VRS file.
- `pickem-playoffs` seeds the bracket from Stage 3 and brute-forces the playoff picks. `--odds` fits the 8 strengths from playoff odds.
- `pickem-cards` runs the card leaderboard: `freeze` at lock, `score` the cards in `cards/<stage>.csv`, then `results` and `render` after the stage.
- `pickem-playoff-results` does the same for the playoff cards.
- `pickem-fantasy` picks an HLTV fantasy lineup for a stage. `--lineup` scores your own.

`data/` is gitignored. `snapshots/`, `cards/` and `leaderboards/` are tracked, and snapshots are never overwritten once frozen.

## Credits

Rules from [ValveSoftware/counter-strike_rules_and_regs](https://github.com/ValveSoftware/counter-strike_rules_and_regs). Seeds and VRS points from [ValveSoftware/counter-strike_regional_standings](https://github.com/ValveSoftware/counter-strike_regional_standings). Match data from [Liquipedia](https://liquipedia.net/counterstrike/) (CC BY-SA).
