<p align="center">
  <img src="assets/logo.png" width="220" alt="PRNT logo: a purple pixel-art joker card">
</p>

<h1 align="center">PRNT</h1>

<p align="center"><b>Pure reinforcement learning agent for Balatro (Rust + PyTorch).</b></p>

PRNT plays all 15 decks and 8 stakes (every Joker, consumable, voucher, and boss) using a
4.4M-parameter transformer trained with PPO for 311M steps on an RTX 4060 laptop GPU (~20 hours).
It does not use scripted heuristics, a Joker-ordering solver, or lookahead search at play time.

<p align="center">
  <img src="assets/gold_stake.png" width="49%" alt="Gold Stake win rates: PRNT 17.7%, PRNT at 250M steps 16.8%, AnteZero v0.2 12.0%, LLMs untested">
  <img src="assets/white_stake.png" width="49%" alt="White Stake win rates: AnteZero 94%, PRNT 93%, Michael-OvO 70%, Gemini 3 Pro 60%, BalatroNET 48%, Gemini 3 Flash 33%, GPT-5.2 19%, Claude Opus 4.5 13%, taggarttufte 2.4%">
</p>

## Results

Evaluated on held-out seeds, averaged across all 15 decks:

| Difficulty | Games played | Win rate |
| :--- | ---: | ---: |
| Gold Stake (hardest) | 3,000 | **17.7%** ± 1.4% |
| White Stake (easiest) | 1,500 | **92.9%** ± 1.3% |

- [AnteZero](https://github.com/namecallfilter/antezero) (the previous best pure-RL result across
  all 15 decks) wins 12.0% on Gold Stake after 8.7B steps. PRNT reaches 17.7% in 311M steps (~28×
  fewer).
- Inference runs on CPU (4.4M parameters).
- In Endless Mode, it has reached Ante 12 despite only being trained through Ante 8.

<details>
<summary>Gold Stake win rate by deck</summary>

| Deck | Win rate | Deck | Win rate | Deck | Win rate |
| :--- | ---: | :--- | ---: | :--- | ---: |
| Yellow | 32.0% | Magic | 20.5% | Erratic | 14.0% |
| Blue | 29.0% | Abandoned | 19.5% | Anaglyph | 10.5% |
| Ghost | 25.0% | Checkered | 17.0% | Painted | 9.0% |
| Zodiac | 24.5% | Nebula | 14.5% | Plasma | 7.0% |
| Green | 23.5% | Red | 14.0% | Black | 5.0% |

</details>

<details>
<summary>About the other numbers in the charts</summary>

Other projects measure things differently, so the charts are a rough comparison:

- **AnteZero** averages all 15 decks, like PRNT.
- **Everyone else** only plays the Red Deck.
- **LLM** scores come from [BalatroBench](https://balatrobench.com), about 15 games each, so they
  can be off by ±25 points. No LLM has been tested on Gold Stake.
- **BalatroAI** reports 22.8% on Gold Stake (Red Deck only) but uses hand-written solvers to order
  cards and Jokers, so it isn't included. PRNT gets 14.0% on Red Deck Gold Stake without one.

</details>

## How it works

- **Simulator:** Wraps [jackdaw](https://github.com/TylerFlar/jackdaw-balatro) (a Rust
  implementation of Balatro's rules) in a parallel environment running ~4,200 steps/sec across 512
  envs.
- **Observation:** Cards, Jokers, shop state, money, blinds, and exact score previews for legal
  plays (with face-down cards hidden) so the policy doesn't have to memorize Balatro's scoring
  table from scratch.
- **Actions:** Play or discard card subsets, buy/sell/use shop and pack items, skip blinds, and
  swap Jokers or hand cards left/right so the policy learns ordering directly.
- **Architecture:** 4-layer Entity Transformer (`d_model=256`, 4.4M parameters) that embeds each
  card, Joker, and shop item as a separate token.
- **Training:** Two-timescale PPO (Muon + AdamW) rewarded for clearing blinds and winning Ante 8.
  In-round (tactical) and shop/blind (macro) decisions use separate value heads and GAE streams so
  early shop choices still get credit for late-ante wins.

## Getting started

You need [uv](https://docs.astral.sh/uv/), Rust 1.88 or newer, and Python 3.12. Training needs an
NVIDIA GPU with 8 GB of memory or more.

```bash
git clone https://github.com/njiedev/PRNT.git
cd PRNT
uv sync        # builds the simulator and installs everything
uv run pytest  # runs the tests (about 15 seconds)
```

### Train

```bash
uv run python -m prnt.train \
  --run-dir runs/stage1 --backs b_red --stakes 1 --total-steps 20000000 \
  --num-envs 512 --num-threads 16 --rollout-steps 128 \
  --ppo-epochs 1 --minibatch-size 4096 --microbatch-size 1024 \
  --d-model 256 --n-layers 4 --lr-muon 1e-3 --lr-adam 5e-4 \
  --ent-tac 0.003 --ent-mac 0.005 --compile
```

That is the first stage. The released model was trained in six stages, each continuing from the
last with `--resume runs/<previous>/latest.pt`. All 311M steps take about 20 hours on an RTX 4060
laptop.

| Stage | Decks | Stakes (`--stakes`) | Train until | `--lr-muon` / `--lr-adam` |
| :-: | :--- | :--- | ---: | :--- |
| 1 | `b_red` | `1` | 20M | `1e-3` / `5e-4` |
| 2 | `all` | `all` | 34.5M | `5e-4` / `2.5e-4` |
| 3 | `all` | `6,7,8,8` | 64.5M | `3e-4` / `1.5e-4` |
| 4 | `all` | `6,7,8,8` | 150M | `2.5e-4` / `1.25e-4` |
| 5 | `all` | `6,7,8,8` | 250M | `2.5e-4` / `1.25e-4` |
| 6 | `all` | `1,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8` | 311M | `1.25e-4` / `6.25e-5` |

Stage 2 starts from Stage 1's `best.pt`. From Stage 2 on, use `--ent-tac 0.002 --ent-mac 0.002`
(Stage 2) or `0.0015` (Stages 3 to 6). From Stage 4 on, add `--eval-all-decks --eval-stake 8
--lr-plateau-patience 10 --lr-min-scale 0.25` (patience 12 in Stage 6).

### Evaluate

```bash
uv run python scripts/eval_matrix.py runs/stage1/latest.pt --no-ema \
  --split final --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200
```

This plays every deck on White and Gold Stake using the same held-out seeds as the results above.

### Watch it play

```bash
uv run python -m prnt.dashboard   # open http://127.0.0.1:8770
```

The dashboard shows training progress live and can replay any game move by move.

PRNT can also play the real game through the [BalatroBot](https://github.com/coder/balatrobot)
mod. Install the mod, open Balatro, then run
`uv run python -m prnt.live_steam --checkpoint runs/stage1/latest.pt`.

## Project layout

```text
crates/balatro-fast/   Rust parallel environment and observation encoder
src/prnt/
  env.py               Python interface to the Rust games
  model.py             The neural network
  train.py, ppo.py     Training
  evaluate.py          Testing on held-out games
  seeds.py             Fixed sets of game seeds for fair testing
  dashboard.py         Web dashboard (with replay.py and dashboard_static/)
  live_steam.py        Playing the real game through BalatroBot
  boss_practice.py     Experiment that didn't help (off by default)
  search.py            Experiment that didn't help (off by default)
scripts/               Evaluation, benchmarks, and chart rendering
tests/                 Tests
```

## Credits

- [jackdaw](https://github.com/TylerFlar/jackdaw-balatro) by TylerFlar provides the game engine.
- [*AlphaDefect*](https://arxiv.org/abs/2611.31076) inspired the training method.
- [AnteZero](https://github.com/namecallfilter/antezero) set the benchmark PRNT compares against.

## License

MIT. See [LICENSE](LICENSE).

PRNT is an independent project and is not affiliated with LocalThunk or Playstack, who make
Balatro.
