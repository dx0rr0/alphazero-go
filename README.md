# alphazero-go

An AlphaGo Zero-style Go player (a neural network plus tree search, trained only by playing against itself), built step by step to understand every piece.

The goal is not a strong engine. It's a small-board player (5x5, then 7x7) that plays okay and is **light enough to train and run on a laptop CPU**, with no GPU.

## Status
| Step | What | State |
|---|---|---|
| 1 | Go rules engine: captures, suicide, ko (positional superko), Tromp-Taylor area scoring | done, tested |
| 2 | Plain Monte Carlo Tree Search, no network, on 5x5 | done: wins 99 of 100 games against random with 100 simulations per move |
| 3 | Policy/value network + self-play on 5x5 | done: after 5 minutes of training from zero, wins 40 of 40 games against plain MCTS with 1600 simulations |
| 4 | 7x7 Go | |
| 5 | Make it light: smaller network, int8, strength vs compute | started: a move with 100 simulations takes 4 ms |

## Run it
Needs [uv](https://docs.astral.sh/uv/).

```
uv run pytest -q
uv run python scripts/match.py 100,0.7,A random --games 100
```

Play against a network you have trained (experiment 7 trains one in 5 minutes):

```
uv run python scripts/play.py experiments/07_first_training/runs/100_simulations/0024.pt --color black --thoughts
```

A player is `random` or MCTS settings: simulations per move, exploration constant c, and rollout (the random player that finishes the simulated games).

## Layout
```
alphazero_go/
  game/         the rules: board, captures, ko, scoring
  players/      random players (rollouts A, B, C) and the game loop
  search/       Monte Carlo Tree Search: plain, guided by the network, and a fast version of that
  network/      the policy/value network (PyTorch to study, NumPy to play)
  training/     self-play, studying, and the loop that repeats both
  evaluation/   matches between players
scripts/        command-line tools
ratings/        Elo ratings of the networks, and the games behind them
experiments/    one folder per experiment: run.py and its write-up
tests/
```

## Experiments
| # | Question | Answer |
|---|---|---|
| [1](experiments/01_random_vs_random/) | Who wins between random players? | Even at komi 0.5; White wins 97% at komi 24.5 |
| [2](experiments/02_mcts_vs_random/) | Does MCTS beat random? | Yes: 99% with 100 simulations |
| [3](experiments/03_scaling/) | Does more thinking help? | Yes: 4x the simulations wins 87% |
| [4](experiments/04_exploration_c/) | Which c is best? | 0.7 beats 1.4 in about 63% of games, at no cost |
| [5](experiments/05_rollouts/) | Do smarter rollouts help? | Stronger per simulation, but slower: no clear gain |
| [6](experiments/06_network_size/) | How big should the network be? | 32 filters and 2 layers: without search, it beats the MCTS it learned from in 89% of games |
| [7](experiments/07_first_training/) | Can it learn from zero in 5 minutes? With 50 or 100 simulations? | Yes, with both. The one trained with 100 wins 66% of their direct games |
| [8](experiments/08_eight_versions/) | Do turned and mirrored positions help? | Yes: 75% of the games after the same amount of self-play |
| [9](experiments/09_two_eyes/) | Does it know that two eyes are safe? | Usually, on positions like the ones it trained on. Not always on new ones |
| [10](experiments/10_more_layers/) | Can a bigger network learn from the games of a smaller one? | Yes, in 24 seconds. With the same cards, 4 layers beat 2 in 60% of games, and in 56% with equal thinking time |
| [11](experiments/11_where_the_time_goes/) | Where does the time of a move go? | 44% network, 39% rules, 4% choosing where to go. Only 1 in 10 of the boards it creates is ever visited. Without that waste, and without PyTorch, the same search is 7 to 10 times faster, still in Python |
| [12](experiments/12_first_7x7/) | Can a 5x5 network play 7x7 without training there? | Yes: it won all 104 games against plain MCTS and an untrained network. Stronger opponents are needed |
| [13](experiments/13_katago/) | Who can beat it on 7x7? | KataGo. Our network wins 93% against an early version, 18% against a middle one and 0% against a late one |
| [14](experiments/14_training_7x7/) | Train on 7x7 from the 5x5 network, or from zero? | Both work. After 5 minutes, they win 63% and 48% against the middle KataGo (18% before). The difference between them could be luck |
| [15](experiments/15_study_all_games/) | Study only the recent games, or all the games we have? | All of them did better: 64% against 56% versus the middle KataGo, and 58% in the direct match, though it could still be luck. Nobody has won a game against the late KataGo yet |

All the networks are compared in the [Elo ratings](ratings/), with 0.25 seconds per move for everyone.

Games with the same seed and settings always play out the same. Times depend on the machine, and a laptop on battery can be about 3x slower, so only compare times measured in the same match.
