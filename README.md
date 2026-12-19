# alphazero-go

An AlphaGo Zero-style Go player (a neural network plus tree search, trained only by playing against itself), built step by step to understand every piece.

The goal is not a strong engine. It's a small-board player (5x5, then 7x7) that plays okay and is **light enough to train and run on a laptop CPU**, with no GPU.

## Status
| Step | What | State |
|---|---|---|
| 1 | Go rules engine: captures, suicide, ko (positional superko), Tromp-Taylor area scoring | done, tested |
| 2 | Plain Monte Carlo Tree Search, no network, on 5x5 | done: wins 98 of 100 games against random (100 simulations per move, c = 1.4, komi 0.5) |
| 3 | Policy/value network + self-play on 5x5 | next |
| 4 | 7x7 Go | |
| 5 | Make it light: smaller network, int8, strength vs compute | |

## Run the tests
Needs [uv](https://docs.astral.sh/uv/).

```
uv run pytest -q
```

## Files
- `gorules.py`: the rules. `Board` holds the stones and their physics (groups, liberties, captures, scoring). `GameState` holds a game: whose turn it is, ko history, passes, komi and the winner.
- `test_gorules.py`: tests, each built from a hand-drawn board.
- `players.py`: a player is a function from a `GameState` to a move. Three random players (A: any legal move; B: pass only when forced; C: B, but never fill your own eye) and `play_game`.
- `random_vs_random.py`: plays many random-vs-random games and reports who wins, game length and speed: `uv run python random_vs_random.py --games 1000 --komi 24.5`.
- `test_players.py`: random games end with a winner; the same seed gives the same game.
- `mcts.py`: plain Monte Carlo Tree Search with UCB1 selection and random rollouts, and a player that plays the most-visited move.
- `test_mcts.py`: tests for the search.
- `mcts_vs_random.py`: a match between MCTS and the random player, half the games with each colour: `uv run python mcts_vs_random.py --games 100 --simulations 100 --komi 0.5`.
- `match.py`: a match between two MCTS players with different settings, written as simulations,exploration,rollout: `uv run python match.py 400,1.4,A 100,1.4,A --games 100`.

## Results so far
Each row changes one setting of a baseline MCTS (100 simulations per move, c = 1.4, rollout A) and plays 100 games against it (200 for c = 0.7) on 5x5, komi 0.5, half with each colour.

| Change | Wins (± standard error) | Time per move vs baseline |
|---|---|---|
| 200 simulations | 71% ± 4.5 | 2.0x |
| 400 simulations | 87% ± 3.4 | 4.2x |
| c = 0.7 | 64% ± 3.4 | 1.0x |
| c = 0.3 | 59% ± 4.9 | 1.0x |
| rollout C | 65% ± 4.8 | 1.7x |

With 400 simulations on both sides, c = 0.7 beats c = 1.4 in 61.5% ± 3.4 of 200 games.
So 0.7 is now the default.
