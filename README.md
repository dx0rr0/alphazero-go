# alphazero-go

An AlphaGo Zero-style Go player (a neural network plus tree search, trained only by playing against itself), built step by step to understand every piece.

The goal is not a strong engine. It's a small-board player (5x5, then 7x7) that plays okay and is **light enough to train and run on a laptop CPU**, with no GPU.

## Status
| Step | What | State |
|---|---|---|
| 1 | Go rules engine: captures, suicide, ko (positional superko), Tromp-Taylor area scoring | done, tested |
| 2 | Plain Monte Carlo Tree Search, no network, on 5x5 | done: wins 98 of 100 games against random (100 simulations per move, komi 0.5) |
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
- `players.py`: a player is a function from a `GameState` to a move. A random player (uniform over legal moves, pass included) and `play_game`.
- `random_vs_random.py`: plays many random-vs-random games and reports who wins, game length and speed: `uv run python random_vs_random.py --games 1000 --komi 24.5`.
- `test_players.py`: random games end with a winner; the same seed gives the same game.
- `mcts.py`: plain Monte Carlo Tree Search with UCB1 selection and random rollouts, and a player that plays the most-visited move.
- `test_mcts.py`: tests for the search.
- `mcts_vs_random.py`: a match between MCTS and the random player, half the games with each colour: `uv run python mcts_vs_random.py --games 100 --simulations 100 --komi 0.5`.
