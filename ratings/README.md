# Elo ratings

Every player thinks for **0.25 seconds per move** on one core of the same laptop, with 8 games at once. 5x5, komi 24.5, the first moves drawn in proportion to their visits. A difference of 100 points means winning about 64% of the games, 200 about 76%, 400 about 91%.

| Player | Elo | Games | Simulations per move |
|---|---|---|---|
| **New 4 layers, seed 0, fast search** ([experiment 11](../experiments/11_where_the_time_goes/)) | 1387 | 96 | 4976 |
| **New 2 layers, seed 0, fast search** | 1372 | 176 | 6256 |
| **New 2 layers, seed 1, fast search** | 1338 | 176 | 6718 |
| **New 4 layers, seed 1, fast search** | 1337 | 192 | 5565 |
| New 4 layers, seed 0 ([experiment 10](../experiments/10_more_layers/)) | 1225 | 208 | 570 |
| New 2 layers, seed 0 | 1178 | 240 | 747 |
| New 4 layers, seed 1 | 1165 | 176 | 648 |
| New 2 layers, seed 1 | 1132 | 208 | 654 |
| 8 versions, 800 games of self-play ([experiment 8](../experiments/08_eight_versions/)) | 1120 | 208 | 669 |
| 1 version, trained with 50 simulations ([experiment 7](../experiments/07_first_training/)) | 1041 | 192 | 839 |
| 1 version, trained with 100 simulations | 1035 | 192 | 853 |
| 8 versions, 400 games | 725 | 192 | 877 |
| 8 versions, 240 games | 537 | 192 | 774 |
| Plain MCTS, no network | 0 (fixed) | 160 | 263 |
| 8 versions, 120 games | -25 | 160 | 890 |
| 8 versions, untrained | -77 | 112 | 1460 |

Players without "fast" use the first, readable version of the search.

## How to read it
- **The same networks gain from the fast search:** with both seeds together, 180 ± 32 points with 2 layers and 146 ± 30 with 4.
- **The top is running out of room.** With perfect play Black always wins 5x5 at this komi. Among the four fast players Black already won 181 of 208 games, and against the readable search they won 110 of 112 as Black and 52 of 112 as White. Each player has Black in half of the games, so the better they all get, the closer every result is to 50%, whoever is stronger. Differences at the top look smaller than they are.
- **Between the top networks with the same search**, a difference has a standard error of about 40 points, so they can't be put in order with certainty.
- **Down to plain MCTS**, the standard error is about 110 points. Nobody in the list is between 0 and 537, and the networks above that gap won all 64 of their games against plain MCTS, so its size is partly a guess. Checkpoints between 120 and 240 games would fill it.
- The ratings are for this thinking time.

## Add a player
Add its name and file to `players.json`, next to a player of similar strength, and play some more rounds:

```
uv run python scripts/rate.py --rounds 3 --only "name of the player"    # with nothing else running
uv run python scripts/rate.py --rounds 0    # only show the ratings
```

In every round each player meets the two above and the two below it, 16 games each. All games are kept in `results.json`. The network files themselves are not in the repository: the experiments make them.
