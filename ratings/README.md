# Elo ratings

Every player thinks for **0.25 seconds per move** on one core of the same laptop, with 8 games at once. 5x5, komi 24.5, the first moves drawn in proportion to their visits. A difference of 100 points means winning about 64% of the games, 200 about 76%, 400 about 91%.

| Player | Elo | Games |
|---|---|---|
| New 4 layers, seed 0 ([experiment 10](../experiments/10_more_layers/)) | 1225 | 112 |
| New 2 layers, seed 0 | 1170 | 176 |
| New 4 layers, seed 1 | 1155 | 144 |
| New 2 layers, seed 1 | 1138 | 192 |
| 8 versions, 800 games of self-play ([experiment 8](../experiments/08_eight_versions/)) | 1119 | 192 |
| 1 version, trained with 50 simulations ([experiment 7](../experiments/07_first_training/)) | 1041 | 192 |
| 1 version, trained with 100 simulations | 1036 | 192 |
| 8 versions, 400 games | 725 | 192 |
| 8 versions, 240 games | 537 | 192 |
| Plain MCTS, no network | 0 (fixed) | 160 |
| 8 versions, 120 games | -25 | 160 |
| 8 versions, untrained | -77 | 112 |

## How to read it
- **Between the top nets**, a difference has a standard error of about 40 points. So the top 5 can't be put in order with certainty. With both seeds together, 4 layers is 29 ± 29 points above 2 layers.
- **Down to plain MCTS**, the standard error is about 110 points. Nobody in the list is between 0 and 537, and the nets above that gap won all 64 of their games against plain MCTS, so its size is partly a guess. Checkpoints between 120 and 240 games would fill it.
- The ratings are for this thinking time. A faster search changes them.

## Add a player
Add its name and file to `players.json`, next to a player of similar strength, and play some more rounds:

```
uv run python scripts/rate.py --rounds 1    # about 7 minutes with 12 players, with nothing else running
uv run python scripts/rate.py --rounds 0    # only show the ratings
```

In every round each player meets the two above and the two below it, 16 games each. All games are kept in `results.json`. The network files themselves are not in the repository: the experiments make them.
