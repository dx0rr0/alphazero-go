# 7. Training from zero: 50 or 100 simulations per move?

**Question:** can the network learn 5x5 Go from nothing, only by playing against itself, in 5 minutes on a laptop CPU? And with the same training time, is it better to play more games with 50 simulations per move, or fewer games with 100?

**Setup:** 32 filters, 2 layers (10,537 weights), random starting weights, komi 24.5. Each iteration plays 40 games (4 are kept apart for validation) and then studies 100 handfuls of 256 positions from the last 10 iterations. 8 processes, on an i5-1335U with no GPU. One training run per option.

Checkpoints play 100 games against plain MCTS with 100 simulations. In every match the networks use 100 simulations, however they were trained, and play half the games with each colour.

```
uv run python experiments/07_first_training/run.py --minutes 5   # about 20 minutes
uv run python experiments/07_first_training/final_nets.py        # about 8 minutes
```

## Result
![Wins against plain MCTS, and self-play games White wins](progress.png)

| Wins of 100 against MCTS 100 | 0 min | 0.7 min | 1.3 min | 2.7 min | 5.1 min |
|---|---|---|---|---|---|
| Trained with 50 | 31 | 13 | 49 | 100 | 100 |
| Trained with 100 | 31 | 47 | 96 | 100 | 100 |

In 5 minutes, 50 simulations gave 1,400 games (60,575 positions) and 100 gave 960 (38,596).

Plain MCTS 100 became too weak to tell the final networks apart, so `final_nets.py` ran two harder tests:

| Match | Wins |
|---|---|
| Trained with 100, against trained with 50 | 132 of 200 (64 of 100 as Black, 68 of 100 as White) |
| Trained with 50, against plain MCTS 1600 | 40 of 40 |
| Trained with 100, against plain MCTS 1600 | 40 of 40 |

MCTS 1600 thinks for 1.9 s per move, and the networks for 0.07 s.

## Takeaways
- **It learns from zero in minutes.** After 2.7 minutes it wins every game against plain MCTS 100. After 5, it beats an MCTS with 16 times more simulations in every game.
- **100 simulations did better here:** ahead at both early checkpoints, and 66% in the direct match, despite playing fewer games.
- **First it believed that Black always wins.** Black won about 90% of the first self-play games, and after 0.7 minutes both networks gave the empty board a value of +1.00. At that point neither won a single game as White. Both got out of it without help, and later self-play was much more even.
- **It found the centre by itself.** After 5 minutes the first move is C3 with 56% and 63%, and centre first is known to be the best opening on 5x5.

![First move on the empty board](first_move.png)

- **The errors go up while the play gets better.** The network is predicting its own searches and games, and these get harder to predict: the searches settle on fewer moves, and Black stops winning almost every game. Matches measure progress; the errors don't.

![Policy and value errors](losses.png)

## Limits
- **One training run per option.** The direct match says this network is better than that one. It doesn't prove that 100 simulations are better in general.
- In the direct match, the first 6 moves are drawn in proportion to their visits, to get different games. Even so, only 156 of the 200 were different, so the result is less certain than 200 separate games would be.
- Winning every game against plain MCTS doesn't mean perfect play. Plain MCTS is now too weak to measure progress.
