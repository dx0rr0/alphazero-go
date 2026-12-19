# 9. Does the network know that two eyes are safe?

**Question:** a group with two eyes can never be captured. In a game, experiment 7's network gave Black +0.95 although White already had two eyes. Do these networks never see such a group in training? (The rest of this experiment uses experiment 8's network, for both the training games and the values. Experiment 7's games were not checked.)

**Setup:** the 800 self-play games that experiment 8's network trained on are replayed exactly (same weights and random numbers; the number of positions matches in every iteration). Benson's algorithm (`alphazero_go/game/life.py`) finds the positions where White has stones that can never be captured. At komi 24.5 Black needs the whole board, so White wins there unless it fills its own eyes. Then the final network says who wins.

```
uv run python experiments/09_two_eyes/run.py   # about 5 minutes, after experiment 8
```

## Result
White had safe stones in **314 of the 800 games** (3,499 of 33,592 positions). In 22 of those games, White filled its own eyes and lost.

The final network's value on the positions of the last 10 iterations (-1 = White wins):

| Stones on the board | Positions | With White safe | Value when White is safe | Wrongly says Black is ahead | Value when Black won |
|---|---|---|---|---|---|
| 0-9 | 4,078 | 10 | -0.98 | 0% | +0.29 |
| 10-12 | 1,617 | 66 | -0.99 | 0% | +0.46 |
| 13-15 | 2,645 | 281 | -0.75 | 14% | +0.71 |
| 16-18 | 3,858 | 751 | -0.72 | 10% | +0.80 |
| 19-25 | 4,631 | 1,323 | -0.71 | 7% | +0.83 |

And on a position from outside the training, with 11 stones and White safe thanks to the eyes D2 and E1, it says **+0.75**: it's wrong.

```
    A B C D E
5   . . X . .
4   . X . X .
3   . . X O O
2   . X O . O
1   . . O O .
```

## Takeaways
- **It did see safe groups, often.** And on the positions it trained on, it usually gives the right answer.
- **But it hasn't learned a rule that always works.** It still fails on an easy position it didn't study.
- **Safe groups this early are rare:** 76 of the 5,695 positions with 12 stones or fewer.

## Limits
- Most of these positions were studied, so the table shows memory as well as understanding. The test from outside is a single position.
- It isn't known why it fails. Too few early examples is one candidate, not tested. Distance is not: with 2 layers each point sees 2 steps away, and from D2 that covers the whole white group. Two layers may still be too few to work out that the group is safe; that isn't tested either.
