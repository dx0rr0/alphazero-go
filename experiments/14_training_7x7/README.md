# 14. Training on 7x7: from our 5x5 network or from zero?

**Question:** our 5x5 network already plays some 7x7. Is it a better start for training on 7x7 than random weights?

**Setup:** two trainings of 5 minutes on the laptop's CPU, with the same settings: 4 layers (29,033 weights), 100 simulations per move, 40 games per round, komi 9.5. One starts from the 5x5 network of [experiment 13](../13_katago/), the other from random weights. Then each plays KataGo, and they play each other, with 0.25 seconds per move for every player.

```
uv run python experiments/14_training_7x7/run.py train   # about 11 minutes, after experiment 10
uv run python experiments/14_training_7x7/run.py play    # about 15 minutes, needs KataGo (see experiment 13)
```

## Result

| Network | Games it trained on | Against KataGo early | Against KataGo middle |
|---|---|---|---|
| 5x5 network, no 7x7 training (experiment 13) | 0 on 7x7 | 37 of 40 (93%) | 7 of 40 (18%) |
| From zero, 5 minutes | 1,200 | 40 of 40 | **19 of 40 (48%)** |
| From 5x5, 5 minutes | 1,320 | 40 of 40 | **25 of 40 (63%)** |

Against each other, the one from 5x5 won 44 of 80 (55%).

## Takeaways
- **Five minutes of 7x7 training made a big difference:** from 18% to 63% against the middle level.
- **Starting from zero works too:** after 5 minutes it is already better than the 5x5 network that never trained on 7x7.
- **Which start is better isn't settled.** The one from 5x5 did better in both comparisons, but both differences are small enough to be luck.
- The early level is now too easy. The middle one is about even, and the late one is the next target.

## Limits
- The standard error is about 8 points against KataGo middle, and 6 in the direct match.
- One training per start. Another seed could change the order.
- The comparison isn't equal in total work: the 5x5 network had already learned from about 5 minutes of 5x5 games.
- White wins more of the games against KataGo middle, so komi 9.5 may favour White. Each player has each colour in half of the games.
