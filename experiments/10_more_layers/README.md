# 10. Can a bigger network take over?

**Question:** most of the training time goes on playing. Can a new network with 4 layers learn from the games a 2-layer network already played, instead of starting from zero? And is it better than a new 2-layer network that studies the same cards?

**Setup:** the cards are the last 10 iterations of experiment 8's self-play: 360 games to study (15,156 positions, each in its 8 versions) and 40 whole games kept apart. New networks with 2 and 4 layers study them for 2,000 steps of 256 cards, twice per size with different starting weights (seeds 0 and 1). No new games are played for training. Matches have 200 games, half with each colour, komi 24.5, and 100 simulations per move for both players.

```
uv run python experiments/10_more_layers/run.py   # about 10 minutes, after experiment 9
```

## Result

| Match | Seed 0 | Seed 1 | Total |
|---|---|---|---|
| **4 layers** against 2 layers | 113 of 200 | 127 of 200 | **240 of 400 (60%)** |
| 4 layers against the network that made the cards | 115 of 200 | 119 of 200 | 234 of 400 (58%) |
| 2 layers against the network that made the cards | 127 of 200 | 98 of 200 | 225 of 400 (56%) |

| Network | Study time | Policy error: studied / kept apart | Value error: studied / kept apart | Value with two eyes (right: -1) |
|---|---|---|---|---|
| 2 layers, seed 0 | 15 s | 0.169 / 0.184 | 0.385 / 0.425 | +0.54 |
| 2 layers, seed 1 | 13 s | 0.171 / 0.188 | 0.431 / 0.476 | +0.87 |
| 4 layers, seed 0 | 24 s | 0.153 / 0.171 | 0.345 / 0.431 | +0.28 |
| 4 layers, seed 1 | 23 s | 0.158 / 0.174 | 0.347 / 0.422 | +0.16 |

"Two eyes" is the position from [experiment 9](../09_two_eyes/).

## Takeaways
- **A bigger network can take over.** After 24 s of study it plays at least as well as the network that needed 5 minutes of self-play to make the cards.
- **4 layers beat 2 with both seeds,** by a small margin: 60% is about 70 Elo points.
- **It didn't memorize as in experiment 6.** On games it hadn't studied, its policy error was lower than with 2 layers, and its value error was similar.
- **The two eyes are still wrong** with every network. More layers alone didn't fix it.

## Limits
- Two starts per size, and luck matters: the two 2-layer networks won 127 and 98 games against the same opponent.
- Every player used 100 simulations. In experiment 6, one look at the board took about 1.5 times longer with 4 layers, so with equal time the advantage would be smaller.
- It wasn't tested whether the 4-layer network keeps improving when it plays itself.
