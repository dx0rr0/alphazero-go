# 10. Can a bigger network take over?

**Question:** most of the training time goes on playing. Can a new network with 4 layers learn from the games a 2-layer network already played, instead of starting from zero? And is it better than a new 2-layer network that studies the same cards?

**Setup:** the cards are the last 10 iterations of experiment 8's self-play: 360 games to study (15,156 positions, each in its 8 versions) and 40 whole games kept apart. New networks with 2 and 4 layers study them for 2,000 steps of 256 cards, twice per size with different starting weights (seeds 0 and 1). No new games are played for training. Matches have 200 games, half with each colour, komi 24.5, and 100 simulations per move for both players.

```
uv run python experiments/10_more_layers/run.py   # about 10 minutes, after experiment 9
uv run python experiments/10_more_layers/memorizing.py   # about 2 minutes, after run.py
uv run python experiments/10_more_layers/equal_time.py   # about 4 minutes, after run.py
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

## Why didn't 4 layers memorize, as in experiment 6?
`memorizing.py` repeats the same training without the 8 versions of each card. Value error (who wins), one number per seed:

| | Studied | Kept apart |
|---|---|---|
| 2 layers, with the 8 versions | 0.385, 0.431 | 0.425, 0.476 |
| 4 layers, with the 8 versions | 0.345, 0.347 | **0.431, 0.422** |
| 2 layers, without | 0.246, 0.360 | 0.499, 0.511 |
| 4 layers, without | 0.131, 0.150 | **0.719, 0.617** |

On the same games, without the 8 versions, 4 layers memorizes again. So the 8 versions are what prevents it here, not only better games. The policy error on games kept apart is also lower with them (4 layers: 0.171 and 0.174, against 0.189 and 0.185).

## With the same thinking time
`equal_time.py` times whole moves, taking turns, on 60 positions. 4 layers took 1.03 to 1.31 times as long as 2 layers (median 1.07), so in the time of 100 simulations with 4 layers, 2 layers gets about 107.

| 4 layers (100 simulations) against 2 layers (107) | Seed 0 | Seed 1 | Total |
|---|---|---|---|
| Wins | 106 of 200 | 119 of 200 | **225 of 400 (56%)** |

The extra layers cost little because most of a move isn't the network: it takes about 65 ms, and 100 looks at the board with 2 layers only about 9 ms (at experiment 6's speed).

## Takeaways
- **A bigger network can take over.** After 24 s of study it plays at least as well as the network that needed 5 minutes of self-play to make the cards.
- **4 layers beat 2 with both seeds,** by a small margin: 60% is about 70 Elo points.
- **With the same thinking time it still wins, by less:** 56%. The drop from 60% is within the noise.
- **It didn't memorize, thanks to the 8 versions.** On games it hadn't studied, its policy error was lower than with 2 layers, and its value error was similar.
- **The two eyes are still wrong** with every network. More layers alone didn't fix it.

## Limits
- Two starts per size, and luck matters: the two 2-layer networks won 127 and 98 games against the same opponent.
- The time ratio was noisy (1.03 to 1.31), so "the same time" is approximate.
- It wasn't tested whether the 4-layer network keeps improving when it plays itself.
