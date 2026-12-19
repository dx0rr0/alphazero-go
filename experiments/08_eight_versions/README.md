# 8. Do turned and mirrored positions help?

**Question:** self-play is the slow part of training. Go has no up, down, left or right, so every position can be turned 4 ways and mirrored: 8 true positions from one. Does studying all 8 make a stronger network?

**Setup:** the same training as [experiment 7](../07_first_training/) with 100 simulations per move (5 minutes from zero, same starting weights), but every position is studied in its 8 versions. The number of positions studied per iteration is the same: 100 handfuls of 256. Repeated positions stay.

The network plays 200 games against experiment 7's network at several points of the training, half with each colour, komi 24.5, 100 simulations each.

```
uv run python experiments/08_eight_versions/run.py          # about 10 minutes, after experiment 7
uv run python experiments/08_eight_versions/same_games.py   # about 6 minutes
```

## Result
Wins of 200 for the network that studied the 8 versions; 100 would mean no difference.

| After the same number of games | 120 | 240 | 520 | 800 |
|---|---|---|---|---|
| Wins | 105 | 117 | **153** | **150** |

| After the same minutes | 0.6 | 1.25 | 2.5 | 5 |
|---|---|---|---|---|
| Wins | 105 | 28 | 103 | **126** |
| Iterations, with vs without | 3 vs 3 | 4 vs 6 | 10 vs 13 | 20 vs 24 |

The two tables differ because the laptop was slower during this run, above all in the first minute: it finished 20 iterations in 5 minutes, against 24. The 8 versions are not the cause: turning 15,000 positions takes 0.015 s, and studying takes the same time. So the first table is the fairer one.

The policy head's percentages for the first move, after training:

```
          without                           with the 8 versions
     A    B    C    D    E             A    B    C    D    E
5   0.3  1.0  1.4  0.7  0.5       5   0.5  0.8  1.2  0.8  0.4
4   0.6  3.0  5.1  0.9  0.5       4   0.7  3.4  8.4  2.8  0.8
3   1.1  6.1 63.3  3.6  0.9       3   1.2  8.8 40.6  8.2  1.2
2   0.6  1.8  3.9  1.9  0.4       2   1.0  3.2  7.6  2.7  1.0
1   0.4  0.5  0.6  0.4  0.2       1   0.6  1.1  1.2  0.8  0.5
```

## Takeaways
- **It helps, almost for free:** about 75% of the games after the same amount of self-play, and 63% after the same minutes even with a slower laptop.
- **It treats equal moves more equally.** C4, B3, D3 and C2 are the same first move seen from different sides. They went from 3.6-6.1% to 7.6-8.8%.
- **Early on it doesn't matter.** After 120 games the two networks are equal, and Black wins nearly every game: both still believe that Black always wins.
- **Small differences in training time matter a lot at the start.** After 1.25 minutes the new network had 2 iterations less and won only 28 of 200.

## Limits
- One training run per option. Part of the difference can be luck.
- The same-games table was added after seeing that the two runs had different speeds.
- Of the last 200 games, 183 to 187 were different, so the results are a bit less certain than 200 separate games would be.
