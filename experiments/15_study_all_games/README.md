# 15. Study all the games we have?

**Question:** the 7x7 network that started from zero gets 5 more minutes. Should it study only its own recent games, or every game we have saved?

**Setup:** two versions continue from the same network, the one from zero of [experiment 14](../14_training_7x7/). Each gets 5 more minutes of playing and studying on the laptop's CPU.

| Version | Cards it studies | Study steps per round | New games in 5 minutes |
|---|---|---|---|
| Own recent games | From its last 400 games; older ones are forgotten | 100 | 1,320 |
| All games | The same 400, plus 400 from the network that started from 5x5, plus all the new ones | 200 | 960 |

Then they play with 0.25 seconds per move for every player.

```
uv run python experiments/15_study_all_games/run.py train      # about 12 minutes, after experiment 14
uv run python experiments/15_study_all_games/run.py play       # about 20 minutes, needs KataGo (see experiment 13)
uv run python experiments/15_study_all_games/margins.py        # a few seconds
```

## Result

| Network | Against KataGo middle | Against KataGo late |
|---|---|---|
| From zero, before these 5 minutes | 19 of 40 (48%) | not played |
| Own recent games | 45 of 80 (56%) | 0 of 40 |
| **All games** | **51 of 80 (64%)** | 0 of 40 |
| From 5x5, 5 minutes (experiment 14) | 25 of 40 (63%) | 0 of 40 |

Direct matches of "all games": 46 of 80 (58%) against "own recent games", and 49 of 80 (61%) against the one from 5x5.

In most games against KataGo late, our network ends **without a single point**: 38 of 40 (own recent games), 33 of 40 (all games) and 34 of 40 (from 5x5). Before any 7x7 training it was 35 of 40 (experiment 13).

## Takeaways
- **Studying all the games did better in every comparison,** with 27% fewer new games. Each difference alone could still be luck.
- **KataGo late is still far above us:** 0 of 120 with the new networks. Against it, the training hasn't clearly reduced the games in which we lose the whole board.
- Losing everything means that no group of ours survives. [Experiment 9](../09_two_eyes/) found that the networks misjudge two eyes, the shape that keeps a group alive. That may be the same weakness, but it isn't tested here.

## Limits
- The standard error is about 5 or 6 points in the matches of 80 games, and 8 in those of 40.
- One training per version.
- "All games" changes three things at once: it has another network's games, it forgets nothing, and it studies twice as much per round. This experiment can't tell which one helps.
- Only the last 10 rounds of each earlier training were saved, so "all" means 800 of the 2,520 earlier games.
