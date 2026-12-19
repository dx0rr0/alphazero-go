# 1. Random vs random

**Question:** with two random players, who wins at each komi?

**Setup:** 2,000 games on 5x5 for each komi, seed 0. Both komi values see the same games.

```
uv run python experiments/01_random_vs_random/run.py
```

## Result
| Komi | White wins | Black wins |
|---|---|---|
| 24.5 | 96.8% | 3.2% |
| 0.5 | 48.2% | 51.8% |

Games last 38 moves on average (2 to 155).

## Takeaway
Komi 0.5 is close to fair between weak players, so matches use it: a better player has room to show it. At komi 24.5, White wins almost regardless of how it plays.
