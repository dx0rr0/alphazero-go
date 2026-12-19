# 4. Exploration constant c

**Question:** which c in UCB1 makes MCTS strongest?

**Setup:** challenger against c = 1.4, same number of simulations for both, rollout A, 5x5, komi 0.5, half the games with each colour. ± is one standard error.

```
uv run python experiments/04_exploration_c/run.py
```

## Result
| Simulations (both) | c | Wins against c = 1.4 | Games |
|---|---|---|---|
| 100 | 0.3 | 59% ± 4.9 | 100 |
| 100 | 0.7 | 64% ± 3.4 | 200 (68 + 60 wins) |
| 400 | 0.7 | 61.5% ± 3.4 | 200 (53 + 70 wins) |

## Takeaway
c = 0.7 wins at both levels and costs no extra time, so it is the default. Two batches with the same settings gave 53 and 70 wins: 100 games is too few to judge a small improvement.
