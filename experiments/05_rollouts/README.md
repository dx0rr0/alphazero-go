# 5. Smarter random games

**Question:** do smarter random games (rollouts) make MCTS stronger?

**Setup:** rollout C against rollout A, 100 games, 100 simulations and c = 1.4 for both, 5x5, komi 0.5, half the games with each colour. ± is one standard error.

```
uv run python experiments/05_rollouts/run.py
```

## Result
| Rollout | Wins against A | Time per move |
|---|---|---|
| B: pass only when forced | not played | games last about 1,560 moves instead of 40 |
| C: B, but never fill your own eye | 65% ± 4.8 | 1.7x |

## Takeaway
C is stronger per simulation but slower, so it is about as good as giving A the same extra time. A stays the default.
