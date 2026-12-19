# 3. Scaling

**Question:** how much stronger does more thinking make MCTS?

**Setup:** 100 games per row against a baseline of 100 simulations (both c = 1.4, rollout A), 5x5, komi 0.5, half the games with each colour. ± is one standard error.

```
uv run python experiments/03_scaling/run.py
```

## Result
| Simulations per move | Wins against baseline | Time per move |
|---|---|---|
| 200 | 71% ± 4.5 | 2.0x |
| 400 | 87% ± 3.4 | 4.2x |

## Takeaway
More thinking clearly helps, and costs time in proportion.
