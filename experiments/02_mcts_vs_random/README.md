# 2. MCTS vs random

**Question:** does plain MCTS beat a random player?

**Setup:** 100 games per row, 5x5, komi 0.5, half the games with each colour. ± is one standard error. MCTS uses c = 1.4 and rollout A.

```
uv run python experiments/02_mcts_vs_random/run.py
```

## Result
| Simulations per move | MCTS wins |
|---|---|
| 10 | 72% ± 4.5 |
| 100 | 99% ± 1.0 |

## Takeaway
Yes, easily. With 10 simulations, not even every first move gets tried once. At 99% the random player is too weak to measure further progress, so later experiments play MCTS against MCTS.
