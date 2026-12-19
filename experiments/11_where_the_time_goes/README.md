# 11. Where does the time of a move go?

**Question:** which part of the search should be made faster first?

**Setup:** the 190 positions of 4 games, 100 simulations on each, with the 2-layer network of experiment 8. One process, one thread, nothing else running. The laptop's speed changes from one second to the next, so everything is measured 7 times: the numbers are the median, and the fastest and slowest run.

```
uv run python experiments/11_where_the_time_goes/measure.py   # about 2 minutes
```

## Result
One move takes **27 ms** (25.5 to 84.7).

| Part | ms | Share |
|---|---|---|
| **Network: the layers** | 11.4 | **40%** |
| Rules: find the legal moves | 6.4 | 23% |
| Rules: create the next boards | 4.6 | 16% |
| Everything else | 3.3 | 12% |
| Network: prepare its input | 1.1 | 4% |
| Search: choose where to go | 1.0 | 4% |

- **The network and the rules cost about the same** (12.5 and 11.0 ms), so making only one of them faster can't even halve the time.
- **Most boards are wasted:** a move stores 922 boards and visits 95 of them.
- Inside the rules, almost all the time goes on following groups of stones to count their liberties (`group_and_liberties`) and on listing neighbours (`neighbors`).
