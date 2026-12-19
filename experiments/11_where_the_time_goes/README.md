# 11. Where does the time of a move go?

**Question:** which part of the search should be made faster first? And how fast can it be in Python?

**Setup:** the 190 positions of 4 games, 100 simulations on each, with the 2-layer network of experiment 8. One process, one thread, nothing else running. The laptop's speed changes from one second to the next, so everything is measured 7 times: the numbers are the median, and the fastest and slowest run.

```
uv run python experiments/11_where_the_time_goes/measure.py   # about 2 minutes
```

## Before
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

## After: the same moves, 7 to 10 times faster

```
uv run python experiments/11_where_the_time_goes/faster.py   # about 2 minutes
```

| 100 simulations | 2 layers | 4 layers |
|---|---|---|
| Readable search | 26.3 ms | 31.8 ms |
| **Fast search, every move from scratch** | **3.8 ms** | **6.0 ms** |
| **Fast search, remembering the game** | **2.5 ms** | **3.9 ms** |

In all 351 positions, both searches visited every move the same number of times. 80 games of self-play with 8 processes take 2.7 s instead of 27 s, and they are the same games.

What changed, in `fast_network.py`, `fast_rules.py` and `fast_search.py`:
- **The network in NumPy.** For one 5x5 board, most of PyTorch's time goes on preparing each operation. 24 µs per position instead of 109, counting the preparation of the input.
- **The stones of each colour are the bits of one integer**, so one operation moves all of them at once.
- **Fewer checks:** no suicide check next to an empty point, and no ko check until something has been captured.
- **A position is created only when the search goes there.**
- **Only the likeliest untried move competes:** they all start at the same value, so the others can't win.
- **Positions already judged are remembered** during the game.

In the [ratings](../../ratings/), with 0.25 seconds per move, the same networks gain about 150 to 180 Elo points.
