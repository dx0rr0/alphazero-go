# 13. Against KataGo on 7x7

**Question:** our 5x5 network won every game on 7x7 in [experiment 12](../12_first_7x7/). Which opponents can beat it, so that we can measure progress?

**Setup:** the same network (4 layers, seed 0, trained only on 5x5) against [KataGo](https://github.com/lightvector/KataGo), a very strong open-source program. Three networks of its smallest kind, from three moments of its training. 7x7, komi 9.5, 0.25 seconds per move and one core for each player, 8 games at once, half of the games with each colour. The same rules as ours (`alphazero_go/players/katago.cfg`).

## Result

| KataGo's network | Simulations per move: ours / KataGo | Our wins | As Black | As White |
|---|---|---|---|---|
| Early (`s938496`) | 927 / 675 | **37 of 40 (93%)** | 19 of 20 | 18 of 20 |
| Middle (`s8982784`) | 1,190 / 340 | **7 of 40 (18%)** | 6 of 20 | 1 of 20 |
| Late (`s95425792`) | 937 / 338 | **0 of 40 (0%)** | 0 of 20 | 0 of 20 |

## Takeaways
- **There is a ladder to climb:** one level below our network, one above it, and one far above.
- **The middle level is the most useful now:** with 18% there is room to see both small and large improvements.
- KataGo wins with fewer simulations, so the difference is in what its networks know, not in the speed.

## Limits
- With 40 games, the standard error is about 4 points for the early level and 6 for the middle one.
- These KataGo networks learned on many board sizes, mostly larger than 7x7, so this isn't their best game. Ours has never trained on 7x7.
- The time is measured per move, so the results depend on this laptop.

## How to get KataGo
It isn't in this repository. Create `engines/katago/` inside this folder's project (next to `alphazero_go/`) and put there:
- `program/`: the contents of `katago-v1.19.0-eigenavx2-windows-x64.zip`, from [KataGo's releases](https://github.com/lightvector/KataGo/releases/tag/v1.19.0).
- `networks/`: `kata1-b6c96-s938496-d1208807.txt.gz`, `kata1-b6c96-s8982784-d2082583.txt.gz` and `kata1-b6c96-s95425792-d14091095.txt.gz`, from [katagotraining.org](https://katagotraining.org/networks/).

```
uv run python experiments/13_katago/run.py   # about 6 minutes, after experiment 10
```
