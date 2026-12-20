# 12. Can a 5x5 network play 7x7?

**Question:** no layer of the network depends on the board size, so it can run on 7x7 without any training there. Does what it learned on 5x5 help?

**Setup:** the first of the [5x5 ratings](../../ratings/) (4 layers, seed 0, trained only on 5x5 at komi 24.5) plays on 7x7 with the fast search and 0.25 seconds per move. Komi 9.5, half of the games with each colour, the first 6 moves drawn in proportion to their visits. 8 games at once.

```
uv run python experiments/12_first_7x7/run.py   # about 10 minutes, after experiment 10
```

## Result

| Opponent | Seconds per move | Simulations per move: network / opponent | Wins of the network |
|---|---|---|---|
| Plain MCTS | 0.25 | 1,413 / 80 | **40 of 40** |
| Untrained network, same size and search | 0.25 | 1,360 / 6,669 | **40 of 40** |
| Plain MCTS | 2.5 | 1,031 / 751 | **24 of 24** |

## Takeaways
- **What it learned on 5x5 works on 7x7.** The untrained network has the same search and more simulations, and it lost every game, so it isn't only the speed.
- As Black, the network captured every white stone in all 52 games.
- **These opponents are too weak** to measure progress on 7x7: they can't tell a good network from a better one.

## Limits
- All the opponents are weak, so this doesn't say that the network plays 7x7 well.
- Three games ended in 4 moves or fewer and one in 10, by two passes. They say little about strength.
- One network and one komi. With perfect play, 7x7 is believed to be 9 points for Black, so 9.5 favours White.
