# 6. How big should the network be?

**Question:** how many filters and how many layers does the 5x5 network need?

**Setup:** plain MCTS (100 simulations, c = 0.7, rollout A, komi 0.5) played 800 games against itself: 24,370 positions. Nine sizes learned to predict its share of visits (policy) and the final result (value). 640 games were for training and 160 for testing. Each size was trained twice, from different starting weights, for 10 passes over the training positions.

Each trained network then played **without any search**: one look at the board, then its favourite legal move. It played 100 games against plain MCTS with 10 simulations, and 100 against MCTS with 100 simulations, the player it learned from. Komi 0.5, half the games with each colour.

```
uv run python experiments/06_network_size/generate.py   # about 6 minutes, makes games.pt
uv run python experiments/06_network_size/run.py        # about 10 minutes
uv run python experiments/06_network_size/latency.py    # a few seconds
```

## Result
Wins out of 100, one number per training run. Time is for one position, on one CPU thread.

| Filters | Layers | Weights | Wins vs MCTS 10 | Wins vs MCTS 100 | Training | Time alone | Time in a batch of 64 |
|---|---|---|---|---|---|---|---|
| 4 | 2 | 317 | 42, 95 | 15, 75 | 5.5 s | 0.075 ms | 0.005 ms |
| 4 | 3 | 465 | 60, 6 | 30, 0 | 5.3 s | 0.085 ms | 0.006 ms |
| 4 | 4 | 613 | 45, 0 | 23, 0 | 5.9 s | 0.095 ms | 0.007 ms |
| 16 | 2 | 2,969 | 97, 99 | 70, 84 | 4.9 s | 0.078 ms | 0.007 ms |
| 16 | 3 | 5,289 | 98, 99 | 83, 87 | 6.0 s | 0.093 ms | 0.009 ms |
| 16 | 4 | 7,609 | 98, 93 | 73, 74 | 7.1 s | 0.108 ms | 0.012 ms |
| **32** | **2** | 10,537 | 100, 99 | **89, 89** | 5.6 s | 0.086 ms | 0.010 ms |
| 32 | 3 | 19,785 | 98, 100 | 86, 83 | 7.6 s | 0.108 ms | 0.015 ms |
| 32 | 4 | 29,033 | 98, 90 | 78, 67 | 9.3 s | 0.131 ms | 0.020 ms |

For comparison, plain MCTS with 100 simulations needs about 60 ms for its first move.

## Takeaways
- **The network beats its teacher without searching.** The likely reason: each search is noisy and starts from zero, while the network averages what thousands of searches found in similar positions.
- **4 filters are too few.** The result depends mostly on the random starting weights.
- **4 layers were worse than 2 or 3 here,** even though only 4 let A1 see E5. With 10 passes and this little data, the extra depth didn't pay off. Longer training was not tested.
- **32 filters and 2 layers had the most wins,** but its lead over 32x3 and 16x3 is 4 to 5 games in 100, within the noise.
- **Width is cheap:** going from 4 to 32 filters costs about 15% more time with 2 layers. **Batches are the big saving:** 64 positions at once cost 6 to 15 times less per position.

## Why did 4 layers do worse?
`why_depth.py` (about 5 minutes) compares the error on the positions it trained on with the error on the test games. 32 filters, average of two training runs; lower is better.

| Layers | Passes | Policy: training / test | Value: training / test |
|---|---|---|---|
| 2 | 10 | 0.1305 / 0.1341 | 0.48 / 0.63 |
| 4 | 10 | 0.1337 / 0.1367 | 0.33 / 0.73 |
| 2 | 40 | 0.1299 / 0.1349 | 0.30 / 0.66 |
| 4 | 40 | 0.1310 / 0.1374 | 0.11 / 0.88 |

- **Value head: it memorized.** The deep network knows the results of its training games almost perfectly, and gets worse on new games. There are only 640 results to learn from.
- **Policy head: it learned more slowly.** After 10 passes it was behind even on its own training positions. With 40 passes it nearly caught up there, but not on the test games.
- Skip connections, the usual help for deep networks, lowered the training error but not the test error.
- So the likely limit here is the number of games, not the size of the network. Not tested: the same comparison with more games.

## Limits
- Two training runs per size, at komi 0.5. Self-play may need a different size.
- The policy loss (distance to the shares of visits) barely separates the sizes: 0.134 to 0.140, against 0.142 for giving every legal move the same percentage. With 100 simulations the visits are spread out, so this number says much less than the matches.
- Larger networks start to memorize the results: for 32x4, the value error on the test games was lowest after 6 passes (0.62) and then rose to 0.73.
