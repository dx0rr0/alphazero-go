"""How big should the network be? Trains nine sizes on the same games. See README.md for the results.

Run with: uv run python experiments/06_network_size/generate.py   (once, makes games.pt)
          uv run python experiments/06_network_size/run.py
"""
import random
import statistics
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from alphazero_go.game.gorules import BLACK, WHITE
from alphazero_go.network.network import PolicyValueNet
from alphazero_go.network.policy_player import make_policy_player
from alphazero_go.players.players import make_random_player, play_game
from alphazero_go.search.mcts import make_mcts_player

DATA = Path(__file__).parent / "games.pt"
FILTERS = [4, 16, 32]
LAYERS = [2, 3, 4]
SEEDS = [0, 1]  # each size is trained twice, from different starting weights
EPOCHS = 10  # times it goes through all the training positions
BATCH = 256
LEARNING_RATE = 3e-3
TEST_GAMES = 160  # whole games kept apart: the network never trains on them
MATCH_GAMES = 100  # per trained network and opponent, half with each colour
OPPONENTS = [10, 100]  # simulations per move of the plain MCTS it plays against
TRAINING_THREADS = 8  # up to 4x faster than 1 for the largest network


def losses(network: PolicyValueNet, data: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """How far the percentages are from the shares of visits (0 = identical), and the squared
    error of the value."""
    scores, value = network(data["stones"], data["to_play"], data["passed"])
    # The rules already tell us which moves are illegal, so those get 0% (as they will in a game).
    # The search tried every legal move at least once, so illegal means no visits.
    scores = scores.masked_fill(data["shares"] == 0, -1e9)
    policy_loss = F.kl_div(scores.log_softmax(dim=1), data["shares"], reduction="batchmean")
    return policy_loss, F.mse_loss(value, data["winner"])


def take(data: dict[str, Tensor], rows: Tensor) -> dict[str, Tensor]:
    return {name: values[rows] for name, values in data.items()}


def train(network: PolicyValueNet, data: dict[str, Tensor], test: dict[str, Tensor],
          seed: int) -> tuple[float, list[tuple[float, float]]]:
    """Returns the training seconds and the test losses (policy, value) after each epoch."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    seconds, history = 0.0, []
    for _ in range(EPOCHS):
        start = time.perf_counter()
        for rows in torch.randperm(len(data["stones"]), generator=generator).split(BATCH):
            policy_loss, value_loss = losses(network, take(data, rows))
            optimizer.zero_grad()
            (policy_loss + value_loss).backward()
            optimizer.step()
        seconds += time.perf_counter() - start
        with torch.inference_mode():
            history.append(tuple(loss.item() for loss in losses(network, test)))
    return seconds, history


def wins_without_search(game: int, network: PolicyValueNet, seed: int, simulations: int) -> bool:
    """Does the policy head alone win this game against plain MCTS?"""
    torch.set_num_threads(1)
    rng = random.Random(f"match-{seed}-{game}")
    network_player = make_policy_player(network)
    opponent = make_mcts_player(simulations, make_random_player(rng), rng)
    if game % 2 == 0:
        return play_game(network_player, opponent, 5, 0.5)[0].winner() == BLACK
    return play_game(opponent, network_player, 5, 0.5)[0].winner() == WHITE


def main() -> None:
    torch.set_num_threads(TRAINING_THREADS)
    data = torch.load(DATA)
    game = data.pop("game")
    test = take(data, (game < TEST_GAMES).nonzero().squeeze(1))
    training = take(data, (game >= TEST_GAMES).nonzero().squeeze(1))

    legal = (test["shares"] > 0).float()  # legal moves are the ones with visits
    uniform = legal / legal.sum(dim=1, keepdim=True)
    uniform_loss = (test["shares"] * (test["shares"].clamp_min(1e-9) / uniform.clamp_min(1e-9)).log())
    print(f"{len(training['stones'])} training and {len(test['stones'])} test positions")
    print(f"no network: policy loss {uniform_loss.sum(dim=1).mean():.3f} (same % for every legal move), "
          f"value loss {test['winner'].var(correction=0):.3f} (always the average result)")

    runs: dict[tuple[int, int], list] = {}
    pool = Pool(8)  # only for the matches, so training times aren't disturbed
    for seed in SEEDS:  # every size once per round, so a slow moment doesn't hit one size only
        for filters in FILTERS:
            for layers in LAYERS:
                torch.manual_seed(seed)
                network = PolicyValueNet(filters, layers)
                seconds, history = train(network, training, test, seed)
                runs.setdefault((filters, layers), []).append({
                    "weights": sum(weight.numel() for weight in network.parameters()),
                    "seconds": seconds, "history": history,
                    "wins": [sum(pool.map(partial(wins_without_search, network=network, seed=seed,
                                                  simulations=simulations), range(MATCH_GAMES)))
                             for simulations in OPPONENTS],
                })
                print(f"seed {seed}, {filters} filters, {layers} layers done", flush=True)
    pool.close()

    def mean(values) -> float:
        return statistics.mean(values)

    print("\nfilters layers weights | train s | policy loss (by seed)  | value loss: end, best (epoch) "
          "| wins by seed vs each MCTS")
    for (filters, layers), results in runs.items():
        policy = [run["history"][-1][0] for run in results]
        value_by_epoch = [mean(run["history"][epoch][1] for run in results) for epoch in range(EPOCHS)]
        best = min(range(EPOCHS), key=value_by_epoch.__getitem__)
        print(f"{filters:7} {layers:6} {results[0]['weights']:7} | {mean(r['seconds'] for r in results):7.1f} | "
              f"{mean(policy):.3f} ({', '.join(f'{loss:.3f}' for loss in policy)}) | "
              f"{value_by_epoch[-1]:.3f}, {value_by_epoch[best]:.3f} ({best + 1}) | "
              f"{'; '.join(', '.join(str(r['wins'][i]) for r in results) for i in range(len(OPPONENTS)))}")

    print("\npolicy loss on the test games after 1, 2, 5 and 10 epochs")
    for (filters, layers), results in runs.items():
        curve = [mean(run["history"][epoch - 1][0] for run in results) for epoch in (1, 2, 5, 10)]
        print(f"{filters:7} {layers:6} | " + "  ".join(f"{loss:.3f}" for loss in curve))


if __name__ == "__main__":
    main()
