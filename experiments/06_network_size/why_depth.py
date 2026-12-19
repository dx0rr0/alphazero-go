"""Why did 4 layers do worse than 2? Compares the error on the positions it trained on with the
error on the test games, for longer training, and with "skip connections" in the deep network.

- bad on both: it hasn't learned enough yet (or the training can't find good weights)
- good on training, bad on test: it memorized instead of learning

Run with: uv run python experiments/06_network_size/why_depth.py   (needs games.pt)
"""
import torch
from torch import nn

import run
from alphazero_go.network.network import PolicyValueNet

CHECKPOINTS = (10, 40)  # passes over the training positions


class Skip(nn.Module):
    """A convolution that adds its result to its input instead of replacing it."""

    def __init__(self, convolution: nn.Conv2d):
        super().__init__()
        self.convolution = convolution

    def forward(self, features):
        return features + self.convolution(features)


def with_skips(network: PolicyValueNet) -> PolicyValueNet:
    for index in range(2, len(network.convolutions), 2):  # every convolution but the first
        network.convolutions[index] = Skip(network.convolutions[index])
    return network


def main() -> None:
    torch.set_num_threads(run.TRAINING_THREADS)
    data = torch.load(run.DATA)
    game = data.pop("game")
    test = run.take(data, (game < run.TEST_GAMES).nonzero().squeeze(1))
    training = run.take(data, (game >= run.TEST_GAMES).nonzero().squeeze(1))
    print("network, seed, passes: policy error training / test, value error training / test")
    for name, layers, skips in [("2 layers", 2, False), ("4 layers", 4, False), ("4 layers + skips", 4, True)]:
        for seed in run.SEEDS:
            for epochs in CHECKPOINTS:
                torch.manual_seed(seed)
                network = PolicyValueNet(32, layers)
                run.EPOCHS = epochs
                run.train(with_skips(network) if skips else network, training, test, seed)
                with torch.inference_mode():
                    (policy, value), (test_policy, test_value) = (
                        run.losses(network, positions) for positions in (training, test))
                print(f"{name:16} {seed} {epochs:2}: {policy:.4f} / {test_policy:.4f}, "
                      f"{value:.3f} / {test_value:.3f}", flush=True)


if __name__ == "__main__":
    main()
