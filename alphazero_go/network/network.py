"""The policy/value network.

    stones --embedding--+
    whose turn ---------+--> 3x3 convolutions --> `filters` numbers per point
    opponent passed? ---+                            |                |
                                              each point's own     average over
                                                 numbers          the whole board
                                                     |             |         |
                                               a score per move   pass     value

No layer depends on the board size, so the same weights run on 5x5 and on 7x7.
"""
from pathlib import Path

import torch
from torch import Tensor, nn

from alphazero_go.game.gorules import GameState

EMBEDDING_SIZE = 2  # numbers learned for each of the three values: white, empty, black


class PolicyValueNet(nn.Module):
    def __init__(self, filters: int = 32, layers: int = 2):  # sizes: experiments/06
        super().__init__()
        self.filters, self.layers = filters, layers
        self.embedding = nn.Embedding(3, EMBEDDING_SIZE)
        convolutions = []
        inputs = EMBEDDING_SIZE + 2  # plus whose turn it is and whether the opponent just passed
        for _ in range(layers):
            # padding=1 adds an empty border, so the board keeps its size
            convolutions += [nn.Conv2d(inputs, filters, kernel_size=3, padding=1), nn.ReLU()]
            inputs = filters
        self.convolutions = nn.Sequential(*convolutions)
        self.move_head = nn.Conv2d(filters, 1, kernel_size=1)
        self.pass_head = nn.Linear(filters, 1)
        self.value_head = nn.Linear(filters, 1)

    def prepare(self, stones: Tensor, to_play: Tensor, passed: Tensor) -> Tensor:
        """The input of the first layer: a few numbers per point."""
        batch, size, _ = stones.shape
        board = self.embedding(stones + 1).permute(0, 3, 1, 2)  # -1, 0, 1 -> rows 0, 1, 2
        turn_grid = to_play.view(batch, 1, 1, 1).expand(batch, 1, size, size)
        passed_grid = passed.view(batch, 1, 1, 1).expand(batch, 1, size, size)
        return torch.cat([board, turn_grid, passed_grid], dim=1)

    def forward(self, stones: Tensor, to_play: Tensor, passed: Tensor) -> tuple[Tensor, Tensor]:
        """Takes a batch of positions, as encode() makes them.

        Returns the scores of every move, with pass last (softmax turns them into
        percentages), and the value from -1 to +1, where +1 means Black wins.
        """
        features = self.convolutions(self.prepare(stones, to_play, passed))

        move_scores = self.move_head(features).flatten(1)  # one per point
        whole_board = features.mean(dim=(2, 3))
        pass_score = self.pass_head(whole_board)
        value = torch.tanh(self.value_head(whole_board)).squeeze(1)
        return torch.cat([move_scores, pass_score], dim=1), value


def encode(states: list[GameState]) -> tuple[Tensor, Tensor, Tensor]:
    """What the network sees: the stones (1 Black, -1 White, 0 empty), whose turn it is
    (1 or -1), and whether the opponent just passed (1 or 0)."""
    size = states[0].board.size
    stones = torch.tensor([state.board.points for state in states]).view(-1, size, size)
    to_play = torch.tensor([state.to_play for state in states], dtype=torch.float32)
    passed = torch.tensor([state.passes > 0 for state in states], dtype=torch.float32)
    return stones, to_play, passed


def save_network(network: PolicyValueNet, path: Path | str) -> None:
    torch.save({"filters": network.filters, "layers": network.layers,
                "weights": network.state_dict()}, path)


def load_network(path: Path | str) -> PolicyValueNet:
    saved = torch.load(path)
    network = PolicyValueNet(saved["filters"], saved["layers"])
    network.load_state_dict(saved["weights"])
    return network
