"""The same answers as PolicyValueNet, much faster for one position at a time.

PyTorch spends most of a small call on preparation, and it pays that for each of about 15
operations. Here one position needs 7, and each does more:

- The first layer and the last step are sums of "input x weight", so each becomes a single
  multiplication by a matrix worked out in advance.
- In the layers between, the 9 points that each point looks at are collected with a fixed list.

Only for playing: the weights are copied, so a network that keeps studying needs a new copy.
"""
import copy
import math

import numpy as np
import torch
from threadpoolctl import ThreadpoolController
from torch import Tensor

from alphazero_go.network.network import PolicyValueNet


class FastNetwork:
    """The input is one integer, with a bit per question: is there a black stone on each point?
    A white one? (as in fast_rules.py) Is it White's turn? Did the opponent just pass?"""

    def __init__(self, network: PolicyValueNet, size: int):
        # One process plays one game, so several threads would only get in each other's way.
        ThreadpoolController().select(internal_api="openblas").limit(limits=1)
        points, filters = size * size, network.filters
        network = copy.deepcopy(network).double()  # the preparation is done with extra decimals
        with torch.no_grad():
            self.first = first_layer(network, size)
            self.last, self.last_bias = last_step(network, size)
        self.input_bytes = self.first.shape[0] // 8
        self.middle = []
        for layer in list(network.convolutions)[2::2]:  # every second one is a ReLU
            weights = layer.weight.permute(2, 3, 1, 0).reshape(9 * filters, filters)
            self.middle.append((as_array(weights), as_array(layer.bias)))
        self.looks_at = np.array(points_around(size)).ravel()

        # Reused in every call, so no memory is reserved while playing. The extra row stays at 0:
        # it's the empty border around the board.
        self.features = np.zeros((points + 1, filters), np.float32)
        self.board = self.features[:points]
        self.flat = self.board.reshape(-1)
        self.around = np.zeros((points * 9, filters), np.float32)
        self.around_by_point = self.around.reshape(points, 9 * filters)

    def __call__(self, position: int) -> list[float]:
        """The score of every point, then of passing, then the value (+1 = Black wins)."""
        position |= 1 << (8 * self.input_bytes - 1)  # always on: the part that no stone changes
        bits = np.unpackbits(np.frombuffer(position.to_bytes(self.input_bytes, "little"), np.uint8),
                             bitorder="little").astype(np.float32)
        np.dot(bits, self.first, out=self.flat)
        np.maximum(self.flat, 0, out=self.flat)
        for weights, bias in self.middle:
            self.features.take(self.looks_at, axis=0, out=self.around, mode="clip")
            np.dot(self.around_by_point, weights, out=self.board)
            np.add(self.board, bias, out=self.board)
            np.maximum(self.board, 0, out=self.board)
        answers = (np.dot(self.flat, self.last) + self.last_bias).tolist()
        answers[-1] = math.tanh(answers[-1])
        return answers


def as_array(weights: Tensor) -> np.ndarray:
    return np.ascontiguousarray(weights.detach().numpy(), dtype=np.float32)


def first_layer(network: PolicyValueNet, size: int) -> np.ndarray:
    """What each bit of the input adds to the first layer: switch them on one at a time."""
    points = size * size
    stones = torch.zeros(2 * points + 3, points, dtype=torch.long)
    stones[range(points), range(points)] = 1  # a black stone
    stones[range(points, 2 * points), range(points)] = -1  # a white one
    to_play = torch.ones(len(stones), dtype=torch.float64)
    to_play[2 * points] = -1
    passed = torch.zeros(len(stones), dtype=torch.float64)
    passed[2 * points + 1] = 1
    layer = network.convolutions[0]
    outputs = layer(network.prepare(stones.view(-1, size, size), to_play, passed))
    outputs = outputs.permute(0, 2, 3, 1).flatten(1)  # point by point, with its filters together
    nothing = outputs[-1]  # empty board, Black to play
    rows = 8 * math.ceil((len(stones)) / 8)  # whole bytes
    result = torch.zeros(rows, outputs.shape[1], dtype=torch.float64)
    result[:len(stones) - 1] = outputs[:-1] - nothing
    result[-1] = nothing
    return as_array(result)


def last_step(network: PolicyValueNet, size: int) -> tuple[np.ndarray, np.ndarray]:
    """From the last layer to the answers: what each number adds to each answer, and the start."""
    points, filters = size * size, network.filters
    weights = torch.zeros(points, filters, points + 2, dtype=torch.float64)
    weights[range(points), :, range(points)] = network.move_head.weight.view(filters)
    weights[:, :, points] = network.pass_head.weight[0] / points  # of the average over the board
    weights[:, :, points + 1] = network.value_head.weight[0] / points
    bias = torch.cat([network.move_head.bias.expand(points), network.pass_head.bias, network.value_head.bias])
    return as_array(weights.view(points * filters, points + 2)), as_array(bias)


def points_around(size: int) -> list[list[int]]:
    """For each point, the 3x3 square around it. Outside the board is the point size * size."""
    def number(row: int, column: int) -> int:
        inside = 0 <= row < size and 0 <= column < size
        return row * size + column if inside else size * size
    return [[number(row + down, column + right) for down in (-1, 0, 1) for right in (-1, 0, 1)]
            for row in range(size) for column in range(size)]
