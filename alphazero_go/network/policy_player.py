"""A player that uses only the policy head: one look at the board, no search."""
import torch

from alphazero_go.game.gorules import PASS, GameState, Point
from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.players.players import Player


def make_policy_player(network: PolicyValueNet) -> Player:
    """Always plays the legal move with the highest score."""
    def policy_player(state: GameState) -> Point:
        with torch.inference_mode():
            scores = network(*encode([state]))[0][0].tolist()
        # Pass is the last score and PASS is -1, so scores[PASS] is the right one.
        assert PASS == -1
        return max(state.legal_moves(), key=lambda move: scores[move])
    return policy_player
