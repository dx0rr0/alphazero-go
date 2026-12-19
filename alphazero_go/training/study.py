"""Study: adjust the network's weights so its answers get closer to the ones on the cards."""
import torch
from torch import Tensor
from torch.nn import functional as F

from alphazero_go.network.network import PolicyValueNet, encode
from alphazero_go.training.self_play import Card

Batch = dict[str, Tensor]


def to_batch(cards: list[Card]) -> Batch:
    """Many cards as tables of numbers, one row per card."""
    stones, to_play, passed = encode([card.state for card in cards])
    shares = torch.tensor([card.visit_shares for card in cards])
    legal = torch.zeros_like(shares, dtype=torch.bool)
    for row, card in enumerate(cards):
        legal[row, card.legal_moves] = True  # PASS is -1, the last column
    return {"stones": stones, "to_play": to_play, "passed": passed, "shares": shares,
            "legal": legal, "winner": torch.tensor([float(card.winner) for card in cards])}


def join(batches: list[Batch]) -> Batch:
    return {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]}


def eight_versions(cards: Batch) -> Batch:
    """Every card turned 4 ways, each also in a mirror. Go has no up, down, left or right, so
    all 8 are true. Whose turn it is, the passes and the winner don't change.

    Repeated cards stay. On a symmetric board the 8 versions have the same stones, but their
    visits are turned, so together they teach equal percentages for equal moves."""
    size = cards["stones"].shape[1]
    points = torch.arange(size * size).view(size, size)
    versions = []
    for board in (points, points.flip(1)):  # flip(1) is the mirror: left and right change places
        for turns in range(4):
            order = board.rot90(turns).flatten()  # which old point lands on each new point
            with_pass = torch.cat([order, torch.tensor([size * size])])  # pass stays last
            versions.append({**cards,
                             "stones": cards["stones"].flatten(1)[:, order].view(-1, size, size),
                             "shares": cards["shares"][:, with_pass],
                             "legal": cards["legal"][:, with_pass]})
    return join(versions)


def losses(network: PolicyValueNet, batch: Batch) -> tuple[Tensor, Tensor]:
    """The two errors. Policy: how far the percentages are from the shares of visits (0 means
    identical). Value: the average squared distance to the result of the game."""
    scores, value = network(batch["stones"], batch["to_play"], batch["passed"])
    scores = scores.masked_fill(~batch["legal"], -1e9)  # the rules already give illegal moves 0%
    policy_loss = F.kl_div(scores.log_softmax(dim=1), batch["shares"], reduction="batchmean")
    return policy_loss, F.mse_loss(value, batch["winner"])


def study(network: PolicyValueNet, optimizer: torch.optim.Optimizer, cards: Batch,
          steps: int, handful: int, generator: torch.Generator) -> None:
    """Each step takes a random handful of cards and corrects the weights a little."""
    for _ in range(steps):
        rows = torch.randint(len(cards["winner"]), (handful,), generator=generator)
        policy_loss, value_loss = losses(network, {name: column[rows] for name, column in cards.items()})
        optimizer.zero_grad()
        (policy_loss + value_loss).backward()  # backprop: both errors push the shared layers
        optimizer.step()


def measure(network: PolicyValueNet, cards: Batch) -> tuple[float, float]:
    """The two errors, without learning anything."""
    with torch.inference_mode():
        policy_loss, value_loss = losses(network, cards)
    return policy_loss.item(), value_loss.item()
