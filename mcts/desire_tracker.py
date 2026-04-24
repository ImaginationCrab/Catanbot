"""
Desire and surplus tracking for Catan trading decisions.

compute_desires(state, color, hand_tracker)
    Per-resource desire in [0, 1].  Answers: "how badly does this player need
    each resource right now?"  Weighted by proximity to each viable build goal.

compute_surplus(state, color, hand_tracker)
    Per-resource surplus in [0, 1].  Answers: "how freely can this player give
    each resource away?"  A resource is surplus when the player holds more of it
    than any of their current build goals requires.

trade_mutual_benefit(state, proposer, acceptor, give, receive, hand_tracker)
    Score a proposed player-to-player trade for mutual benefit.

For own desires: use hand_tracker=None (actual hand is known).
For opponent desires: pass the shared HandTracker — it has near-perfect hand
estimates (only blind spot is robber steals between other players).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from data.enums import BuildingType, Resource
from data.state import CatanState
from mcts.actions import SETTLEMENT_COST, CITY_COST, ROAD_COST, DEV_CARD_COST

if TYPE_CHECKING:
    from trade_mcts.hand_tracker import HandTracker


# All build goals with their costs (Resource-keyed dicts)
_ALL_GOALS: list[tuple[str, dict]] = [
    ("settlement", SETTLEMENT_COST),
    ("city",       CITY_COST),
    ("dev_card",   DEV_CARD_COST),
    ("road",       ROAD_COST),
]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_hand(
    state: CatanState,
    color: int,
    hand_tracker: Optional["HandTracker"],
) -> dict[int, float]:
    """Return hand as {resource_int: count}, using tracker means for opponents."""
    if hand_tracker is not None:
        dist = hand_tracker.get_hand_distribution(color)
        return {int(r): dist.get(int(r), (0.0, 0.0))[0] for r in Resource}
    return {int(r): state.players[color].resource_counts.get(int(r), 0) for r in Resource}


def _viable_goals(state: CatanState, color: int) -> list[tuple[str, dict]]:
    """Return build goals that are structurally achievable for this player."""
    player = state.players[color]
    goals = []
    if player.settlements_remaining > 0:
        goals.append(("settlement", SETTLEMENT_COST))
    if player.cities_remaining > 0 and any(
        owner == color and btype == BuildingType.SETTLEMENT
        for _, (owner, btype) in state.corner_buildings.items()
    ):
        goals.append(("city", CITY_COST))
    if state.bank_dev_cards:
        goals.append(("dev_card", DEV_CARD_COST))
    if player.roads_remaining > 0:
        goals.append(("road", ROAD_COST))
    return goals


# ── Public API ────────────────────────────────────────────────────────────────

def compute_desires(
    state: CatanState,
    color: int,
    hand_tracker: Optional["HandTracker"] = None,
) -> dict[int, float]:
    """
    Per-resource desire in [0, 1].  1.0 = most critically needed resource.

    Weighted across viable build goals by proximity: goals with smaller total
    deficit get higher weight so the player naturally focuses on what's closest
    to completion.
    """
    hand = _get_hand(state, color, hand_tracker)
    goals = _viable_goals(state, color)
    if not goals:
        return {int(r): 0.0 for r in Resource}

    weighted: dict[int, float] = {}
    total_w = 0.0
    for _, cost in goals:
        deficit_total = sum(
            max(0.0, c - hand.get(int(r), 0.0)) for r, c in cost.items()
        )
        w = 1.0 / (1.0 + deficit_total)
        total_w += w
        for r, c in cost.items():
            ri = int(r)
            need = max(0.0, c - hand.get(ri, 0.0))
            weighted[ri] = weighted.get(ri, 0.0) + w * need

    desires = {ri: v / total_w for ri, v in weighted.items()}
    max_d = max(desires.values(), default=0.0)
    if max_d > 0.0:
        desires = {ri: v / max_d for ri, v in desires.items()}
    for r in Resource:
        desires.setdefault(int(r), 0.0)
    return desires


def compute_surplus(
    state: CatanState,
    color: int,
    hand_tracker: Optional["HandTracker"] = None,
) -> dict[int, float]:
    """
    Per-resource surplus in [0, 1].  1.0 = large excess the player can freely give.

    A resource is surplus when the player holds more than any single build goal
    requires.  Resources that are needed by at least one goal score 0.
    """
    hand = _get_hand(state, color, hand_tracker)
    goals = _viable_goals(state, color)

    surplus: dict[int, float] = {}
    for r in Resource:
        ri = int(r)
        held = hand.get(ri, 0.0)
        max_needed = max((cost.get(r, 0) for _, cost in goals), default=0)
        surplus[ri] = max(0.0, held - max_needed)

    max_s = max(surplus.values(), default=0.0)
    if max_s > 0.0:
        surplus = {ri: v / max_s for ri, v in surplus.items()}
    else:
        surplus = {int(r): 0.0 for r in Resource}
    return surplus


def trade_mutual_benefit(
    state: CatanState,
    proposer: int,
    acceptor: int,
    give: dict[int, int],
    receive: dict[int, int],
    hand_tracker: Optional["HandTracker"] = None,
) -> float:
    """
    Score a proposed trade from the proposer's perspective for mutual benefit.
    Returns a value roughly in [0, 4]; higher = more mutually beneficial.

    give/receive are from the proposer's perspective.
    hand_tracker is used for the acceptor's hand estimate.
    """
    prop_desires = compute_desires(state, proposer)
    prop_surplus = compute_surplus(state, proposer)
    acc_desires  = compute_desires(state, acceptor, hand_tracker)
    acc_surplus  = compute_surplus(state, acceptor, hand_tracker)

    # Proposer gains desired resources
    prop_gain    = sum(prop_desires.get(r, 0.0) * n for r, n in receive.items())
    # Proposer gives away surplus (low pain)
    prop_give_ok = sum(prop_surplus.get(r, 0.0) * n for r, n in give.items())
    # Acceptor gains desired resources (likelihood they accept)
    acc_gain     = sum(acc_desires.get(r, 0.0) * n for r, n in give.items())
    # Acceptor gives away their surplus (low pain for them)
    acc_give_ok  = sum(acc_surplus.get(r, 0.0) * n for r, n in receive.items())

    return prop_gain + prop_give_ok + acc_gain + acc_give_ok
