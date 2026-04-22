"""
Action heuristic for Catan MCTS prior computation.

Encodes *invariant* value — facts that hold regardless of dice rolls or
opponent choices.  Used as the initial PUCT prior, biasing early MCTS
exploration toward sensible moves.

Core design principle
---------------------
A move has intrinsic value when it does one or more of:
  1. Enables an immediate build (settlement / city / dev card) that wasn't
     possible before the action.  This is the single strongest signal.
  2. Increases production of a resource the player doesn't produce.
  3. Places a building / road in a location with high expected output.
  4. Moves the player closer to a special card (Largest Army / Longest Road).
  5. Denies opponent resources or progress (robber placement, road race).

Anti-patterns that get penalised:
  - Bank trades that don't enable any new build (burning cards for nothing).
  - Roads that reach no new settlement spot.
  - Monopoly on a resource opponents probably don't have.

Usage
-----
    heuristic = ActionHeuristic()
    scores = heuristic.score_actions(state, actions, color)
    # scores[i] is the unnormalised prior for actions[i]
    priors = heuristic.get_priors(state, actions, color)
    # priors sum to 1.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from data.enums import Resource, BuildingType, DevCard
from data.state import CatanState
from data.scoring import DICE_PROB

if TYPE_CHECKING:
    from trade_mcts.hand_tracker import HandTracker

from mcts.actions import (
    Action,
    BankTrade,
    BuildCity,
    BuildRoad,
    BuildSettlement,
    BuyDevCard,
    PassTurn,
    PlayKnight,
    PlayMonopoly,
    PlayRoadBuilding,
    PlayYearOfPlenty,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _can_build_settlement(hand: dict[int, int]) -> bool:
    return (hand.get(Resource.LUMBER, 0) >= 1
            and hand.get(Resource.BRICK, 0) >= 1
            and hand.get(Resource.WOOL, 0) >= 1
            and hand.get(Resource.GRAIN, 0) >= 1)


def _can_build_city(hand: dict[int, int]) -> bool:
    return hand.get(Resource.ORE, 0) >= 3 and hand.get(Resource.GRAIN, 0) >= 2


def _can_buy_dev(hand: dict[int, int]) -> bool:
    return (hand.get(Resource.WOOL, 0) >= 1
            and hand.get(Resource.GRAIN, 0) >= 1
            and hand.get(Resource.ORE, 0) >= 1)


def _can_build_road(hand: dict[int, int]) -> bool:
    return hand.get(Resource.LUMBER, 0) >= 1 and hand.get(Resource.BRICK, 0) >= 1


def _can_build_something_valuable(hand: dict[int, int]) -> bool:
    """Settlement, city, or dev card — things that score VP or unlock cards."""
    return _can_build_settlement(hand) or _can_build_city(hand) or _can_buy_dev(hand)


def _corner_production(state: CatanState, corner_idx: int) -> float:
    """Expected cards per roll for a settlement on this corner."""
    topo = state.topology
    return sum(
        DICE_PROB.get(topo.hex_dice_numbers.get(h, 0), 0)
        for h in topo.corner_to_hexes.get(corner_idx, [])
        if h != state.robber_hex
    )


def _corner_resources(state: CatanState, corner_idx: int) -> set[int]:
    topo = state.topology
    return {
        topo.hex_resources[h]
        for h in topo.corner_to_hexes.get(corner_idx, [])
        if topo.hex_resources.get(h) is not None
    }


def _player_produces(state: CatanState, color: int) -> set[int]:
    """Resource types the player currently produces from their buildings."""
    result = set()
    for cidx, (owner, _) in state.corner_buildings.items():
        if owner == color:
            result |= _corner_resources(state, cidx)
    return result


def _largest_army_threshold(state: CatanState) -> int:
    """Knights needed to claim or retake Largest Army."""
    holder = next(
        (c for c, p in state.players.items() if p.has_largest_army), None
    )
    if holder is None:
        return 3  # minimum to claim
    return state.players[holder].knights_played + 1


def _longest_road_length(state: CatanState, color: int) -> int:
    return state.players[color].longest_road


def _max_opponent_road(state: CatanState, color: int) -> int:
    return max(
        (p.longest_road for c, p in state.players.items() if c != color),
        default=0,
    )


def _road_opens_settlement_spot(
    state: CatanState, color: int, new_edge: int
) -> tuple[bool, float]:
    """
    Returns (opens_new_spot, best_production_of_new_spots).

    A settlement spot is "new" if it becomes reachable via roads (including
    new_edge) but wasn't reachable before.
    """
    topo = state.topology
    occupied = set(state.corner_buildings.keys())
    current_roads = set(state.get_roads_for_player(color))

    def reachable_corners(roads: set[int]) -> set[int]:
        corners: set[int] = set()
        for eidx in roads:
            for cidx in topo.edge_to_corners.get(eidx, []):
                corners.add(cidx)
        return corners

    def is_valid_spot(cidx: int) -> bool:
        if cidx in occupied:
            return False
        return not any(adj in occupied for adj in topo.get_adjacent_corners(cidx))

    before = {c for c in reachable_corners(current_roads) if is_valid_spot(c)}
    after = {c for c in reachable_corners(current_roads | {new_edge}) if is_valid_spot(c)}

    new_spots = after - before
    if not new_spots:
        return False, 0.0

    best_prod = max(_corner_production(state, c) for c in new_spots)
    return True, best_prod


# ─── Main class ──────────────────────────────────────────────────────────────

class ActionHeuristic:
    """
    Scores Catan actions for use as MCTS priors.

    All scores are non-negative.  Call get_priors() to get a normalised
    distribution; call score_actions() for raw scores.

    Parameters
    ----------
    hand_tracker : HandTracker, optional
        When provided, Monopoly scoring uses the tracker's actual hand
        distribution (mean cards per opponent) instead of the coarse
        building-adjacency proxy.
    """

    # Tuneable weights — chosen to reflect rough card-economy equivalences
    _MAX_PRODUCTION = 0.45   # realistically achievable expected cards/roll

    def __init__(self, hand_tracker: Optional['HandTracker'] = None):
        self._hand_tracker = hand_tracker

    def score_actions(
        self,
        state: CatanState,
        actions: list[Action],
        color: int,
    ) -> list[float]:
        scores = []
        for action in actions:
            try:
                scores.append(self._dispatch(state, action, color))
            except Exception:
                scores.append(0.1)
        return scores

    def get_priors(
        self,
        state: CatanState,
        actions: list[Action],
        color: int,
    ) -> list[float]:
        """Return normalised priors (sum = 1.0) for the given actions."""
        scores = self.score_actions(state, actions, color)
        total = sum(scores)
        if total <= 0.0:
            n = max(len(actions), 1)
            return [1.0 / n] * len(actions)
        return [s / total for s in scores]

    # ─── Dispatcher ──────────────────────────────────────────────────────────

    def _dispatch(self, state: CatanState, action: Action, color: int) -> float:
        if isinstance(action, BuildSettlement):
            return self._score_settlement(state, action, color)
        if isinstance(action, BuildCity):
            return self._score_city(state, action, color)
        if isinstance(action, BuildRoad):
            return self._score_road(state, action, color)
        if isinstance(action, BuyDevCard):
            return self._score_buy_dev(state, color)
        if isinstance(action, BankTrade):
            return self._score_bank_trade(state, action, color)
        if isinstance(action, PlayKnight):
            return self._score_knight(state, action, color)
        if isinstance(action, PlayMonopoly):
            return self._score_monopoly(state, action, color)
        if isinstance(action, PlayYearOfPlenty):
            return self._score_year_of_plenty(state, action, color)
        if isinstance(action, PlayRoadBuilding):
            return self._score_road_building(state, action, color)
        if isinstance(action, PassTurn):
            return self._score_pass(state, color)
        return 0.1

    # ─── Per-action scorers ───────────────────────────────────────────────────

    def _score_settlement(self, state: CatanState, action: BuildSettlement, color: int) -> float:
        """
        Settlement value = production rate + resource diversity + port access.
        Diversity is weighted heavily: having the resource you need for your
        next build is more valuable than raw expected output.
        """
        corner = action.corner_idx
        prod = _corner_production(state, corner)
        resources = _corner_resources(state, corner)
        produces = _player_produces(state, color)

        # Diversity bonus: new resource types the player doesn't produce yet
        new_resources = len(resources - produces)
        diversity_bonus = new_resources * 0.08

        prod_score = min(prod / self._MAX_PRODUCTION, 1.0)

        # Port bonus (reflected in the corner's adjacent hexes being water with
        # port; we detect via bank_trade_ratios improvements the topology exposes)
        port_bonus = 0.0
        topo = state.topology
        if corner in getattr(topo, 'corner_ports', {}):
            port_bonus = 0.06

        return 0.60 + prod_score * 0.30 + diversity_bonus + port_bonus

    def _score_city(self, state: CatanState, action: BuildCity, color: int) -> float:
        """
        Cities are almost always excellent — they double production and earn VP.
        Score higher on high-production corners.
        """
        prod = _corner_production(state, action.corner_idx)
        prod_score = min(prod / self._MAX_PRODUCTION, 1.0)
        return 0.80 + prod_score * 0.15

    def _score_road(self, state: CatanState, action: BuildRoad, color: int) -> float:
        """
        Road value = whether it opens a new settlement spot, and how good that
        spot is.  A road that opens nothing is low value.

        Extra bonus if building this road makes us competitive for Longest Road.
        """
        opens, best_prod = _road_opens_settlement_spot(state, color, action.edge_idx)

        if opens:
            prod_score = min(best_prod / self._MAX_PRODUCTION, 1.0)
            base = 0.35 + prod_score * 0.35
        else:
            # Road extends network but reaches no new spot — low value
            base = 0.12

        # Longest Road proximity bonus
        my_road = _longest_road_length(state, color)
        max_opp_road = _max_opponent_road(state, color)
        longest_road_award = 5  # minimum to claim
        target = max(longest_road_award, max_opp_road + 1)
        gap = target - my_road
        if gap <= 2:
            base += 0.15  # close to claiming the award
        elif gap <= 4:
            base += 0.05

        return min(base, 0.90)

    def _score_buy_dev(self, state: CatanState, color: int) -> float:
        """
        Dev card value is moderate but improves if we're close to Largest Army.
        """
        player = state.players[color]
        threshold = _largest_army_threshold(state)
        knights_needed = max(0, threshold - player.knights_played)

        # Proximity to Largest Army (worth 2 VP + robs opponents of cards)
        army_bonus = max(0.0, 0.20 - knights_needed * 0.04)

        return 0.50 + army_bonus

    def _score_bank_trade(self, state: CatanState, action: BankTrade, color: int) -> float:
        """
        The most nuanced heuristic: a bank trade is good when it directly
        enables a build, and bad when it burns cards for no immediate gain.

        The user's core insight:
          - Trading to immediately build = high value
          - Trading without building after = low value (card destruction)

        We capture this by checking whether the trade transitions the hand
        from "can't build anything valuable" → "can build something valuable".
        """
        player = state.players[color]
        hand = dict(player.resource_counts)

        # Simulate the trade
        hand_after = dict(hand)
        hand_after[action.give_resource] = max(
            0, hand_after.get(action.give_resource, 0) - action.give_count
        )
        hand_after[action.receive_resource] = (
            hand_after.get(action.receive_resource, 0) + 1
        )

        could_build_before = _can_build_something_valuable(hand)
        can_build_after = _can_build_something_valuable(hand_after)

        # Trade ratio: fewer cards given = more efficient
        ratio_score = {2: 0.85, 3: 0.65, 4: 0.45}.get(action.give_count, 0.45)

        if can_build_after and not could_build_before:
            # This trade unlocks an immediate build — strong signal
            enablement_bonus = 0.35
        elif can_build_after:
            # Could already build, trade changes what we can build
            enablement_bonus = 0.10
        else:
            # Trade doesn't enable any valuable build
            # Penalise: we're just cycling cards without purpose this turn
            enablement_bonus = -0.15

        # Resource diversity bonus: receiving something we don't produce
        produces = _player_produces(state, color)
        diversity_bonus = 0.08 if action.receive_resource not in produces else 0.0

        # Over-hand penalty: trading down from >7 cards is intrinsically good
        # (avoids robber discard on the next 7 roll)
        hand_size = sum(hand.values())
        discard_relief = 0.08 if hand_size > 7 else 0.0

        score = ratio_score + enablement_bonus + diversity_bonus + discard_relief
        return max(0.05, min(1.0, score))

    def _score_knight(self, state: CatanState, action: PlayKnight, color: int) -> float:
        """
        Knight value:
          1. Moving robber off our own high-production hex → big relief
          2. Placing robber on the leader's high-production hex → denial
          3. Stealing from the leader → doubly good
          4. Proximity to Largest Army
        """
        topo = state.topology

        # Relief: are we currently blocked by the robber?
        our_hexes = {
            h for cidx, (owner, _) in state.corner_buildings.items()
            if owner == color
            for h in topo.corner_to_hexes.get(cidx, [])
        }
        robber_blocking_us = state.robber_hex in our_hexes
        relief_bonus = 0.20 if robber_blocking_us else 0.0

        # Denial: how much production does the target hex give to opponents?
        target_hex = action.target_hex
        opp_prod_on_target = sum(
            DICE_PROB.get(topo.hex_dice_numbers.get(target_hex, 0), 0)
            for cidx in topo.hex_to_corners.get(target_hex, [])
            if (cidx in state.corner_buildings
                and state.corner_buildings[cidx][0] != color)
        )
        denial_score = min(opp_prod_on_target / 0.30, 1.0) * 0.30

        # Targeting the leader
        max_vp = max(p.total_vp for p in state.players.values())
        if action.steal_from is not None:
            victim_vp = state.players[action.steal_from].total_vp
            leader_bonus = 0.10 if victim_vp == max_vp else 0.0
        else:
            leader_bonus = 0.0

        # Largest Army progression
        player = state.players[color]
        threshold = _largest_army_threshold(state)
        knights_needed = max(0, threshold - player.knights_played)
        army_bonus = max(0.0, 0.10 - knights_needed * 0.02)

        return 0.30 + relief_bonus + denial_score + leader_bonus + army_bonus

    def _score_monopoly(self, state: CatanState, action: PlayMonopoly, color: int) -> float:
        """
        Monopoly value = expected cards gained × build-enablement bonus.

        When a HandTracker is available we sum the tracker's per-opponent
        mean count for this resource — that's the direct expected gain and
        is far more accurate than any structural proxy.

        Without a tracker we fall back to a building-adjacency heuristic:
        opponents who produce a resource tend to accumulate it.
        """
        res = action.resource
        player = state.players[color]

        if self._hand_tracker is not None:
            # Use actual belief distribution: sum expected counts across opponents
            expected_gain = 0.0
            for opp_color in state.player_colors:
                if opp_color == color:
                    continue
                dist = self._hand_tracker.get_hand_distribution(opp_color)
                mean_count, _ = dist.get(res, (0.0, 0.0))
                expected_gain += mean_count
        else:
            # Fallback: opponents who produce this resource probably hold some
            topo = state.topology
            producing_opponents: set[int] = set()
            for hex_idx, hex_res in topo.hex_resources.items():
                if hex_res != res:
                    continue
                for cidx in topo.hex_to_corners.get(hex_idx, []):
                    if cidx in state.corner_buildings:
                        owner, _ = state.corner_buildings[cidx]
                        if owner != color:
                            producing_opponents.add(owner)
            # Very rough: assume each producing opponent holds ~1.5 of it
            expected_gain = len(producing_opponents) * 1.5

        # Normalise: 6+ expected cards = full gain score
        gain_score = min(expected_gain / 6.0, 1.0)

        # Build-enablement: does gaining this resource help us build right now?
        hand_with_gain = dict(player.resource_counts)
        hand_with_gain[res] = hand_with_gain.get(res, 0) + max(1, round(expected_gain))
        need_bonus = 0.12 if _can_build_something_valuable(hand_with_gain) else 0.0

        return 0.30 + gain_score * 0.50 + need_bonus

    def _score_year_of_plenty(
        self, state: CatanState, action: PlayYearOfPlenty, color: int
    ) -> float:
        """
        Year of Plenty is strongest when it directly enables an immediate build.
        That's the primary value signal.
        """
        player = state.players[color]
        hand_after = dict(player.resource_counts)
        hand_after[action.resource1] = hand_after.get(action.resource1, 0) + 1
        hand_after[action.resource2] = hand_after.get(action.resource2, 0) + 1

        could_build_before = _can_build_something_valuable(player.resource_counts)
        can_build_after = _can_build_something_valuable(hand_after)

        if can_build_after and not could_build_before:
            return 0.90  # directly unlocks a build — excellent
        if can_build_after:
            return 0.70  # adds flexibility to an existing build option
        if _can_build_road(hand_after) and not _can_build_road(player.resource_counts):
            return 0.45  # at least enables a road
        return 0.40  # purely a resource gain, no immediate action

    def _score_road_building(
        self, state: CatanState, action: PlayRoadBuilding, color: int
    ) -> float:
        """
        Free road value = average of both roads.  Free roads are always better
        than paid ones, so get a base uplift.
        """
        edges = [action.edge1]
        if action.edge2 >= 0:
            edges.append(action.edge2)

        # Score each road individually, then take the mean
        road_scores = []
        for edge in edges:
            opens, best_prod = _road_opens_settlement_spot(state, color, edge)
            if opens:
                road_scores.append(0.35 + min(best_prod / self._MAX_PRODUCTION, 1.0) * 0.35)
            else:
                road_scores.append(0.15)

        avg = sum(road_scores) / len(road_scores)

        # Longest Road proximity (same as BuildRoad)
        my_road = _longest_road_length(state, color)
        max_opp_road = _max_opponent_road(state, color)
        target = max(5, max_opp_road + 1)
        gap = target - my_road
        lr_bonus = 0.15 if gap <= 2 else (0.07 if gap <= 4 else 0.0)

        # Free = always has an uplift over paid roads
        return min(avg + 0.15 + lr_bonus, 0.95)

    def _score_pass(self, state: CatanState, color: int) -> float:
        """
        PassTurn is valid but generally the lowest-priority action.

        It gets a slightly higher score when the player truly has nothing
        productive to do (no resources, can't build, no dev cards worth
        playing) — in that case passing is correct and we shouldn't waste
        MCTS budget on exploring other actions.
        """
        player = state.players[color]
        hand = player.resource_counts
        has_anything = (
            _can_build_something_valuable(hand)
            or _can_build_road(hand)
            or bool(player.dev_cards)
        )
        return 0.03 if has_anything else 0.25
