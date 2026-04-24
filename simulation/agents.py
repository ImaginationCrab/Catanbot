"""
Agent classes for Catan simulation.

BaseAgent defines the interface every agent must implement:
  - choose_setup_settlement(state, color, valid_corners) -> int
  - choose_setup_road(state, color, settlement_corner, valid_edges) -> int
  - choose_action(state, color, dev_played) -> Action
  - choose_robber_hex(state, color, valid_hexes) -> int

RandomAgent  : uniformly random choices for all decisions.
MCTSAgent    : heuristic corner/road selection during setup; MCTS + evaluator
               (neural or heuristic) during the main phase.
"""

from __future__ import annotations

import random
from typing import Optional

from data.enums import BuildingType, DevCard, Resource
from data.state import CatanState
from mcts.actions import PassTurn, PlayKnight
from mcts.move_generator import get_legal_actions


# Dice probability lookup (used for setup scoring)
_DICE_PROB: dict[int, float] = {
    2: 1 / 36, 3: 2 / 36, 4: 3 / 36, 5: 4 / 36, 6: 5 / 36,
    8: 5 / 36, 9: 4 / 36, 10: 3 / 36, 11: 2 / 36, 12: 1 / 36,
}


class BaseAgent:
    """Abstract agent interface."""

    def choose_setup_settlement(
        self, state: CatanState, color: int, valid_corners: list[int]
    ) -> int:
        raise NotImplementedError

    def choose_setup_road(
        self,
        state: CatanState,
        color: int,
        settlement_corner: int,
        valid_edges: list[int],
    ) -> int:
        raise NotImplementedError

    def choose_action(
        self,
        state: CatanState,
        color: int,
        dev_played: bool,
        dev_cards_at_turn_start: Optional[list] = None,
    ):
        raise NotImplementedError

    def choose_robber_hex(
        self, state: CatanState, color: int, valid_hexes: list[int]
    ) -> int:
        raise NotImplementedError

    def choose_discard(
        self, state: CatanState, color: int, discard_count: int
    ) -> list[int]:
        """Return a list of `discard_count` resource int values to discard."""
        raise NotImplementedError

    def choose_steal_target(
        self, state: CatanState, color: int, valid_victims: list[int]
    ) -> int:
        """Return the color of the player to steal from."""
        raise NotImplementedError

    def choose_pre_roll_action(self, state: CatanState, color: int):
        """
        Called before the dice roll. May return PlayKnight or PassTurn.
        Knights are the only card playable before rolling.
        """
        raise NotImplementedError

    def choose_trade(self, state: CatanState, color: int):
        """Return a Trade to propose this turn, or None to skip trading."""
        return None

    def respond_to_trade(self, state: CatanState, color: int, trade, proposer_color: int) -> bool:
        """Return True to accept the proposed trade."""
        return False


class RandomAgent(BaseAgent):
    """
    Uniformly random agent.

    All decisions — setup placement, road direction, main-phase actions,
    robber placement — are chosen uniformly at random from the legal options.
    """

    def choose_setup_settlement(self, state, color, valid_corners):
        return random.choice(valid_corners)

    def choose_setup_road(self, state, color, settlement_corner, valid_edges):
        return random.choice(valid_edges)

    def choose_action(self, state, color, dev_played, dev_cards_at_turn_start=None):
        actions = get_legal_actions(state, color, dev_played, dev_cards_at_turn_start)
        return random.choice(actions)

    def choose_robber_hex(self, state, color, valid_hexes):
        return random.choice(valid_hexes)

    def choose_discard(self, state, color, discard_count):
        cards = list(state.players[color].resource_cards)
        discards = []
        for _ in range(discard_count):
            card = random.choice(cards)
            cards.remove(card)
            discards.append(card)
        return discards

    def choose_steal_target(self, state, color, valid_victims):
        return random.choice(valid_victims)

    def choose_pre_roll_action(self, state, color):
        return PassTurn()

    def respond_to_trade(self, state, color, trade, proposer_color):
        player = state.players[color]
        counts = player.resource_counts
        for res, cnt in trade.requesting.items():
            if counts.get(res, 0) < cnt:
                return False
        return sum(trade.offering.values()) >= sum(trade.requesting.values())


class MCTSAgent(BaseAgent):
    """
    MCTS-based agent using the trained state evaluator.

    Setup phase uses a lightweight production-rate heuristic to choose the
    highest-value corner and the road that maximises future expansion options.

    Main phase uses find_best_action() (CatanMCTS) with the neural network
    evaluator (or heuristic fallback if no checkpoint is provided).

    Parameters
    ----------
    checkpoint_path : str or None
        Path to CatanNet checkpoint (.pt).  None → heuristic evaluator only.
    iterations : int
        MCTS iterations per action call.  100 is fast; 400+ is stronger.
    opponent_rounds : int
        Rounds of greedy opponent simulation per leaf evaluation.
        0 = fast one-ply; 1 = full two-ply equivalent (recommended, but slower).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        iterations: int = 100,
        opponent_rounds: int = 0,
    ):
        from mcts.evaluator import StateEvaluator

        self.evaluator = StateEvaluator(checkpoint_path)
        self.iterations = iterations
        self.opponent_rounds = opponent_rounds

    # ── Setup heuristics ──────────────────────────────────────────────────────

    def _corner_production(self, topo, cidx: int) -> tuple[float, dict]:
        """Return (total_pip_score, {resource: pip_score}) for a corner."""
        prod = 0.0
        by_resource: dict[int, float] = {}
        for hex_idx in topo.corner_to_hexes.get(cidx, []):
            dice_num = topo.hex_dice_numbers.get(hex_idx, 0)
            resource = topo.hex_resources.get(hex_idx)
            if resource is not None and dice_num in _DICE_PROB:
                r = int(resource)
                pip = _DICE_PROB[dice_num]
                prod += pip
                by_resource[r] = by_resource.get(r, 0.0) + pip
        return prod, by_resource

    def _expansion_value(self, state: CatanState, cidx: int) -> float:
        """
        Score how good the neighbours reachable from this corner are.
        Looks two road-hops away (the realistic range for a second settlement
        built off this road) and returns the average production score of
        still-valid corners in that neighbourhood.
        """
        topo = state.topology
        occupied = set(state.corner_buildings.keys())

        # Collect corners one road-hop away that are still valid settle spots
        reachable: set[int] = set()
        for eidx in topo.corner_to_edges.get(cidx, []):
            for nbr in topo.edge_to_corners.get(eidx, []):
                if nbr == cidx or nbr in occupied:
                    continue
                if any(adj in occupied for adj in topo.get_adjacent_corners(nbr)):
                    continue
                reachable.add(nbr)

        if not reachable:
            return 0.0

        scores = [self._corner_production(topo, c)[0] for c in reachable]
        return sum(scores) / len(scores)

    def _port_bonus(self, topo, cidx: int, resource_prod: dict[int, float]) -> float:
        """
        Value a port corner based on what it actually produces.
        A 2:1 port is only great if you produce that resource well;
        a 3:1 port is a modest universal bonus.
        """
        port = topo.corner_ports.get(cidx)
        if port is None:
            return 0.0
        _port_type, ratio, resource = port
        if resource is None:
            # 3:1 generic port — modest bonus
            return 0.05
        # 2:1 specific port — scales with production of that resource
        r = int(resource)
        prod = resource_prod.get(r, 0.0)
        # max pip score for any single resource is ~0.278 (6 or 8)
        return min(prod / 0.278, 1.0) * 0.18

    def _score_first_settlement(self, state: CatanState, cidx: int) -> float:
        topo = state.topology
        prod, by_res = self._corner_production(topo, cidx)
        diversity = len(by_res) * 0.04
        port = self._port_bonus(topo, cidx, by_res)
        expansion = self._expansion_value(state, cidx) * 0.25
        return prod + diversity + port + expansion

    def _score_second_settlement(
        self, state: CatanState, cidx: int, first_by_res: dict[int, float]
    ) -> float:
        """
        Score the second settlement.  Rewards complementary resources relative
        to the first settlement, strong port synergy, and expansion potential.
        """
        topo = state.topology
        prod, by_res = self._corner_production(topo, cidx)
        diversity = len(by_res) * 0.04

        # Prefer resources not already well-covered by first settlement
        complement = 0.0
        for r, pip in by_res.items():
            existing = first_by_res.get(r, 0.0)
            # New resource type → full credit; overlapping → diminishing return
            complement += pip * (1.0 - min(existing / 0.20, 1.0))
        complement = min(complement / 0.5, 1.0) * 0.12

        # Port synergy: value a 2:1 port highly if EITHER settlement produces it
        combined_res = dict(first_by_res)
        for r, pip in by_res.items():
            combined_res[r] = combined_res.get(r, 0.0) + pip
        port = self._port_bonus(topo, cidx, combined_res)

        expansion = self._expansion_value(state, cidx) * 0.25
        return prod + diversity + complement + port + expansion

    def choose_setup_settlement(self, state, color, valid_corners):
        topo = state.topology
        # Check if this player already placed a first settlement
        my_corners = [
            cidx for cidx, (owner, _) in state.corner_buildings.items()
            if owner == color
        ]
        if not my_corners:
            # First settlement: standalone score
            return max(valid_corners, key=lambda c: self._score_first_settlement(state, c))
        else:
            # Second settlement: complement the first
            first_cidx = my_corners[0]
            _, first_by_res = self._corner_production(topo, first_cidx)
            return max(
                valid_corners,
                key=lambda c: self._score_second_settlement(state, c, first_by_res),
            )

    def choose_setup_road(self, state, color, settlement_corner, valid_edges):
        """
        Pick the road that opens up the most high-value reachable corners.
        Weights each reachable corner by its first-settlement score rather than
        just counting them, so roads point toward better expansion spots.
        """
        topo = state.topology
        occupied = set(state.corner_buildings.keys())

        def road_score(eidx: int) -> float:
            score = 0.0
            for cidx in topo.edge_to_corners.get(eidx, []):
                if cidx == settlement_corner or cidx in occupied:
                    continue
                if any(adj in occupied for adj in topo.get_adjacent_corners(cidx)):
                    continue
                score += self._score_first_settlement(state, cidx)
            return score

        return max(valid_edges, key=road_score)

    # ── Main-phase decision ────────────────────────────────────────────────────

    def choose_action(self, state, color, dev_played, dev_cards_at_turn_start=None):
        from mcts.search import find_best_action
        from trade_mcts.hand_tracker import HandTracker

        tracker = HandTracker(observer_color=color, player_colors=state.player_colors)
        for c, p in state.players.items():
            tracker.observe_set_hand(c, p.resource_cards)

        return find_best_action(
            state,
            color,
            self.evaluator,
            iterations=self.iterations,
            opponent_rounds=self.opponent_rounds,
            dev_card_played_this_turn=dev_played,
            dev_cards_at_turn_start=dev_cards_at_turn_start,
            hand_tracker=tracker,
        )

    # ── Robber placement ───────────────────────────────────────────────────────

    def choose_robber_hex(self, state, color, valid_hexes):
        """
        Place robber on the hex that maximises disruption to opponents
        (highest expected production from opponents on that hex).
        """
        topo = state.topology

        def opponent_production(hex_idx: int) -> float:
            dice_num = topo.hex_dice_numbers.get(hex_idx, 0)
            prob = _DICE_PROB.get(dice_num, 0.0)
            if prob == 0.0:
                return 0.0
            production = 0.0
            for cidx in topo.hex_to_corners.get(hex_idx, []):
                if cidx in state.corner_buildings:
                    owner, btype = state.corner_buildings[cidx]
                    if owner != color:
                        mult = 1 if btype == BuildingType.SETTLEMENT else 2
                        production += prob * mult
            return production

        return max(valid_hexes, key=opponent_production)

    # ── Discard (rolling 7 / Knight) ──────────────────────────────────────────

    def choose_discard(self, state, color, discard_count):
        """
        Discard the resources we desire least (largest surplus relative to build goals).
        Recomputes desires after each discard so the shrinking hand stays coherent.
        """
        import copy
        from mcts.desire_tracker import compute_desires

        cards = list(state.players[color].resource_cards)
        discards = []

        # Shallow-copy state once; we'll swap resource_counts each iteration
        tmp_player = copy.copy(state.players[color])
        tmp_state = copy.copy(state)
        tmp_state.players = {**state.players, color: tmp_player}

        for _ in range(discard_count):
            counts: dict[int, int] = {}
            for c in cards:
                counts[c] = counts.get(c, 0) + 1
            tmp_player.resource_cards = list(cards)  # resource_counts is computed from this

            desires = compute_desires(tmp_state, color)
            # Discard least-desired; tiebreak by largest count (shed most of excess)
            worst = min(cards, key=lambda c: (desires.get(c, 0.0), -counts.get(c, 1)))
            discards.append(worst)
            cards.remove(worst)
        return discards

    # ── Steal target ──────────────────────────────────────────────────────────

    def choose_steal_target(self, state, color, valid_victims):
        """Steal from the opponent with the most resources."""
        return max(valid_victims, key=lambda c: state.players[c].total_resources)

    # ── Pre-roll action (Knight only) ─────────────────────────────────────────

    def choose_trade(self, state: CatanState, color: int):
        """Propose a player-to-player trade using TradeMCTS if beneficial."""
        from trade_mcts.search import find_best_trade
        from trade_mcts.hand_tracker import HandTracker

        player = state.players[color]
        if player.total_resources < 2:
            return None
        if not any(
            p.total_resources > 0
            for c, p in state.players.items() if c != color
        ):
            return None

        tracker = HandTracker(observer_color=color, player_colors=state.player_colors)
        for c, p in state.players.items():
            tracker.observe_set_hand(c, p.resource_cards)

        try:
            return find_best_trade(
                state=state,
                perspective_color=color,
                hand_tracker=tracker,
                iterations=100,
            )
        except Exception:
            return None

    def respond_to_trade(self, state: CatanState, color: int, trade, proposer_color: int) -> bool:
        """
        Accept a proposed trade when it's genuinely good for us:
          - we can cover what they're asking for
          - the proposer isn't on the verge of winning
          - we desire what we'd receive more than we'd miss what we give
        """
        from mcts.desire_tracker import compute_desires, compute_surplus

        player = state.players[color]
        counts = player.resource_counts

        for res, cnt in trade.requesting.items():
            if counts.get(res, 0) < cnt:
                return False

        if state.players[proposer_color].total_vp >= 8:
            return False

        # Use desire/surplus to evaluate: we want to receive desired resources
        # and give away resources we have in surplus.
        desires = compute_desires(state, color)
        surplus = compute_surplus(state, color)

        recv_score = sum(
            desires.get(res, 0.0) * cnt for res, cnt in trade.offering.items()
        )
        give_score = sum(
            surplus.get(res, 0.0) * cnt for res, cnt in trade.requesting.items()
        )

        # Accept if net benefit is positive: we're getting something we want
        # and giving something we don't mind parting with.
        return (recv_score + give_score) > 0.4

    def choose_pre_roll_action(self, state, color):
        """
        Play a Knight before the dice roll if the robber is currently blocking
        one of our tiles (it will cost us resources this roll).
        """
        player = state.players[color]
        if int(DevCard.KNIGHT) not in player.dev_cards:
            return PassTurn()

        topo = state.topology
        # Only play if robber is hurting us this turn
        for cidx in topo.hex_to_corners.get(state.robber_hex, []):
            if cidx in state.corner_buildings and state.corner_buildings[cidx][0] == color:
                # Robber is on our tile — move it
                valid_hexes = [h for h in topo.hex_positions if h != state.robber_hex]
                target_hex = self.choose_robber_hex(state, color, valid_hexes)
                victims = [
                    owner for cidx2 in topo.hex_to_corners.get(target_hex, [])
                    if cidx2 in state.corner_buildings
                    for owner, _ in [state.corner_buildings[cidx2]]
                    if owner != color and state.players[owner].total_resources > 0
                ]
                # deduplicate while preserving order
                seen: set[int] = set()
                unique_victims = []
                for v in victims:
                    if v not in seen:
                        seen.add(v)
                        unique_victims.append(v)
                steal_from = (
                    self.choose_steal_target(state, color, unique_victims)
                    if unique_victims else None
                )
                return PlayKnight(target_hex, steal_from)

        return PassTurn()
