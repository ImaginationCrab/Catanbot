"""
Run simulated games and print a detailed action log for the neural MCTS bot.

Usage
-----
    python simulation/run_with_log.py [options]

Options
-------
    --games N           Number of games (default: 10)
    --checkpoint PATH   CatanNet checkpoint (default: checkpoints/best.pt)
    --iterations N      MCTS iterations per action (default: 100)
    --dataset DIR       Game JSON directory (default: games)
    --mode MODE         vs-random | vs-heuristic (default: vs-heuristic)
    --seed N            Random seed
    --no-neural         Force heuristic evaluator
    --visualize         Save a multi-panel board figure per game
    --fig-dir DIR       Output directory for figures (default: simulation/game_logs)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from glob import glob
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.enums import BuildingType, DevCard, Resource, TileType
from mcts.actions import (
    Action, BankTrade, BuyDevCard, BuildCity, BuildRoad, BuildSettlement,
    PassTurn, PlayKnight, PlayMonopoly, PlayRoadBuilding, PlayYearOfPlenty,
)
from mcts.state_transition import apply_action
from simulation.agents import MCTSAgent, RandomAgent
from simulation.game_engine import CatanGameEngine, GameStats, create_fresh_state

MCTS_COLOR = 1
OPPONENT_COLORS = [2, 3, 4]
PLAYER_COLORS = [1, 2, 3, 4]

_DICE_PROB = {
    2: 1/36, 3: 2/36, 4: 3/36, 5: 4/36, 6: 5/36,
    8: 5/36, 9: 4/36, 10: 3/36, 11: 2/36, 12: 1/36,
}

_RES_NAMES = {
    int(Resource.LUMBER): "LUMBER",
    int(Resource.BRICK):  "BRICK",
    int(Resource.WOOL):   "WOOL",
    int(Resource.GRAIN):  "GRAIN",
    int(Resource.ORE):    "ORE",
}


# ── Board helpers ─────────────────────────────────────────────────────────────

def _tile_label(topo, hex_idx: int) -> str:
    """'ORE/8' style label for a hex."""
    dice = topo.hex_dice_numbers.get(hex_idx, 0)
    res  = topo.hex_resources.get(hex_idx)
    res_name = _RES_NAMES.get(int(res), "?") if res is not None else "DESERT"
    return f"{res_name}/{dice}" if dice else res_name


def _corner_tiles(topo, cidx: int) -> list[str]:
    """All tile labels adjacent to a corner."""
    return [_tile_label(topo, h) for h in topo.corner_to_hexes.get(cidx, [])]


def _corner_production(topo, cidx: int) -> float:
    """Expected cards per roll from a corner (accounts for robber? no — board-level)."""
    total = 0.0
    for h in topo.corner_to_hexes.get(cidx, []):
        dice = topo.hex_dice_numbers.get(h, 0)
        res  = topo.hex_resources.get(h)
        if res is not None and dice in _DICE_PROB:
            total += _DICE_PROB[dice]
    return total


def _port_label(topo, cidx: int) -> Optional[str]:
    """Return a port description string or None."""
    port = topo.corner_ports.get(cidx)
    if port is None:
        return None
    _pt, ratio, resource = port
    if resource is None:
        return f"3:1 generic port"
    return f"2:1 {_RES_NAMES.get(int(resource), '?')} port"


def _res_counts(player) -> dict[int, int]:
    counts: dict[int, int] = {}
    for r in player.resource_cards:
        counts[r] = counts.get(r, 0) + 1
    return counts


# ── Action formatter ──────────────────────────────────────────────────────────

def format_action(action: Action, state_before, state_after, color: int) -> Optional[str]:
    """
    Return a human-readable log line for `action` taken by `color`.
    Returns None for PassTurn (not logged).
    """
    topo = state_before.topology

    if isinstance(action, PassTurn):
        return None

    if isinstance(action, BuildRoad):
        return f"  Road built"

    if isinstance(action, BuildSettlement):
        cidx  = action.corner_idx
        tiles = _corner_tiles(topo, cidx)
        prod  = _corner_production(topo, cidx)
        port  = _port_label(topo, cidx)
        port_str = f"  [{port}]" if port else ""
        return (
            f"  Settlement @ corner {cidx}  tiles=[{', '.join(tiles)}]"
            f"  prod={prod:.3f}/roll{port_str}"
        )

    if isinstance(action, BuildCity):
        cidx  = action.corner_idx
        tiles = _corner_tiles(topo, cidx)
        prod  = _corner_production(topo, cidx) * 2   # city = 2× settlement
        port  = _port_label(topo, cidx)
        port_str = f"  [{port}]" if port else ""
        return (
            f"  City @ corner {cidx}  tiles=[{', '.join(tiles)}]"
            f"  prod={prod:.3f}/roll{port_str}"
        )

    if isinstance(action, BuyDevCard):
        return f"  Dev card purchased"

    if isinstance(action, BankTrade):
        give = _RES_NAMES.get(action.give_resource, "?")
        recv = _RES_NAMES.get(action.receive_resource, "?")
        return f"  Trade  [{action.give_count}× {give} | 1× {recv}]"

    if isinstance(action, PlayKnight):
        tile = _tile_label(topo, action.target_hex)
        # Figure out what was stolen by comparing hand before/after
        before = _res_counts(state_before.players[color])
        after  = _res_counts(state_after.players[color])
        stolen_parts = []
        for r, cnt in after.items():
            gained = cnt - before.get(r, 0)
            if gained > 0:
                stolen_parts.append(f"{gained}× {_RES_NAMES.get(r, '?')}")
        stolen_str = ", ".join(stolen_parts) if stolen_parts else "nothing"
        victim_str = f" from P{action.steal_from}" if action.steal_from else ""
        return f"  Knight → {tile}{victim_str}  stole: {stolen_str}"

    if isinstance(action, PlayMonopoly):
        res_name = _RES_NAMES.get(action.resource, "?")
        before = state_before.players[color].resource_cards.count(action.resource)
        after  = state_after.players[color].resource_cards.count(action.resource)
        gained = after - before
        return f"  Monopoly ({res_name})  gained: {gained} cards"

    if isinstance(action, PlayRoadBuilding):
        edges = str(action.edge1) if action.edge2 < 0 else f"{action.edge1} + {action.edge2}"
        return f"  Road Building: edges {edges}"

    if isinstance(action, PlayYearOfPlenty):
        r1 = _RES_NAMES.get(action.resource1, "?")
        r2 = _RES_NAMES.get(action.resource2, "?")
        return f"  Year of Plenty: {r1} + {r2}"

    return f"  {action}"   # fallback for any unrecognised action type


# ── Snapshot builder (for visualizer) ────────────────────────────────────────

def _make_snapshot(action, state_before, state_after, description: str) -> dict:
    """Build a visualizer snapshot from a bot action."""
    from mcts.actions import (
        BuildSettlement, BuildCity, BuildRoad,
        PlayKnight, PlayRoadBuilding,
    )
    new_corners: set[int] = set()
    new_edges:   set[int] = set()
    new_hex:     Optional[int] = None

    if isinstance(action, (BuildSettlement, BuildCity)):
        new_corners.add(action.corner_idx)
    elif isinstance(action, BuildRoad):
        new_edges.add(action.edge_idx)
    elif isinstance(action, PlayRoadBuilding):
        new_edges.add(action.edge1)
        if action.edge2 >= 0:
            new_edges.add(action.edge2)
    elif isinstance(action, PlayKnight):
        new_hex = action.target_hex

    return {
        "state":       state_after,
        "title":       description,
        "new_corners": new_corners,
        "new_edges":   new_edges,
        "new_hex":     new_hex,
    }


# ── Instrumented game engine ──────────────────────────────────────────────────

class LoggingGameEngine(CatanGameEngine):
    """
    Extends CatanGameEngine to capture and print a detailed action log
    for the MCTS bot (MCTS_COLOR) after each game, and to collect board
    snapshots for visualization.
    """

    def __init__(self, initial_state, agents, max_turns=400, log_color=MCTS_COLOR):
        super().__init__(initial_state, agents, max_turns)
        self.log_color = log_color
        self._action_log: list[str] = []
        self._snapshots:  list[dict] = []   # for visualize.py

    def run_main_phase(self) -> tuple[int, GameStats]:
        colors = self.state.player_colors
        stats  = GameStats(colors)
        color_idx = 0
        milestone_turns = set(range(10, 401, 10))
        from mcts.actions import BuyDevCard as _BDC, PlayKnight as _PK, PlayMonopoly as _PM, PlayRoadBuilding as _PRB, PlayYearOfPlenty as _PYP

        for global_turn in range(self.max_turns):
            winner = self._check_winner()
            if winner is not None:
                stats.winner = winner
                stats.total_turns = global_turn
                break

            color = colors[color_idx % len(colors)]
            self.state.current_player_color = color
            agent = self.agents[color]
            is_bot_turn = (color == self.log_color)
            dev_played = False

            if global_turn in milestone_turns:
                stats.vp_at_turns[global_turn] = {
                    c: self.state.players[c].total_vp for c in colors
                }

            # Pre-roll phase: player may play exactly one Knight before rolling
            try:
                pre_roll = agent.choose_pre_roll_action(self.state, color)
                if isinstance(pre_roll, _PK):
                    state_before_pr = self.state.copy() if is_bot_turn else None
                    self.state = apply_action(self.state, pre_roll, color)
                    dev_played = True
                    stats.action_counts[color] = stats.action_counts.get(color, 0) + 1
                    if is_bot_turn and state_before_pr is not None:
                        line = format_action(pre_roll, state_before_pr, self.state, color)
                        if line:
                            self._action_log.append(f"T{self.state.current_turn:>3}  [pre-roll] {line.strip()}")
                            self._snapshots.append(
                                _make_snapshot(pre_roll, state_before_pr, self.state, f"[pre-roll] {line.strip()}")
                            )
            except Exception:
                pass

            d1, d2 = random.randint(1, 6), random.randint(1, 6)
            dice_total = d1 + d2
            self.state.last_dice = (d1, d2)

            if dice_total == 7:
                stats.sevens_rolled += 1
                self._handle_seven(color, agent)
            else:
                received = self._distribute_resources(dice_total)
                for c, n in received.items():
                    stats.resources_collected[c] = stats.resources_collected.get(c, 0) + n

            # Trade phase — active player may propose one player-to-player trade
            self._handle_trade_phase(color, agent)

            # Snapshot dev cards — cards bought this turn cannot be played this turn
            dev_cards_at_turn_start = list(self.state.players[color].dev_cards)
            actions_this_turn = 0

            while actions_this_turn < 30:
                try:
                    action = agent.choose_action(self.state, color, dev_played, dev_cards_at_turn_start)
                except Exception:
                    break

                if isinstance(action, PassTurn):
                    break

                state_before = self.state.copy() if is_bot_turn else None

                try:
                    self.state = apply_action(self.state, action, color)
                except Exception:
                    break

                if isinstance(action, _BDC):
                    self._handle_vp_card(color)
                    stats.dev_cards_bought[color] = stats.dev_cards_bought.get(color, 0) + 1
                if isinstance(action, (_PK, _PM, _PRB, _PYP)):
                    dev_played = True

                aname = type(action).__name__
                if aname == "BuildRoad":
                    stats.roads_built[color] = stats.roads_built.get(color, 0) + 1
                elif aname == "BuildSettlement":
                    stats.settlements_built[color] = stats.settlements_built.get(color, 0) + 1
                elif aname == "BuildCity":
                    stats.cities_built[color] = stats.cities_built.get(color, 0) + 1

                stats.action_counts[color] = stats.action_counts.get(color, 0) + 1

                if is_bot_turn:
                    line = format_action(action, state_before, self.state, color)
                    if line:
                        self._action_log.append(f"T{self.state.current_turn:>3}  {line.strip()}")
                        self._snapshots.append(
                            _make_snapshot(action, state_before, self.state, line.strip())
                        )

                actions_this_turn += 1

            self.state.current_turn += 1
            color_idx += 1

        else:
            winner = max(self.state.players.items(), key=lambda x: x[1].total_vp)[0]
            stats.winner = winner
            stats.total_turns = self.max_turns

        for c in colors:
            stats.final_vp[c] = self.state.players[c].total_vp

        return stats.winner, stats

    def print_log(self, game_idx: int, stats: GameStats) -> None:
        vp = stats.final_vp
        winner_tag = " ← WINNER" if stats.winner == self.log_color else ""
        print(f"\n{'='*60}")
        print(f"Game {game_idx}  |  {stats.total_turns} turns  |  "
              f"VP: " + "  ".join(f"P{c}={vp[c]}" for c in PLAYER_COLORS))
        print(f"Neural bot (P{self.log_color}) finished with {vp[self.log_color]} VP{winner_tag}")
        print(f"{'='*60}")
        if self._action_log:
            for line in self._action_log:
                print(line)
        else:
            print("  (no actions logged)")
        print()


# ── Main runner ───────────────────────────────────────────────────────────────

def run(
    num_games: int = 10,
    checkpoint_path: Optional[str] = None,
    iterations: int = 100,
    dataset_dir: str = "games",
    mode: str = "vs-heuristic",
    seed: Optional[int] = None,
    force_heuristic: bool = False,
    visualize: bool = False,
    fig_dir: str = "simulation/game_logs",
) -> None:
    if seed is not None:
        random.seed(seed)

    game_files = glob(os.path.join(dataset_dir, "*.json"))
    if not game_files:
        raise FileNotFoundError(f"No JSON files found in '{dataset_dir}'")

    ckpt = None
    if not force_heuristic and checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = checkpoint_path

    mcts_agent = MCTSAgent(checkpoint_path=ckpt, iterations=iterations, opponent_rounds=0)

    if mode == "vs-heuristic":
        opp_agent = MCTSAgent(checkpoint_path=None, iterations=iterations, opponent_rounds=0)
    else:
        opp_agent = RandomAgent()

    agents = {MCTS_COLOR: mcts_agent, **{c: opp_agent for c in OPPONENT_COLORS}}

    eval_label = f"CatanNet ({ckpt})" if ckpt else "Heuristic only"
    print(f"Neural bot evaluator : {eval_label}")
    print(f"Opponents            : {mode}")
    print(f"Games                : {num_games}  |  MCTS iters: {iterations}")
    print(f"Dataset              : {dataset_dir}/  ({len(game_files)} boards)\n")

    wins = 0
    for g in range(1, num_games + 1):
        game_data     = json.load(open(random.choice(game_files)))
        initial_state = create_fresh_state(game_data, PLAYER_COLORS)

        engine = LoggingGameEngine(initial_state, agents, max_turns=500)
        winner, stats = engine.run_game()
        if winner == MCTS_COLOR:
            wins += 1
        engine.print_log(g, stats)

        if visualize and engine._snapshots:
            from simulation.visualize import save_game_figure
            path = save_game_figure(engine._snapshots, g, fig_dir, MCTS_COLOR)
            print(f"  Figure saved → {path}")

    print(f"\n{'='*60}")
    print(f"Final: {wins}/{num_games} wins ({wins/num_games:.0%}) for neural bot (P{MCTS_COLOR})")
    print(f"{'='*60}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Simulate games with detailed MCTS bot action log.")
    p.add_argument("--games",       type=int,   default=10,                    metavar="N")
    p.add_argument("--checkpoint",  type=str,   default="checkpoints/best.pt", metavar="PATH")
    p.add_argument("--iterations",  type=int,   default=100,                   metavar="N")
    p.add_argument("--dataset",     type=str,   default="games",               metavar="DIR")
    p.add_argument("--mode",        type=str,   default="vs-heuristic",
                   choices=["vs-random", "vs-heuristic"])
    p.add_argument("--seed",        type=int,   default=None,                  metavar="N")
    p.add_argument("--no-neural",   action="store_true")
    p.add_argument("--visualize",   action="store_true",
                   help="Save a multi-panel board figure per game")
    p.add_argument("--fig-dir",     type=str, default="simulation/game_logs",
                   metavar="DIR",   help="Output directory for figures")
    args = p.parse_args()

    run(
        num_games       = args.games,
        checkpoint_path = args.checkpoint,
        iterations      = args.iterations,
        dataset_dir     = args.dataset,
        mode            = args.mode,
        seed            = args.seed,
        force_heuristic = args.no_neural,
        visualize       = args.visualize,
        fig_dir         = args.fig_dir,
    )
