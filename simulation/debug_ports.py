"""
Diagnostic: print raw portEdgeStates data from a game file.

Usage:
    python simulation/debug_ports.py <path-to-game.json>
"""
import json
import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.topology import BoardTopology
from data.enums import TileType

def main():
    if len(sys.argv) < 2:
        print("Usage: python simulation/debug_ports.py <game.json>")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        game = json.load(f)

    map_state = game['data']['eventHistory']['initialState']['mapState']

    # ── Raw portEdgeStates ────────────────────────────────────────────────────
    print("=== Raw portEdgeStates ===")
    port_states = map_state.get('portEdgeStates', {})
    for k, v in port_states.items():
        print(f"  Port {k}: {v}")

    # ── Build topology ────────────────────────────────────────────────────────
    topo = BoardTopology.from_initial_state(map_state)

    # Build hex coord → idx map
    hex_coord_to_idx = {v: k for k, v in topo.hex_positions.items()}

    # ── edge_ports populated? ─────────────────────────────────────────────────
    print(f"\n=== edge_ports ({len(topo.edge_ports)} entries) ===")
    for eidx, (pt, ratio, resource) in topo.edge_ports.items():
        coord = topo.edge_positions[eidx]
        ex, ey, ez = coord
        # Two hexes adjacent to this edge
        if ez == 0:
            h1, h2 = (ex, ey), (ex, ey - 1)
        elif ez == 1:
            h1, h2 = (ex, ey), (ex + 1, ey - 1)
        else:
            h1, h2 = (ex, ey), (ex + 1, ey)

        def hex_info(hxy):
            hidx = hex_coord_to_idx.get(hxy)
            if hidx is None:
                return f"{hxy} NOT IN BOARD"
            ht = topo.hex_types.get(hidx, -1)
            try:
                name = TileType(ht).name
            except ValueError:
                name = str(ht)
            return f"{hxy} idx={hidx} type={name}"

        corners = topo.edge_to_corners.get(eidx, [])
        corner_info = []
        for cidx in corners:
            adj_hexes = topo.corner_to_hexes.get(cidx, [])
            land_adj = sum(
                1 for h in adj_hexes
                if topo.hex_types.get(h, -1) not in (TileType.OCEAN, TileType.FOG)
            )
            total_adj = len(adj_hexes)
            corner_info.append(f"c{cidx}(land={land_adj}/total={total_adj})")

        print(f"  eidx={eidx} coord={coord}  ratio={ratio} res={resource}")
        print(f"    adj hexes: {hex_info(h1)}  |  {hex_info(h2)}")
        print(f"    edge_to_corners: {corner_info}")

    # ── corner_ports ──────────────────────────────────────────────────────────
    print(f"\n=== corner_ports ({len(topo.corner_ports)} entries) ===")
    for cidx, (pt, ratio, resource) in topo.corner_ports.items():
        adj_hexes = topo.corner_to_hexes.get(cidx, [])
        land_adj = sum(
            1 for h in adj_hexes
            if topo.hex_types.get(h, -1) not in (TileType.OCEAN, TileType.FOG)
        )
        print(f"  corner {cidx}: ratio={ratio} res={resource}  land_adj={land_adj}/total={len(adj_hexes)}")

    # ── boundary corners (land_adj < 3) ───────────────────────────────────────
    boundary = [
        cidx for cidx in topo.corner_positions
        if sum(
            1 for h in topo.corner_to_hexes.get(cidx, [])
            if topo.hex_types.get(h, -1) not in (TileType.OCEAN, TileType.FOG)
        ) < 3
    ]
    print(f"\n=== Boundary corners (land_adj < 3): {len(boundary)} total ===")

if __name__ == "__main__":
    main()
