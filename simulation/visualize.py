"""
Board state visualizer for Catan simulations.

Creates a multi-panel matplotlib figure — one panel per action taken by the
tracked player in a game — and saves it to a file.

Coordinate system
-----------------
Hexes use flat-top axial coordinates (hx, hy):
  screen_x =  1.5 * S * hx
  screen_y = -sqrt(3) * S * (hy + hx/2)   (y flipped so top of board is up)

Corner (cx, cy, cz) screen positions — exact analytic formula:
  z=0 → upper-right vertex (60°) of hex (cx, cy):
       x = 1.5*S*cx + S/2,  y = -sqrt(3)*S*(cy+cx/2) + sqrt(3)*S/2
  z=1 → upper-left vertex (120°) of hex (cx, cy):
       x = 1.5*S*cx - S/2,  y = -sqrt(3)*S*(cy+cx/2) + sqrt(3)*S/2
"""

from __future__ import annotations

import math
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon, Circle, FancyBboxPatch
import numpy as np

from data.enums import BuildingType, Resource
from data.state import CatanState

_RES_INITIAL = {r: r.name[0] for r in Resource}   # e.g. Resource.LUMBER → "L"

# ── Visual constants ──────────────────────────────────────────────────────────

_S = 1.0   # hex size (centre-to-corner distance)

_RES_COLOR = {
    "LUMBER": "#2e7d32",
    "BRICK":  "#b71c1c",
    "WOOL":   "#81c784",
    "GRAIN":  "#f9a825",
    "ORE":    "#78909c",
    "DESERT": "#d4b483",
    None:     "#b3cde3",   # sea
}

_PLAYER_FACE = {1: "#1565c0", 2: "#c62828", 3: "#eeeeee", 4: "#e65100"}
_PLAYER_EDGE = {1: "#003c8f", 2: "#8e0000", 3: "#9e9e9e", 4: "#ac1900"}

_HIGHLIGHT   = "#ffd600"   # new-action highlight colour
_ROBBER_CLR  = "#212121"


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _hex_screen(hx: int, hy: int, S: float = _S) -> tuple[float, float]:
    """Flat-top hex (hx,hy) → screen (x, y).  y is flipped so hy-min is at top."""
    return (S * 1.5 * hx,
            -S * math.sqrt(3) * (hy + hx / 2))


def _hex_verts(hx: int, hy: int, S: float = _S) -> list[tuple[float, float]]:
    """6 screen-space vertices of the flat-top hex at (hx, hy), CW from right."""
    cx, cy = _hex_screen(hx, hy, S)
    return [
        (cx + S * math.cos(math.radians(a)),
         cy + S * math.sin(math.radians(a)))
        for a in (0, 60, 120, 180, 240, 300)
    ]


def _edge_screen_from_coord(ex: int, ey: int, ez: int, S: float = _S) -> tuple[float, float]:
    """Analytically compute the midpoint screen position of edge (ex,ey,ez)."""
    if ez == 0:
        p1 = _corner_screen(ex, ey, 1, S)
        p2 = _corner_screen(ex, ey, 0, S)
    elif ez == 1:
        p1 = _corner_screen(ex, ey, 0, S)
        p2 = _corner_screen(ex + 1, ey, 1, S)
    else:  # ez == 2
        p1 = _corner_screen(ex + 1, ey, 1, S)
        p2 = _corner_screen(ex, ey + 1, 0, S)
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def _corner_screen(cx: int, cy: int, cz: int, S: float = _S) -> tuple[float, float]:
    """
    Exact screen position for corner (cx, cy, cz) in Colonist axial coordinates.

    Derived analytically: z=0 is the upper-right vertex (60°) of hex (cx,cy),
    z=1 is the left vertex (180°) of hex (cx,cy).  Both are at distance S.
    """
    hx_s = S * 1.5 * cx
    hy_s = -S * math.sqrt(3) * (cy + cx / 2)
    offset_y = S * math.sqrt(3) / 2
    if cz == 0:
        return hx_s + S * 0.5, hy_s + offset_y
    else:  # cz == 1
        return hx_s - S * 0.5, hy_s + offset_y


def precompute_geometry(
    topo, S: float = _S
) -> tuple[dict[int, tuple], dict[int, tuple]]:
    """
    Return (corner_px, edge_px) dicts mapping index → screen (x, y).

    Corner positions use the exact analytic formula (works for boundary/port
    corners as well as interior corners).
    Edge positions = midpoint of its two corner positions.
    """
    corner_px: dict[int, tuple[float, float]] = {}
    for cidx, (cx, cy, cz) in topo.corner_positions.items():
        corner_px[cidx] = _corner_screen(cx, cy, cz, S)

    edge_px: dict[int, tuple[float, float]] = {}
    for eidx in topo.edge_positions:
        cs = topo.edge_to_corners.get(eidx, [])
        if not cs:
            edge_px[eidx] = (0.0, 0.0)
            continue
        xs = [corner_px[c][0] for c in cs]
        ys = [corner_px[c][1] for c in cs]
        edge_px[eidx] = (sum(xs) / len(xs), sum(ys) / len(ys))

    return corner_px, edge_px


# ── Single-panel board renderer ───────────────────────────────────────────────

def draw_board(
    ax,
    state: CatanState,
    corner_px: dict,
    edge_px: dict,
    new_corners: Optional[set] = None,
    new_edges:   Optional[set] = None,
    new_hex:     Optional[int] = None,
    title: str = "",
    bot_color: int = 1,
    S: float = _S,
) -> None:
    """Render a full board state on *ax*."""
    topo = state.topology
    nc = new_corners or set()
    ne = new_edges   or set()

    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=6.5, pad=3, wrap=True,
                     color="yellow", fontdict={"family": "monospace"})

    # ── Hexes ─────────────────────────────────────────────────────────────────
    for hex_idx, (hx, hy) in topo.hex_positions.items():
        verts = _hex_verts(hx, hy, S)

        resource = topo.hex_resources.get(hex_idx)
        res_name = Resource(resource).name if resource is not None else None
        face     = _RES_COLOR.get(res_name, _RES_COLOR[None])

        patch = Polygon(verts, closed=True, facecolor=face,
                        edgecolor="#555", linewidth=0.7, zorder=1)
        ax.add_patch(patch)

        # New-robber-hex highlight
        if new_hex is not None and hex_idx == new_hex:
            hl = Polygon(verts, closed=True, facecolor="none",
                         edgecolor=_HIGHLIGHT, linewidth=2.5, zorder=2)
            ax.add_patch(hl)

        cx, cy = _hex_screen(hx, hy, S)

        # Dice number
        dice = topo.hex_dice_numbers.get(hex_idx, 0)
        if dice:
            col = "#cc0000" if dice in (6, 8) else "#111"
            ax.text(cx, cy, str(dice), ha="center", va="center",
                    fontsize=7, color=col, fontweight="bold", zorder=3)

        # Robber
        if hex_idx == state.robber_hex:
            ax.add_patch(Circle((cx, cy), S * 0.20,
                                color=_ROBBER_CLR, alpha=0.65, zorder=4))

    # ── Roads ────────────────────────────────────────────────────────────────
    for eidx, owner in state.edge_roads.items():
        cs = topo.edge_to_corners.get(eidx, [])
        if len(cs) < 2:
            continue
        x1, y1 = corner_px[cs[0]]
        x2, y2 = corner_px[cs[1]]
        is_new = eidx in ne

        # Shadow / highlight
        if is_new:
            ax.plot([x1, x2], [y1, y2], color=_HIGHLIGHT,
                    linewidth=4.0, zorder=5, solid_capstyle="round")
        ax.plot([x1, x2], [y1, y2],
                color=_PLAYER_FACE.get(owner, "#888"),
                linewidth=2.0, zorder=6, solid_capstyle="round",
                markeredgecolor=_PLAYER_EDGE.get(owner, "#333"))

    # ── Settlements & cities ─────────────────────────────────────────────────
    for cidx, (owner, btype) in state.corner_buildings.items():
        px, py = corner_px[cidx]
        fc = _PLAYER_FACE.get(owner, "#888")
        is_new = cidx in nc
        ec = _HIGHLIGHT if is_new else _PLAYER_EDGE.get(owner, "#333")
        lw = 2.5 if is_new else 0.8
        ms = 9 if btype == BuildingType.SETTLEMENT else 12
        mk = "s" if btype == BuildingType.SETTLEMENT else "^"
        # Yellow halo for new buildings so the highlight is impossible to miss
        if is_new:
            ax.plot(px, py, "o", color=_HIGHLIGHT, markersize=ms + 6,
                    zorder=7, alpha=0.85)
        ax.plot(px, py, mk, color=fc, markersize=ms, zorder=8,
                markeredgecolor=ec, markeredgewidth=lw)

    # ── Port labels ───────────────────────────────────────────────────────────
    for c1, c2, _pt, ratio, resource in topo.port_edge_corners:
        p1 = _corner_screen(*c1, S)
        p2 = _corner_screen(*c2, S)
        px, py = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        if resource is not None:
            label = f"{Resource(resource).name[:2]}\n{ratio}:1"
        else:
            label = "3:1"
        ax.text(px, py, label, ha="center", va="center",
                fontsize=3.5, color="#003366", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          alpha=0.75, edgecolor="none"))

    # ── VP sidebar ────────────────────────────────────────────────────────────
    # Position just outside the board on the right side
    max_x = max(corner_px[c][0] for c in corner_px) + S * 0.3
    top_y  = max(corner_px[c][1] for c in corner_px)

    for i, (color, player) in enumerate(state.players.items()):
        label = f"P{color}" + (" ←" if color == bot_color else "  ")
        counts = player.resource_counts
        res_str = " ".join(
            f"{r.name[0]}:{counts.get(int(r), 0)}" for r in Resource
        )
        info  = f"VP:{player.total_vp}  {res_str}"
        fc    = _PLAYER_FACE.get(color, "#888")
        ax.text(max_x, top_y - i * S * 0.65, f"{label} {info}",
                fontsize=4.0, color=fc, va="top", ha="left",
                fontfamily="monospace", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#111",
                          alpha=0.75, edgecolor=fc, linewidth=0.6))


# ── Multi-panel figure builder ────────────────────────────────────────────────

def save_game_figure(
    snapshots: list[dict],
    game_idx:  int,
    output_dir: str = "simulation/game_logs",
    bot_color:  int = 1,
) -> str:
    """
    Build and save one multi-panel figure for a single game.

    Each panel = one action taken by *bot_color*.

    Parameters
    ----------
    snapshots : list of dicts, each with keys:
        state        : CatanState (after the action was applied)
        title        : str (short action description for the panel title)
        new_corners  : set[int]
        new_edges    : set[int]
        new_hex      : int | None
    game_idx  : int  (used in the filename)
    output_dir: str
    bot_color : int

    Returns the path of the saved file.
    """
    if not snapshots:
        return ""

    os.makedirs(output_dir, exist_ok=True)

    n = len(snapshots)
    # Choose a grid that is roughly 16:9 in aspect
    ncols = max(1, math.ceil(math.sqrt(n * 16 / 9)))
    nrows = math.ceil(n / ncols)

    # Each panel is 3.2 × 3.2 inches (board is nearly square)
    panel_w, panel_h = 3.2, 3.4
    fig_w = ncols * panel_w
    fig_h = nrows * panel_h

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(fig_w, fig_h),
                             facecolor="#1a1a2e")
    fig.suptitle(f"Game {game_idx} — P{bot_color} actions",
                 fontsize=11, color="white", fontweight="bold", y=1.002)

    # Flatten axes array
    if nrows == 1 and ncols == 1:
        axes_flat = [axes]
    elif nrows == 1 or ncols == 1:
        axes_flat = list(axes.flat)
    else:
        axes_flat = list(axes.flat)

    # Pre-compute geometry once (all panels share the same board topology)
    topo = snapshots[0]["state"].topology
    corner_px, edge_px = precompute_geometry(topo)

    for idx, snap in enumerate(snapshots):
        ax = axes_flat[idx]
        ax.set_facecolor("#0d1117")
        draw_board(
            ax,
            snap["state"],
            corner_px,
            edge_px,
            new_corners = snap.get("new_corners"),
            new_edges   = snap.get("new_edges"),
            new_hex     = snap.get("new_hex"),
            title       = snap.get("title", ""),
            bot_color   = bot_color,
        )

    # Hide unused panels
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.4)

    path = os.path.join(output_dir, f"game_{game_idx:04d}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
