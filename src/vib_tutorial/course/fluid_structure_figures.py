"""The Fluid–structure page's Theory figures (see `figures`): a plate mode's cells, the fluid flowing from the
ones pushing out to the ones pulling back, no further out than about a cell; a sloshing mode's flow in a shallow
tank and a deep one (`sloshing.tank_flow`); a sloshing tank beside its spring–mass analog, the rigid mass m₀ fixed
to the tank and the odd modes' masses on springs, drawn to a tank's masses (`sloshing.slosh_mass`); and the
page's damper's peak against its depth (`sloshing.peak_against_depth`)."""

from __future__ import annotations

import math

import numpy as np

from ..core.sloshing import Damper, Structure, Tank, peak_against_depth, rigid_mass, slosh_mass, tank_flow
from . import figures as fig
from .style import colors

TANK = Tank(1.0, 0.5, 1.0)  # a tank 1 m long, filled to 0.5 m: its masses are drawn to scale
DAMPER_TANK = Tank(2.0, 0.4, 2.0)  # the page's: 2 m by 2 m, filled to 0.4 m, its screens at 13 %
STRUCTURE = Structure(20000.0, 0.5, 0.01)  # the page's: 20 t at 0.5 Hz, 1 % damping


def cells_svg() -> str:
    """A plate in section bending in three half waves, its rest line dashed; above it the fluid's flow, arcs from
    each cell pushing out to its neighbors pulling back, reaching about a cell's width out."""
    fg, muted, mass, force = colors.foreground, colors.muted, colors.mass[0], colors.force
    x0, w, y0, amp = 30.0, 250.0, 118.0, 14.0
    cells = 3
    xs = np.linspace(0.0, 1.0, 121)
    shape = [(x0 + w * float(u), y0 - amp * math.sin(cells * math.pi * float(u))) for u in xs]
    cell = w / cells
    parts = [
        fig.line(x0 - 10, y0, x0 + w + 10, y0, muted, 1.0, "3,3"),
        fig.curve(shape, mass, 3.0),
        fig.rect(x0 - 14, y0 - 4, 4, 30, fg, fg, 1.0),
        fig.rect(x0 + w + 10, y0 - 4, 4, 30, fg, fg, 1.0),
        fig.text(x0 + w / 2, y0 + 30, "plate (a mode with three cells)", mass),
        fig.text(x0 + w + 12, 22, "fluid", muted, "end"),
    ]
    for j in range(cells - 1):  # over each node: from the cell pushing out (up) to the one pulling back
        xa, xb = x0 + cell * (j + 0.5), x0 + cell * (j + 1.5)
        up = j % 2 == 0  # cell j bulges up (into the fluid), cell j + 1 down
        start, end = (xa, xb) if up else (xb, xa)
        rx, ry = cell / 2, cell * 0.42
        cy = y0 - 2 * amp
        sweep = 1 if start < end else 0
        parts.append(
            f"<path d='M {start:.1f} {cy:.1f} A {rx:.1f} {ry:.1f} 0 0 {sweep} {end:.1f} {cy:.1f}' fill='none' "
            f"stroke='{force}' stroke-width='1.6'/>"
        )
        parts.append(fig.head(end, cy, math.pi / 2, force))
    top = y0 - 2 * amp - cell * 0.42
    parts += [
        fig.line(x0 + w + 2, y0 - 2 * amp, x0 + w + 2, top, fg, 1.0),
        fig.text(x0 + w + 6, top - 6, "≈ a cell", fg, "end"),
    ]
    return fig.svg(310, 160, "".join(parts))


def _flow(x0: float, y0: float, w: float, depth: float, label: str) -> list[str]:
    """A tank w px long whose water is `depth` of its length deep, its surface tilted in the first mode, and the
    mode's flow as arrows, each as long as the water's speed there."""
    fg, muted, force, water = colors.foreground, colors.muted, colors.force, colors.mass[1]
    d = w * depth
    tank = Tank(1.0, depth)
    cols, rows = 6, max(1, round(d / 24))
    x = np.linspace(0.0, 1.0, 4 * cols + 1)
    z = np.linspace(-depth, 0.0, 4 * rows + 1)
    flow = tank_flow(tank, 1, x, z)
    dw_dx, du_dz = np.gradient(flow.stream, z, x)  # ψ's slopes: u = ∂ψ/∂z, w = −∂ψ/∂x
    u, wz = dw_dx, -du_dz
    top = float(np.hypot(u, wz).max())
    tilt = 8.0
    surface = [(x0 + w * float(a), y0 - d - tilt * float(c)) for a, c in zip(x, flow.surface)]
    parts = [
        fig.area([*surface, (x0 + w, y0), (x0, y0)], water, 0.25),
        fig.curve(surface, water, 2.0),
        fig.line(x0, y0 - d, x0 + w, y0 - d, muted, 1.0, "3,3"),
        fig.curve([(x0, y0 - d - 24), (x0, y0), (x0 + w, y0), (x0 + w, y0 - d - 24)], fg, 2.0),
        fig.text(x0 + w / 2, y0 + 18, label, muted),
    ]
    longest = 1.1 * w / cols
    for i in range(2, len(z) - 1, 4):
        for j in range(2, len(x) - 1, 4):
            du, dv = float(u[i, j]) / top, float(wz[i, j]) / top
            size = math.hypot(du, dv) * longest
            if size < 5.0:
                continue
            cx, cy = x0 + w * float(x[j]), y0 - d - w * float(z[i])
            ex, ey = cx + du * longest / 2, cy - dv * longest / 2
            parts += [
                fig.line(cx - du * longest / 2, cy + dv * longest / 2, ex, ey, force, 1.6),
                fig.head(ex, ey, math.atan2(-dv, du), force, 6.0),
            ]
    return parts


def slosh_flow_svg() -> str:
    """The first sloshing mode's flow as the surface rises at the left wall, in a shallow tank (d = 0.15L) and a
    deep one (d = 0.75L): the same at every depth in the one, dying away within about L/π in the other."""
    parts = _flow(14.0, 150.0, 130.0, 0.15, "shallow, d = 0.15L")
    parts += _flow(166.0, 150.0, 130.0, 0.75, "deep, d = 0.75L")
    return fig.svg(310, 180, "".join(parts))


def depth_svg() -> str:
    """The page's structure's peak |X|k/F with its tank (2 m long, screens at 13 %) filled to each depth from
    0.1 m to 1.2 m: lowest near 0.4 m, where the slosh is tuned; the structure alone peaks at 50."""
    fg, muted, mass, force = colors.foreground, colors.muted, colors.mass[0], colors.force
    depths = np.linspace(0.1, 1.2, 111)
    peaks = peak_against_depth(STRUCTURE, Damper(DAMPER_TANK, 1, 0.13), depths)
    x0, y0, w, h = 46.0, 140.0, 240.0, 112.0
    top = 50.0

    def at(d: float, p: float) -> tuple[float, float]:
        return x0 + w * (d - 0.1) / 1.1, y0 - h * p / top

    parts = [
        fig.arrow(x0, y0, x0 + w + 10, y0, muted, 1.0),
        fig.arrow(x0, y0, x0, y0 - h - 12, muted, 1.0),
        fig.text(x0 + w / 2, y0 + 30, "depth d (m)", muted),
        fig.math_label(x0 + 8, y0 - h - 2, "|X|k/F", fg, "start"),
    ]
    for d in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        x, _ = at(d, 0.0)
        parts += [fig.line(x, y0, x, y0 + 4, muted, 1.0), fig.text(x, y0 + 16, f"{d:.1f}", muted)]
    for p in (10, 20, 30, 40, 50):
        _, y = at(0.1, p)
        parts += [fig.line(x0 - 4, y, x0, y, muted, 1.0), fig.text(x0 - 7, y + 4, str(p), muted, "end")]
    alone = at(1.2, top)[1]
    parts += [
        fig.line(x0, alone, x0 + w, alone, muted, 1.0, "4,3"),
        fig.text(x0 + w, alone + 14, "without its water", muted, "end"),
        fig.curve([at(float(d), float(p)) for d, p in zip(depths, peaks)], mass, 2.0),
    ]
    for d, name in ((0.25, "mistuned"), (0.4, "tuned")):  # the trials' depths
        x, y = at(d, float(peaks[int(np.argmin(np.abs(depths - d)))]))
        parts += [fig.circle(x, y, 4.0, force, force), fig.text(x + 8, y + 4, name, fg, "start")]
    return fig.svg(310, 180, "".join(parts))


def analogue_svg() -> str:
    """Left, the default tank (L = 1 m, d = 0.5 m) sloshing in its first mode, the surface tilted; right, the
    analog: m₀ fixed to the tank, m₁ and m₃ on springs to its walls, each block's area in proportion to its mass."""
    fg, muted, mass, force = colors.foreground, colors.muted, colors.mass[0], colors.force
    water = colors.mass[1]
    # the tank
    x0, y0, L, d = 20.0, 140.0, 110.0, 55.0
    tilt = 16.0
    surface = [(x0, y0 - d - tilt / 2), (x0 + L, y0 - d + tilt / 2), (x0 + L, y0), (x0, y0)]
    parts = [
        fig.area(surface, water, 0.3),
        fig.line(x0, y0 - d - tilt / 2, x0 + L, y0 - d + tilt / 2, water, 2.0),
        fig.line(x0, y0 - d, x0 + L, y0 - d, muted, 1.0, "3,3"),
        fig.curve([(x0, y0 - 100), (x0, y0), (x0 + L, y0), (x0 + L, y0 - 100)], fg, 2.0),
        fig.math_label(x0 + L / 2, y0 + 18, "L", fg),
        fig.math_label(x0 + L + 10, y0 - d / 2 + 5, "d", fg, "start"),
        fig.text(154, y0 - 46, "=", fg, size=20),
    ]
    # the analog
    ax, w = 178.0, 116.0
    m0, m1, m3 = rigid_mass(TANK), float(slosh_mass(TANK, 1)), float(slosh_mass(TANK, 3))
    side = 34.0 / math.sqrt(max(m0, m1))  # px per √kg, so a block's area goes as its mass

    def block(cx: float, cy: float, m: float, label: str) -> list[str]:
        s = max(side * math.sqrt(m), 9.0)
        return [
            fig.rect(cx - s / 2, cy - s / 2, s, s, mass, mass, 1.5, opacity=0.35),
            fig.math_label(cx, cy + 5 if s > 20 else cy - s / 2 - 5, label, fg),
        ]

    s0 = side * math.sqrt(m0)
    parts += [fig.curve([(ax, y0 - 112), (ax, y0), (ax + w, y0), (ax + w, y0 - 112)], fg, 2.0)]
    parts += block(ax + w / 2, y0 - s0 / 2, m0, "m<sub>0</sub>")
    parts += [fig.line(ax + w / 2 - s0 / 2 - 6, y0 - 1, ax + w / 2 + s0 / 2 + 6, y0 - 1, fg, 2.0)]
    for m, y, label, spring in (
        (m1, y0 - s0 - 30, "m<sub>1</sub>", "k<sub>1</sub>"),
        (m3, y0 - s0 - 66, "m<sub>3</sub>", "k<sub>3</sub>"),
    ):
        s = max(side * math.sqrt(m), 9.0)
        cx = ax + w / 2
        parts += [
            fig.spring(ax, cx - s / 2, y, force, coils=4, amplitude=4.0),
            fig.spring(cx + s / 2, ax + w, y, force, coils=4, amplitude=4.0),
        ]
        parts += block(cx, y, m, label)
        parts.append(fig.math_label(ax + 14, y - 8, spring, force))
    return fig.svg(310, 180, "".join(parts))


FIGURES = {
    "fig:cells": cells_svg,
    "fig:slosh-flow": slosh_flow_svg,
    "fig:analogue": analogue_svg,
    "fig:depth": depth_svg,
}
