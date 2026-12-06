"""The Continuous systems page's Theory figures (see `figures`): a string cut into beads, a pulse at a step, and
Euler–Bernoulli's sections against Timoshenko's."""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors

LEFT, RIGHT = 25.0, 315.0


def _ends(y: float) -> str:
    muted = colors.muted
    return fig.ground(LEFT, y - 22, y + 22, muted) + fig.ground(RIGHT, y - 22, y + 22, muted, side=1)


def beads_svg() -> str:
    """Above: a string fixed at both ends, in its first mode, μ per length under T. Below: the same cut into
    N = 6 elements of length Δx, a bead of μΔx at each inner node, straight pieces between."""
    fg, muted, mass = colors.foreground, colors.muted, colors.mass[0]
    top, low, amp = 40.0, 112.0, 22.0
    span = RIGHT - LEFT
    curve = [(LEFT + span * i / 60, top - amp * math.sin(math.pi * i / 60)) for i in range(61)]
    parts = [
        _ends(top),
        fig.curve(curve, fg, 2.0),
        fig.math_label(LEFT + span / 2, top + 20, "μ, T", fg),
        _ends(low),
    ]
    nodes = [(LEFT + span * j / 6, low - amp * math.sin(math.pi * j / 6)) for j in range(7)]
    parts.append(fig.curve(nodes, fg, 1.5))
    for x, y in nodes[1:-1]:
        parts.append(fig.circle(x, y, 7.0, mass, fill=mass))
    x1, x2 = nodes[2][0], nodes[3][0]
    parts += [
        fig.line(x1, low + 14, x1, low + 26, muted, 1.0),
        fig.line(x2, low + 14, x2, low + 26, muted, 1.0),
        fig.arrow(x1 + (x2 - x1) / 2, low + 20, x2 - 1, low + 20, muted, 1.0),
        fig.arrow(x1 + (x2 - x1) / 2, low + 20, x1 + 1, low + 20, muted, 1.0),
        fig.math_label((x1 + x2) / 2, low + 36, "Δx", fg),
        fig.math_label(nodes[4][0] + 10, nodes[4][1] - 12, "μΔx", fg, "start"),
    ]
    return fig.svg(340, 150, "".join(parts))


def cell_svg() -> str:
    """Two masses a cell: light beads m₁ and heavy beads m₂ in turn, Δx apart on the same springs k_e; a cell, 2Δx
    long, bracketed. Above, the top of the lower branch (the light beads still, the heavy ones swinging); below, the
    bottom of the upper one (the heavy beads still)."""
    fg, muted, mass = colors.foreground, colors.muted, colors.mass[0]
    gap = (RIGHT - LEFT) / 8
    parts = []
    for row, (y, still) in enumerate(((44.0, 1), (112.0, 0))):
        xs = [LEFT + gap * j for j in range(9)]
        heights = []
        for j in range(9):
            if j in (0, 8) or j % 2 == still:
                heights.append(0.0)
            else:
                heights.append(16.0 * (1 if (j // 2) % 2 == 0 else -1))
        points = [(x, y - h) for x, h in zip(xs, heights)]
        parts.append(_ends(y))
        parts.append(fig.line(LEFT, y, RIGHT, y, muted, 1.0, dash="3,3"))
        parts.append(fig.curve(points, fg, 1.5))
        for j, (x, yy) in enumerate(points[1:-1], start=1):
            heavy = j % 2 == 0
            parts.append(fig.circle(x, yy, 8.5 if heavy else 5.0, mass, fill=mass))
        if row == 0:
            parts += [
                fig.math_label(xs[1], y - 14, "m<sub>1</sub>", fg),
                fig.math_label(xs[2] + 22, y + 24, "m<sub>2</sub>", fg, "start"),
                fig.math_label((xs[5] + xs[6]) / 2, y - 22, "k<sub>e</sub>", fg),
            ]
    x1, x2 = LEFT + gap * 3, LEFT + gap * 5
    low = 140.0
    parts += [
        fig.line(x1, low - 6, x1, low + 6, muted, 1.0),
        fig.line(x2, low - 6, x2, low + 6, muted, 1.0),
        fig.arrow((x1 + x2) / 2, low, x2 - 1, low, muted, 1.0),
        fig.arrow((x1 + x2) / 2, low, x1 + 1, low, muted, 1.0),
        fig.math_label(x2 + 8, low + 5, "2Δx", fg, "start"),
    ]
    return fig.svg(340, 160, "".join(parts))


def _pulse(centre: float, y: float, width: float, height: float, color: str) -> str:
    points = [
        (centre + width * (i / 40 - 0.5), y - height * 0.5 * (1 + math.cos(2 * math.pi * (i / 40 - 0.5))))
        for i in range(41)
    ]
    return fig.curve(points, color, 2.0)


def step_svg() -> str:
    """A light string (Z1) tied to one with twice the impedance (Z2 = 2Z1). Above: a pulse heading for the joint.
    Below: R = −1/3 of it back, upside down; τ = 2/3 of it on, half as fast and so half as long."""
    fg, muted, force = colors.foreground, colors.muted, colors.force
    joint = 170.0
    top, low = 46.0, 104.0
    parts = []
    for y in (top, low):
        parts += [
            fig.line(LEFT, y, joint, y, fg, 1.2),
            fig.line(joint, y, RIGHT, y, fg, 3.0),
            fig.line(joint, y - 30, joint, y + 12, colors.faint, 1.0, "3 3"),
        ]
    parts += [
        fig.math_label((LEFT + joint) / 2, top + 22, "Z<sub>1</sub>", fg),
        fig.math_label((joint + RIGHT) / 2 + 2, top + 22, "Z<sub>2</sub>", fg, "end"),
        fig.math_label((joint + RIGHT) / 2 + 3, top + 22, "= 2Z<sub>1</sub>", fg, "start"),
        _pulse(90.0, top, 60.0, 30.0, force),
        fig.arrow(125.0, top - 22, 147.0, top - 22, force, 1.5),
        # after: reflected upside down, a third as high; transmitted two thirds, half as long
        fig.curve(
            [
                (90.0 + 60.0 * (i / 40 - 0.5), low + 10.0 * 0.5 * (1 + math.cos(2 * math.pi * (i / 40 - 0.5))))
                for i in range(41)
            ],
            force,
            2.0,
        ),
        fig.arrow(61.0, low + 18, 39.0, low + 18, force, 1.5),
        fig.math_label(90.0, low + 34, "R = −1/3", fg),
        _pulse(240.0, low, 30.0, 20.0, force),
        fig.arrow(260.0, low - 18, 280.0, low - 18, force, 1.5),
        fig.math_label(240.0, low + 34, "τ = 2/3", fg),
        fig.text(6.0, top - 30, "before", muted, "start"),
        fig.text(6.0, low - 30, "after", muted, "start"),
    ]
    return fig.svg(340, 150, "".join(parts))


SLOPE = math.radians(20.0)  # the axis's slope, w_x
TURN = math.radians(10.0)  # Timoshenko's section rotation ψ, less than the slope: the rest is shear, γ
HALF = 18.0  # half the depth
SPAN = 60.0  # half the segment's length


def _segment(cx: float, cy: float, section: float, label: str) -> str:
    """A straight piece of bent beam rising at SLOPE, its sections turned `section` from the vertical."""
    fg, muted, mass = colors.foreground, colors.muted, colors.mass[0]
    ux, uy = math.cos(SLOPE), -math.sin(SLOPE)  # along the axis (y is down)
    nx, ny = math.sin(SLOPE), math.cos(SLOPE)  # normal to the axis
    sx, sy = math.sin(section), math.cos(section)  # along a section
    skew = HALF / (nx * sx + ny * sy)  # a section line spans the depth measured along the normal
    parts = []
    for side in (-1, 1):
        x0, y0 = cx - SPAN * ux + side * HALF * nx, cy - SPAN * uy + side * HALF * ny
        parts.append(fig.line(x0, y0, x0 + 2 * SPAN * ux, y0 + 2 * SPAN * uy, fg, 1.5))
    parts.append(fig.line(cx - SPAN * ux, cy - SPAN * uy, cx + SPAN * ux, cy + SPAN * uy, muted, 1.0, "4 3"))
    for t in (-40.0, 0.0, 40.0):
        px, py = cx + t * ux, cy + t * uy
        parts.append(fig.line(px - skew * sx, py - skew * sy, px + skew * sx, py + skew * sy, mass, 2.0))
    parts.append(fig.math_label(cx, 128, label, fg))
    return "".join(parts)


def sections_svg() -> str:
    """Left: Euler–Bernoulli, every section normal to the bent axis. Right: Timoshenko, each section turned by ψ,
    less than the axis's slope w_x; the difference, the shear angle γ = w_x − ψ, is the sections sliding."""
    fg, muted = colors.foreground, colors.muted
    cx, cy = 255.0, 62.0
    nx, ny = math.sin(SLOPE), math.cos(SLOPE)
    sx, sy = math.sin(TURN), math.cos(TURN)
    reach = HALF + 14
    parts = [
        _segment(85.0, cy, SLOPE, "ψ = w<sub>x</sub>"),
        _segment(cx, cy, TURN, "γ = w<sub>x</sub> − ψ"),
        fig.line(cx, cy, cx + reach * nx, cy + reach * ny, muted, 1.0, "3 3"),
        fig.math_label(cx + reach * (nx + sx) / 2 + 9, cy + reach * (ny + sy) / 2 + 6, "γ", fg),
        fig.text(85.0, 14, "Euler–Bernoulli", muted),
        fig.text(cx, 14, "Timoshenko", muted),
    ]
    return fig.svg(340, 140, "".join(parts))


FIGURES = {"fig:beads": beads_svg, "fig:cell": cell_svg, "fig:step": step_svg, "fig:sections": sections_svg}
