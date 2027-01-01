"""The Bearings notes' figures: SVG drawn from the theme's colors (see `figures`), named in the notes' HTML as
``<img src="fig:...">``: the oil film unwrapped round a plain bearing (its thickness and the short bearing's
pressure, cavitated where it would go below zero), and an active magnetic bearing's layout (two pairs of
electromagnets, the sensor, the controller and the amplifier). The attitude figure is `rotor_figures`'.

Working on it: the film's curves are the short-bearing formulas at one eccentricity, scaled to fit, with no
number of their own to tie (`figures` has the house style); `tests/test_notes_markup.py` draws each in every
theme.
"""

from __future__ import annotations

import math

import numpy as np

from . import figures as fig
from .style import colors

EPS = 0.6  # the film figure's eccentricity


def film_svg() -> str:
    """The film unwrapped, against the angle θ round the bearing from the widest gap, the way the journal
    turns: its thickness h = c_r(1 + ε cos θ) above, and the short bearing's midplane pressure,
    ∝ ε sin θ/(1 + ε cos θ)³, below, zero over the half where the gap widens."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    film, press = colors.mass[0], colors.force
    x0, w = 44.0, 290.0
    top, h_top = 30.0, 70.0  # the thickness panel: its top and height
    base, h_p = 224.0, 90.0  # the pressure panel: its baseline and height
    theta = np.linspace(0.0, 2 * math.pi, 181)
    thick = 1 + EPS * np.cos(theta)
    p = np.where(np.sin(theta) > 0, EPS * np.sin(theta) / thick**3, 0.0)

    def x(t: float) -> float:
        return x0 + w * t / (2 * math.pi)

    hy = [top + h_top * (1 - (v - (1 - EPS)) / (2 * EPS)) for v in thick]  # 1 + ε at the top, 1 − ε at the bottom
    py = [base - h_p * v / p.max() for v in p]
    peak = float(theta[int(np.argmax(p))])
    parts = [
        # the thickness
        fig.line(x0, top + h_top, x0 + w, top + h_top, faint, 1.0),
        fig.curve([(x(t), y) for t, y in zip(theta, hy, strict=True)], film, 2.0),
        fig.text(x0 - 6, top + 6, "h", fg, "end", italic=True),
        fig.text(x(math.pi), top + h_top + 16, "thinnest film", fg),
        fig.text(x(0.1), top - 8, "widest gap", muted, "start"),
        # the pressure
        fig.area([(x0, base), *[(x(t), y) for t, y in zip(theta, py, strict=True)], (x0 + w, base)], press, 0.2),
        fig.curve([(x(t), y) for t, y in zip(theta, py, strict=True)], press, 2.0),
        fig.arrow(x0, base, x0 + w + 14, base, muted, 1.0),
        fig.arrow(x0, base, x0, base - h_p - 16, muted, 1.0),
        fig.text(x0 - 6, base - h_p + 6, "p", fg, "end", italic=True),
        fig.line(x(math.pi), top + h_top, x(math.pi), base, faint, 1.0, "4 3"),
        fig.line(x(peak), base - h_p, x(peak), base, faint, 1.0, "4 3"),
        fig.text(x(peak) - 22, base - h_p + 14, "its peak", fg, "end"),
        fig.text(x(1.5 * math.pi), base - 14, "cavitated: p = 0", muted),
        fig.text(x(0.5 * math.pi), base + 18, "the gap narrows", fg),
        fig.text(x(1.5 * math.pi), base + 18, "the gap widens", fg),
        fig.text(x0 + w + 10, base + 18, "θ", fg, "end", italic=True),
        fig.text(x0, base + 40, "θ from the widest gap, the way the journal turns", muted, "start"),
    ]
    return fig.svg(360, 276, "".join(parts))


def _magnet(cx: float, cy: float, deg: float, color: str) -> str:
    """An electromagnet facing the point (cx, cy) from the direction `deg`: a U-shaped core, its two poles
    toward the journal, a coil on each."""
    a = math.radians(deg)
    ux, uy = math.cos(a), -math.sin(a)  # outward, from the journal to the magnet
    vx, vy = -uy, ux  # across
    near, far, half, pole = 54.0, 80.0, 30.0, 9.0

    def at(r: float, s: float) -> tuple[float, float]:
        return cx + r * ux + s * vx, cy + r * uy + s * vy

    core = [at(near, -half), at(far, -half), at(far, half), at(near, half), at(near, half - pole)]
    core += [at(far - 10, half - pole), at(far - 10, -half + pole), at(near, -half + pole), at(near, -half)]
    parts = [fig.area(core, color, 0.25), fig.curve(core, color, 1.5)]
    for s in (-half + pole / 2, half - pole / 2):
        parts.append(fig.line(*at(near + 6, s), *at(far - 14, s), colors.force, 5.0))
    return "".join(parts)


def amb_svg() -> str:
    """An active magnetic bearing seen end on: the journal between two pairs of electromagnets, a gap h_0
    from each, the x pair's coils carrying i_0 ± i_c; a sensor reads x, and the controller G_c(s) sets i_c
    through the amplifier."""
    fg, muted = colors.foreground, colors.muted
    journal, core = colors.mass[0], colors.structure
    cx, cy, r = 110.0, 140.0, 40.0
    parts = [_magnet(cx, cy, deg, core) for deg in (0.0, 90.0, 180.0, 270.0)]
    parts += [
        fig.circle(cx, cy, r, journal, colors.background, 2.0),
        fig.circle(cx, cy, 2.5, fill=journal),
        fig.arc(cx, cy, r - 14, 150.0, 220.0, fg, 1.2, arrow=True),
        fig.math_label(cx - 8, cy + 4, "Ω", fg, "end"),
        # the gap, on the left
        fig.line(cx - r, cy + 46, cx - 54, cy + 46, fg, 1.0),
        fig.line(cx - r, cy + 40, cx - r, cy + 52, fg, 1.0),
        fig.line(cx - 54, cy + 40, cx - 54, cy + 52, fg, 1.0),
        fig.math_label(cx - 47, cy + 66, "h<sub>0</sub>", fg),
        fig.math_label(cx - 92, cy - 40, "i<sub>0</sub> + i<sub>c</sub>", colors.force, "start"),
        fig.math_label(cx + 94, cy - 40, "i<sub>0</sub> − i<sub>c</sub>", colors.force, "end"),
        fig.arrow(cx, cy, cx + 30, cy, muted, 1.2),
        fig.math_label(cx + 20, cy - 6, "x", fg),
    ]
    # The sensor, between two magnets, and the loop: sensor → controller → amplifier → the x pair's coils.
    sx, sy = fig.point(cx, cy, r + 14, 315.0)
    bx, gy, ay, bw = 250.0, 52.0, 122.0, 90.0
    parts += [
        fig.rect(sx - 6, sy - 6, 12, 12, fg, colors.background),
        fig.text(sx + 10, sy + 18, "sensor", fg, "start"),
        fig.rect(bx, gy, bw, 34, fg, colors.background),
        fig.math_label(bx + bw / 2, gy + 23, "G<sub>c</sub>(s)", fg),
        fig.rect(bx, ay, bw, 34, fg, colors.background),
        fig.text(bx + bw / 2, ay + 22, "amplifier", fg),
        fig.line(sx + 6, sy, sx + 30, sy, muted, 1.2),
        fig.line(sx + 30, sy, sx + 30, gy + 17, muted, 1.2),
        fig.arrow(sx + 30, gy + 17, bx, gy + 17, muted, 1.2),
        fig.text(sx + 36, gy + 32, "x", fg, "start", italic=True),
        fig.arrow(bx + bw / 2, gy + 34, bx + bw / 2, ay, muted, 1.2),
        fig.line(bx + bw / 2, ay + 34, bx + bw / 2, cy + 60, muted, 1.2),
        fig.arrow(bx + bw / 2, cy + 60, cx + 82, cy + 60, muted, 1.2),
        fig.math_label(bx + bw / 2 - 8, cy + 52, "i<sub>c</sub>", fg, "end"),
    ]
    return fig.svg(360, 250, "".join(parts))


FIGURES = {
    "fig:film": film_svg,
    "fig:amb": amb_svg,
}
