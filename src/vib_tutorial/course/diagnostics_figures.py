"""The Machinery diagnostics notes' figures (see `figures`): a ball bearing end on, its n balls of diameter d on
the pitch circle D between the races, and a ball in its grooves cut through, touching the races along a line at
the contact angle α; a breathing crack through one turn, opened by the weight's sag; and the Newkirk loop, the rub's
hot spot at the high spot and the 1X vector spiraling against the spin.

Working on it: each is a sketch of what the text says (the crack's opening is its σ(φ)), with no numbers of its own
to tie; `tests/test_notes_markup.py` draws each in every theme."""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors


def bearing_svg() -> str:
    """Left, the bearing end on: the inner race turning at f_r, the cage carrying 9 balls round the pitch
    circle. Right, one ball cut through, its contact line tilted by α."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    race, ball, rate = colors.mass[0], colors.mass[1], colors.force
    cx, cy = 104.0, 112.0
    pitch, rb = 62.0, 13.0  # px: the pitch circle's radius, a ball's
    parts = [
        fig.circle(cx, cy, pitch + rb + 12, race, race, 1.5).replace("fill=", "fill-opacity='0.15' fill="),
        fig.circle(cx, cy, pitch + rb, race, colors.background, 1.5),
        fig.circle(cx, cy, pitch - rb, race, race, 1.5).replace("fill=", "fill-opacity='0.15' fill="),
        fig.circle(cx, cy, pitch - rb - 12, race, colors.background, 1.5),
        fig.circle(cx, cy, pitch, faint, width=1.0, dash="4,3"),
    ]
    for i in range(9):
        a = 2 * math.pi * i / 9 + math.pi / 2
        parts.append(fig.circle(cx + pitch * math.cos(a), cy - pitch * math.sin(a), rb, ball, ball, 1.2))
    # D across the pitch circle, d across the top ball
    parts += [
        fig.line(
            cx - pitch * math.cos(0.35),
            cy + pitch * math.sin(0.35),
            cx + pitch * math.cos(0.35),
            cy - pitch * math.sin(0.35),
            fg,
            1.0,
        ),
        fig.math_label(cx + 14, cy + 4, "D", fg, "start"),
        fig.line(cx - rb, cy - pitch, cx + rb, cy - pitch, fg, 1.0),
        fig.math_label(cx, cy - pitch - 18, "d", fg),
        fig.arc(cx, cy, 30.0, 200.0, 320.0, rate, 1.5, arrow=True),
        fig.math_label(cx - 4, cy + 22, "f<sub>r</sub>", rate),
        fig.text(cx, 214, "inner race turns, outer still", muted),
    ]
    # the section: a ball between two grooves, the contact line at α from the radial direction
    bx, by, r = 268.0, 108.0, 26.0
    alpha = math.radians(20.0)
    ux, uy = math.sin(alpha), -math.cos(alpha)
    parts += [
        fig.rect(bx - 44, by - r - 22, 88, 14, race, race, 1.5, 0.15),
        fig.rect(bx - 44, by + r + 8, 88, 14, race, race, 1.5, 0.15),
        fig.circle(bx, by, r, ball, ball, 1.5).replace("fill=", "fill-opacity='0.35' fill="),
        fig.line(bx, by - r - 30, bx, by + r + 30, faint, 1.0, "4,3"),
        fig.line(bx - (r + 10) * ux, by - (r + 10) * uy, bx + (r + 10) * ux, by + (r + 10) * uy, fg, 1.5),
        f"<path d='M {bx:.1f} {by - 40:.1f} A 40 40 0 0 1 {bx + 40 * ux:.1f} {by + 40 * uy:.1f}' fill='none' "
        f"stroke='{fg}' stroke-width='1.2'/>",
        fig.math_label(bx + 10, by - 44, "α", fg, "start"),
        fig.text(bx, by - r - 30, "outer race", muted),
        fig.text(bx, by + r + 40, "inner race", muted),
        fig.text(bx, 214, "a ball, cut through", muted),
    ]
    return fig.svg(340, 226, "".join(parts))


def _section(cx: float, cy: float, r: float, mouth: float, opening: float) -> str:
    """The shaft's section, its crack's mouth at `mouth` degrees, a wedge opened by `opening` (0 shut, 1 open)."""
    shaft, crack = colors.mass[0], colors.force
    depth = 0.8 * r  # 40 % of the diameter
    mx, my = fig.point(cx, cy, r, mouth)
    tx, ty = fig.point(cx, cy, r - depth, mouth)
    half = 0.5 + 6.5 * opening  # px, half the mouth's width
    ax, ay = fig.point(0.0, 0.0, 1.0, mouth + 90.0)
    parts = [fig.circle(cx, cy, r, shaft, shaft, 1.5).replace("fill=", "fill-opacity='0.15' fill=")]
    if opening > 0.02:
        wedge = [(mx + half * ax, my + half * ay), (tx, ty), (mx - half * ax, my - half * ay)]
        parts.append(
            "<polygon points='"
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in wedge)
            + f"' fill='{colors.background}' stroke='{crack}' stroke-width='1.5'/>"
        )
    else:
        parts.append(fig.line(mx, my, tx, ty, crack, 1.5))
    return "".join(parts)


def crack_svg() -> str:
    """A breathing crack through one turn, on a horizontal rotor: open as its mouth turns to the bottom, which
    the weight's sag stretches, and shut half a turn later; σ = ½(1 − sin(φ + β_c))."""
    fg, muted = colors.foreground, colors.muted
    r, cy = 30.0, 96.0
    stages = [
        (-90.0, "open", "σ = 1"),
        (0.0, "half open", "σ = ½"),
        (90.0, "shut", "σ = 0"),
        (180.0, "half open", "σ = ½"),
    ]
    parts = [fig.text(180, 24, "the shaft turning, seen from one end", muted)]
    for i, (mouth, word, sigma) in enumerate(stages):
        cx = 52.0 + 85.0 * i
        opening = 0.5 * (1 - math.sin(math.radians(mouth)))
        parts += [
            _section(cx, cy, r, mouth, opening),
            fig.text(cx, cy + r + 22, word, fg),
            fig.math_label(cx, cy + r + 40, sigma, fg),
        ]
    parts += [
        fig.arc(52.0, cy, r + 10, 200.0, 250.0, fg, 1.2, arrow=True),
        fig.math_label(18, cy + r + 8, "Ω", fg),
        fig.arrow(24, 190, 24, 216, colors.force, 1.8),
        fig.text(36, 208, "The weight sags the shaft and stretches its", fg, "start"),
        fig.text(36, 224, "bottom: a crack there opens, and shuts on top.", fg, "start"),
    ]
    return fig.svg(360, 236, "".join(parts))


def newkirk_svg() -> str:
    """Left: below the critical, the high spot near the heavy spot, where the disk rubs its ring; the rub heats
    that side, and the shaft bows toward it. Right: the 1X vector spiraling out against the spin."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    shaft, heavy, hot = colors.mass[0], colors.mass[2], colors.force
    cx, cy, r = 92.0, 106.0, 46.0
    heavy_deg, lag = 80.0, 20.0
    hx, hy = fig.point(cx, cy, r, heavy_deg - lag)
    parts = [
        fig.circle(cx, cy, r + 14, colors.structure, width=2.5),
        fig.circle(cx, cy, r, shaft, shaft, 1.5).replace("fill=", "fill-opacity='0.15' fill="),
        fig.arc(cx, cy, r - 16, 190.0, 250.0, fg, 1.2, arrow=True),
        fig.math_label(*fig.point(cx, cy, r - 30, 220.0), "Ω", fg),
        fig.circle(*fig.point(cx, cy, r - 10, heavy_deg), 5.0, fill=heavy),
        fig.circle(hx, hy, 7.0, hot, hot, 1.5),
        fig.arrow(cx, cy, *fig.point(cx, cy, r - 14, heavy_deg - lag), hot, 1.8),
        fig.text(cx + 20, cy - 8, "bow", hot, "start"),
        fig.circle(22, 200, 4.0, fill=heavy),
        fig.text(32, 204, "heavy spot", fg, "start"),
        fig.circle(22, 220, 5.0, hot, hot),
        fig.text(32, 224, "high spot: it rubs and runs hot", fg, "start"),
        fig.text(cx, 24, "below the critical", muted),
    ]
    # the 1X vector, growing and turning against the spin
    ox, oy = 270.0, 110.0
    pts = []
    for i in range(121):
        t = i / 120
        rad, deg = 10.0 + 56.0 * t**1.4, 60.0 - 400.0 * t
        pts.append(fig.point(ox, oy, rad, deg))
    parts += [
        fig.line(ox - 76, oy, ox + 76, oy, faint, 1.0),
        fig.line(ox, oy - 76, ox, oy + 76, faint, 1.0),
        fig.curve(pts, hot, 2.0),
        fig.arrow(ox, oy, *pts[-1], fg, 1.5),
        fig.text(ox, 24, "1X, turning against the spin", muted),
    ]
    return fig.svg(360, 236, "".join(parts))


FIGURES = {"fig:bearing-geometry": bearing_svg, "fig:crack-breathing": crack_svg, "fig:newkirk": newkirk_svg}
