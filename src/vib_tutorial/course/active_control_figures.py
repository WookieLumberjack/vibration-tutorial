"""The Active control page's Theory figures (see `figures`): the uniform chain with a sensor on m1 and an actuator
on m4, and its first two modes' shapes there (`normal_modes`, the first mass moving positive), which agree in sign in mode 1 and disagree in
mode 2 (spillover); the actuator's limit, the force it pushes against the force asked for and over a cycle; and a
mass on a mount over a moving floor with its damper to the floor (passive) and to the sky (skyhook)."""

from __future__ import annotations

import math

from ..core.modal import normal_modes
from ..core.model import ChainSystem
from . import figures as fig
from .style import colors


def spill_svg() -> str:
    """Top: the chain, wall on the left, a velocity sensor on m1 and a force actuator on m4. Below: modes 1 and 2
    as bars at each mass, the sensor's and actuator's masses outlined."""
    fg, muted, force, strong = colors.foreground, colors.muted, colors.force, colors.strong
    hues = (colors.mass[0], colors.mass[1])
    M, _, K = ChainSystem.uniform(4).matrices()
    _, phi = normal_modes(K, M, first_moving=True)
    x0, step, cy, size = 30.0, 66.0, 40.0, 26.0
    xs = [x0 + 40 + step * j for j in range(4)]
    parts = [fig.ground(x0, cy - 22, cy + 22, fg)]
    prev = x0
    for j, x in enumerate(xs):
        parts.append(fig.spring(prev, x - size / 2, cy, muted, coils=3, amplitude=5.0))
        parts.append(fig.rect(x - size / 2, cy - size / 2, size, size, fg, "none", 1.5))
        parts.append(fig.math_label(x, cy + 5, f"m<sub>{j + 1}</sub>", fg, size=fig.FONT))
        prev = x + size / 2
    parts += [
        fig.circle(xs[0], cy - size / 2 - 9, 6.0, strong, "none", 1.8),
        fig.math_label(xs[0] + 10, cy - size / 2 - 10, "s", strong, "start"),
        fig.arrow(xs[3] + 34, cy, xs[3] + size / 2 + 2, cy, force, 2.0),
        fig.math_label(xs[3] + 26, cy - 8, "a", force),
    ]
    for r, (base, hue) in enumerate(zip((112.0, 168.0), hues, strict=True)):
        scale = 32.0 / 0.7
        parts.append(fig.line(xs[0] - 16, base, xs[3] + 16, base, muted, 1.0))
        parts.append(fig.text(xs[3] + 24, base + 4, f"mode {r + 1}", hue, "start"))
        for j, x in enumerate(xs):
            h = float(phi[j, r]) * scale * (1 if phi[3, 0] > 0 else -1)
            top, height = (base - h, h) if h > 0 else (base, -h)
            width = 1.8 if j in (0, 3) else 1.0
            parts.append(fig.rect(x - 8, top, 16, height, hue, hue, width, opacity=0.5))
    return fig.svg(340, 200, "".join(parts))


def skyhook_svg() -> str:
    """Left, passive: the mass on a spring and a damper, both to the moving floor. Right, skyhook: the spring to the
    floor, the damper up to a fixed point in space."""
    fg, muted, mass, force = colors.foreground, colors.muted, colors.mass[0], colors.force
    parts = []
    for cx, label, sky in ((82.0, "passive", False), (236.0, "skyhook", True)):
        top, w, h = 70.0, 64.0, 32.0
        floor_y = 150.0
        parts += [
            fig.rect(cx - w / 2, top, w, h, mass, mass, 1.5, opacity=0.35),
            fig.math_label(cx, top + h / 2 + 5, "M", fg),
            fig.upright(cx - 16, top + h, floor_y, lambda a, b, y: fig.spring(a, b, y, fg, coils=4, amplitude=5.0)),
            fig.line(cx - 40, floor_y, cx + 40, floor_y, fg, 2.0),
            fig.arrow(cx + 46, floor_y + 6, cx + 46, floor_y - 14, muted, 1.5),
            fig.math_label(cx + 52, floor_y + 2, "y", muted, "start"),
            fig.text(cx, 172, label, fg),
        ]
        if sky:
            parts += [
                fig.upright(cx + 16, 22, top, lambda a, b, y: fig.damper(a, b, y, force, half=7.0)),
                fig.line(cx - 4, 22, cx + 36, 22, fg, 2.0),
                fig.text(cx + 40, 26, "sky", muted, "start"),
            ]
        else:
            parts.append(fig.upright(cx + 16, top + h, floor_y, lambda a, b, y: fig.damper(a, b, y, force, half=7.0)))
    return fig.svg(320, 180, "".join(parts))


def limit_svg() -> str:
    """Left: the force pushed against the force asked for, −k_v ẋ_s: the line through the origin, flat at ±u_max
    past it, the asked-for line dashed beyond. Right: a swing asking for twice the limit, over one cycle: the asked
    force dashed, the pushed one clipped flat."""
    fg, muted, faint, force = colors.foreground, colors.muted, colors.faint, colors.force
    parts = []
    # left: the map, 0..150 wide, centered at (80, 85)
    cx, cy, half, lim = 80.0, 85.0, 62.0, 30.0
    parts += [
        fig.line(cx - half, cy, cx + half, cy, muted, 1.0),
        fig.line(cx, cy - half, cx, cy + half, muted, 1.0),
        fig.line(cx - half, cy - lim, cx + half, cy - lim, faint, 1.0, "3,3"),
        fig.line(cx - half, cy + lim, cx + half, cy + lim, faint, 1.0, "3,3"),
        fig.line(cx - lim, cy + lim, cx - 56, cy + 56, muted, 1.2, "4,3"),
        fig.line(cx + lim, cy - lim, cx + 56, cy - 56, muted, 1.2, "4,3"),
        fig.curve(
            [(cx - half, cy + lim), (cx - lim, cy + lim), (cx + lim, cy - lim), (cx + half, cy - lim)], force, 2.0
        ),
        fig.math_label(cx + half - 2, cy + 16, "−k<sub>v</sub>ẋ<sub>s</sub>", fg, "end"),
        fig.math_label(cx + 6, cy - half + 6, "u", fg, "start"),
        fig.math_label(cx - half, cy - lim - 5, "u<sub>max</sub>", muted, "start"),
    ]
    # right: one cycle, 170..330 wide, the asked swing twice the limit
    x0, width = 182.0, 148.0
    asked, pushed = [], []
    for j in range(97):
        t = j / 96
        y = 2 * lim * math.sin(2 * math.pi * t)
        asked.append((x0 + width * t, cy - y))
        pushed.append((x0 + width * t, cy - max(-lim, min(lim, y))))
    parts += [
        fig.line(x0, cy, x0 + width, cy, muted, 1.0),
        fig.line(x0, cy - lim, x0 + width, cy - lim, faint, 1.0, "3,3"),
        fig.line(x0, cy + lim, x0 + width, cy + lim, faint, 1.0, "3,3"),
        fig.curve(asked, muted, 1.2, "4,3"),
        fig.curve(pushed, force, 2.0),
        fig.math_label(x0 + width, cy + 16, "t", fg, "end"),
        fig.text(x0 + width / 2, 168, "one cycle", muted),
        fig.text(cx, 168, "pushed against asked", muted),
    ]
    return fig.svg(340, 176, "".join(parts))


FIGURES = {"fig:spill": spill_svg, "fig:limit": limit_svg, "fig:skyhook": skyhook_svg}
