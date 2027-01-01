"""The Rotor stability notes' figures: SVG drawn from the theme's colors (see `figures`), named in the notes'
HTML as ``<img src="fig:...">``: the cross-coupled push on a whirling disk, oil whirl turning into whip, the
two-pole shaft's stiff and soft axes, and a rub's normal force and drag.

Working on it: each is a sketch of what the text says, with no numbers of its own to tie (`figures` has the
house style); `tests/test_notes_markup.py` draws each in every theme.
"""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors


def cross_coupled_svg() -> str:
    """The disk on a circular orbit seen end on: its displacement, the shaft's push back along it, and the
    cross-coupled push at right angles, along a forward whirl and against a backward one."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    disk, push = colors.mass[0], colors.force
    ox, oy, r, deg = 120.0, 138.0, 84.0, 30.0
    px, py = fig.point(ox, oy, r, deg)
    tx, ty = fig.point(0.0, 0.0, 1.0, deg + 90.0)  # the tangent, counterclockwise (toward the spin)
    nx, ny = (ox - px) / r, (oy - py) / r
    parts = [
        fig.arrow(ox - 104, oy, ox + 226, oy, muted, 1.0),
        fig.text(ox + 222, oy + 18, "x", fg, italic=True),
        fig.arrow(ox, oy + 96, ox, oy - 126, muted, 1.0),
        fig.text(ox + 12, oy - 116, "y", fg, italic=True),
        fig.circle(ox, oy, r, faint, dash="4 3"),
        fig.arc(ox, oy, 16.0, 200.0, 320.0, fg, 1.2, arrow=True),
        fig.math_label(ox - 22, oy + 32, "Ω", fg, "end"),
        fig.line(ox, oy, px, py, faint, 1.0, "4 3"),
        fig.math_label(ox + 0.3 * (px - ox) + 6, oy + 0.3 * (py - oy) + 18, "r<sub>w</sub>", fg, "start"),
        fig.circle(px, py, 11.0, disk, colors.background, 2.0),
        fig.circle(px, py, 2.5, fill=disk),
        # the shaft's push back toward the center, and the cross-coupled push along the orbit
        fig.arrow(px + 12 * nx, py + 12 * ny, px + 48 * nx, py + 48 * ny, muted, 1.5),
        fig.math_label(px + 30 * nx - 6, py + 30 * ny - 10, "k r<sub>w</sub>", muted, "end"),
        fig.arrow(px + 12 * tx, py + 12 * ty, px + 66 * tx, py + 66 * ty, push, 2.0),
        fig.math_label(px + 66 * tx + 10, py + 66 * ty + 2, "k<sub>xy</sub>r<sub>w</sub>", push, "start"),
        # the two whirls' directions, on the orbit beside the disk
        fig.arc(ox, oy, r, deg - 34.0, deg - 14.0, fg, 1.5),
        fig.head(*fig.point(ox, oy, r, deg - 34.0), -math.radians(deg - 34.0) + math.pi / 2, fg),  # clockwise
        fig.text(*fig.point(ox, oy, r + 12, deg - 40.0), "backward", fg, "start"),
        fig.text(14, 250, "On a forward whirl the push is along the motion;", muted, "start"),
        fig.text(14, 266, "on a backward one, against it.", muted, "start"),
    ]
    return fig.svg(360, 278, "".join(parts))


def whirl_whip_svg() -> str:
    """The whirl's frequency against the speed, on a plain journal bearing: oil whirl a little under ½X,
    following the speed, until it meets the natural frequency, where it locks as oil whip."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    whirl = colors.force
    x0, y0, w, h = 48.0, 196.0, 290.0, 170.0  # the plot's origin (bottom left) and size, px
    top_speed, top_freq = 6000.0, 100.0  # rpm, Hz

    def at(rpm: float, hz: float) -> tuple[float, float]:
        return x0 + w * rpm / top_speed, y0 - h * hz / top_freq

    fn, ratio, start = 26.0, 0.46, 2000.0  # the natural frequency (Hz), the whirl's ratio, where it begins (rpm)
    lock = fn * 60.0 / ratio
    parts = [
        fig.arrow(x0, y0, x0 + w + 12, y0, muted, 1.0),
        fig.text(x0 + w + 8, y0 + 18, "speed", fg, "end"),
        fig.arrow(x0, y0, x0, y0 - h - 12, muted, 1.0),
        fig.text(x0 + 6, y0 - h - 6, "whirl frequency", fg, "start"),
        fig.line(*at(0, 0), *at(top_freq * 60.0, top_freq), muted, 1.0),
        fig.text(*at(5200, 92), "1X", muted, "end"),
        fig.line(*at(0, 0), *at(top_speed, top_speed / 120.0), muted, 1.0, "5 3"),
        fig.text(*at(5950, 56), "½X", muted, "end"),
        fig.line(*at(0, fn), *at(top_speed, fn), faint, 1.0, "3 3"),
        fig.math_label(x0 - 6, at(0, fn)[1] + 5, "ω<sub>n</sub>", fg, "end"),
        fig.curve([at(start, start * ratio / 60.0), at(lock, fn)], whirl, 2.5),
        fig.curve([at(lock, fn), at(top_speed, fn)], whirl, 3.5),
        fig.text(*at(250, 46), "oil whirl,", whirl, "start"),
        fig.text(*at(250, 38), "just under ½X", whirl, "start"),
        fig.text(*at(4000, 18), "oil whip, locked", whirl, "start"),
        fig.line(*at(lock, 0), *at(lock, fn), faint, 1.0, "3 3"),
        fig.math_label(*at(lock, -8), "2ω<sub>n</sub>", fg),
    ]
    return fig.svg(360, 222, "".join(parts))


def two_pole_svg() -> str:
    """A two-pole rotor's section seen end on: round but for two flats, so stiff along them and soft across
    them, the stiff axis at β_s from the keyphasor mark, both turning with the shaft."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    shaft, stiff, soft = colors.mass[0], colors.mass[2], colors.force
    ox, oy, r, flat = 150.0, 124.0, 70.0, 50.0
    axis = 30.0  # the stiff axis, degrees from +x; the mark is at 0
    a = math.radians(axis)
    pts = []
    for i in range(181):
        t = 2 * math.pi * i / 180
        u, v = r * math.cos(t), max(-flat, min(flat, r * math.sin(t)))  # along the stiff axis, across it
        pts.append((ox + u * math.cos(a) - v * math.sin(a), oy - (u * math.sin(a) + v * math.cos(a))))
    parts = [
        fig.area(pts, shaft, 0.15),
        fig.curve(pts + pts[:1], shaft, 2.0),
        fig.line(ox - r - 20, oy, ox + r + 30, oy, faint, 1.0, "4 3"),
        fig.arrow(*fig.point(ox, oy, r + 32, axis + 180), *fig.point(ox, oy, r + 40, axis), stiff, 1.8),
        fig.text(*fig.point(ox, oy, r + 50, axis + 4), "stiff: EI(1 + Δ)", stiff, "start"),
        fig.arrow(*fig.point(ox, oy, flat + 26, axis + 270), *fig.point(ox, oy, flat + 34, axis + 90), soft, 1.8),
        fig.text(*fig.point(ox, oy, flat + 44, axis + 90), "soft: EI(1 − Δ)", soft, "middle"),
        fig.arc(ox, oy, 40.0, 0.0, axis, fg, 1.2),
        fig.math_label(*fig.point(ox, oy, 54, axis / 2), "β<sub>s</sub>", fg, "start"),
        fig.head(ox + r + 1, oy, math.pi, fg, 11),
        fig.text(ox + r + 14, oy + 18, "keyphasor mark", fg, "start"),
        fig.arc(ox, oy, r + 14, 200.0, 250.0, fg, 1.5, arrow=True),
        fig.math_label(*fig.point(ox, oy, r + 30, 230.0), "Ω", fg),
        fig.text(14, 234, "the flats, or a winding's slots, turn with the shaft", muted, "start"),
    ]
    return fig.svg(360, 248, "".join(parts))


def rub_svg() -> str:
    """The disk pressed against a ring round it, seen end on: the ring's normal force back toward its center
    and the friction dragging the rim against its slip, backward round the ring."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    disk, ring, push = colors.mass[0], colors.structure, colors.force
    ox, oy, rd, gap = 140.0, 136.0, 70.0, 22.0  # the ring's center, the disk's radius, the clearance (drawn large)
    deg = 35.0  # where the disk's center sits from the ring's, and the contact
    press = 4.0  # the overlap δ_p, drawn
    cx, cy = fig.point(ox, oy, gap + press, deg)
    kx, ky = fig.point(ox, oy, rd + gap, deg)  # the contact, on the ring
    nx, ny = fig.point(0.0, 0.0, 1.0, deg)
    tx, ty = fig.point(0.0, 0.0, 1.0, deg + 90.0)
    ox_, oy_ = kx + 12 * nx, ky + 12 * ny  # just outside the ring, for t̂
    parts = [
        fig.circle(ox, oy, rd + gap, ring, width=3.0),
        fig.circle(ox, oy, 2.5, fill=muted),
        fig.text(ox + 4, oy + 20, "ring's center", muted, "start"),
        fig.circle(cx, cy, rd, disk, width=2.0),
        fig.circle(cx, cy, 3.0, fill=disk),
        fig.line(ox, oy, kx, ky, faint, 1.0, "4 3"),
        fig.arc(cx, cy, rd - 20, 150.0, 220.0, fg, 1.5, arrow=True),
        fig.math_label(*fig.point(cx, cy, rd - 36, 185.0), "Ω", fg),
        # the ring's push back toward its center, and the drag against the rim's forward slip
        fig.arrow(kx - 4 * nx, ky - 4 * ny, kx - 58 * nx, ky - 58 * ny, push, 2.0),
        fig.math_label(kx - 40 * nx + 8, ky - 40 * ny + 20, "F<sub>N</sub>", push, "start"),
        fig.arrow(kx, ky, kx - 62 * tx, ky - 62 * ty, push, 2.0),
        fig.math_label(kx - 62 * tx + 8, ky - 62 * ty + 6, "μF<sub>N</sub>", push, "start"),
        fig.arrow(ox_, oy_, ox_ + 40 * nx, oy_ + 40 * ny, muted, 1.2),
        fig.math_label(ox_ + 44 * nx + 4, oy_ + 44 * ny + 4, "n̂", fg, "start"),
        fig.arrow(ox_, oy_, ox_ + 40 * tx, oy_ + 40 * ty, muted, 1.2),
        fig.math_label(ox_ + 44 * tx - 4, oy_ + 44 * ty, "t̂", fg, "end"),
        fig.text(14, 256, "The rim slips forward over the ring,", muted, "start"),
        fig.text(14, 272, "so the drag pushes the disk backward round it.", muted, "start"),
    ]
    return fig.svg(360, 284, "".join(parts))


FIGURES = {
    "fig:cross-coupled": cross_coupled_svg,
    "fig:whirl-whip": whirl_whip_svg,
    "fig:two-pole": two_pole_svg,
    "fig:rub": rub_svg,
}
