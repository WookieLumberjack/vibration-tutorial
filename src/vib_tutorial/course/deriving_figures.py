"""The Deriving the equations Theory's figures (see `figures`): the disc rolling on its sliding block, the two cut
apart with the contact force between them, and the double pendulum with bob 2 cut free."""

from __future__ import annotations

import math

from . import figures as fig
from .pendulum_figures import ceiling, hanging, pivot
from .style import colors


def disc_block_svg() -> str:
    """The block M on the floor (friction under it), k₁ and c₁ to the wall; the disc m, r rolling on its top, its
    axle tied to a post on the block by k₂ and c₂; x the block's travel, s the disc's along it, θ its turn."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    mass, disc = colors.mass[0], colors.mass[1]
    wall, floor_y = 30.0, 160.0
    bx, bw, bh = 140.0, 170.0, 50.0  # the block's left edge, width, height
    top = floor_y - bh
    cx, r = bx + 112.0, 30.0  # the disc's center x and radius
    cy = top - r
    post = bx + 14.0
    parts = [
        fig.ground(wall, 40, floor_y, muted),
        fig.floor(wall, 345, floor_y, muted),
        fig.rect(bx, top, bw, bh, mass, mass, 2.0, opacity=0.2),
        fig.math_label(bx + bw / 2 - 30, top + 32, "M", fg),
        # the wall's spring and damper, to the block's side
        fig.spring(wall, bx, top + 14, fg, coils=4, amplitude=6.0),
        fig.damper(wall, bx, top + 38, fg, half=7.0),
        fig.math_label((wall + bx) / 2, top + 4, "k<sub>1</sub>", fg),
        fig.math_label((wall + bx) / 2, top + 62, "c<sub>1</sub>", fg),
        # the post, and the axle's spring and damper to the disc
        fig.line(post, top, post, cy - 14, fg, 3.0),
        fig.spring(post, cx, cy - 8, fg, coils=4, amplitude=5.0),
        fig.damper(post, cx, cy + 10, fg, half=6.0),
        fig.math_label((post + cx) / 2, cy - 20, "k<sub>2</sub>", fg),
        fig.math_label(post + 22, cy + 25, "c<sub>2</sub>", fg),
        # the disc, its spoke and its turn
        fig.circle(cx, cy, r, disc, disc, 2.0),
        fig.circle(cx, cy, 3, fg, fg),
        fig.line(cx, cy, cx + r * math.sin(math.radians(35)), cy - r * math.cos(math.radians(35)), fg, 1.5),
        fig.arc(cx, cy, r + 8, 50, 100, fg, 1.2),  # clockwise, as it turns rolling forward: its head at 50°
        fig.head(*fig.point(cx, cy, r + 8, 50), -math.radians(50) + math.pi / 2, fg),
        fig.math_label(cx - 8, cy - r - 14, "θ", fg, "end"),
        fig.math_label(cx + r + 6, cy + 4, "m, r", fg, "start"),
        # friction under the block
        fig.text(bx + bw / 2, floor_y + 22, "μ under the block", muted),
        # x and s
        fig.line(bx, top - 4, bx, top - 70, faint, 1.0, "3 3"),
        fig.arrow(bx, top - 66, bx + 30, top - 66, fg, 1.5),
        fig.math_label(bx + 36, top - 62, "x", fg, "start"),
        fig.arrow(cx, cy - r - 30, cx + 30, cy - r - 30, fg, 1.5),
        fig.math_label(cx + 36, cy - r - 26, "s", fg, "start"),
    ]
    return fig.svg(360, 205, "".join(parts))


def disc_cut_svg() -> str:
    """The disc and the block cut apart: the axle's spring and damper on each the other way, and the contact force
    F_t at the disc's foot, forward on the disc and back on the block; the floor's friction F under the block."""
    fg, muted = colors.foreground, colors.muted
    mass, disc, force = colors.mass[0], colors.mass[1], colors.force
    # the disc, above
    cx, cy, r = 205.0, 48.0, 26.0
    foot = cy + r
    # the block, below
    bx, bw, top, bh = 95.0, 200.0, 125.0, 40.0
    parts = [
        fig.circle(cx, cy, r, disc, disc, 2.0),
        fig.circle(cx, cy, 3, fg, fg),
        fig.arrow(cx - 4, cy, cx - 62, cy, colors.energy["added"], 2.0),
        fig.math_label(cx - 66, cy - 6, "k<sub>2</sub>s + c<sub>2</sub>ṡ", fg, "end"),
        fig.arrow(cx, foot, cx + 52, foot, force, 2.0),
        fig.math_label(cx + 58, foot + 4, "F<sub>t</sub>", fg, "start"),
        fig.arc(cx, cy, r + 9, 200, 250, fg, 1.2, arrow=True),
        fig.math_label(cx - r - 14, cy + r + 2, "F<sub>t</sub>r", fg, "end"),
        fig.text(cx + r + 12, cy - 14, "the disc", muted, "start"),
        fig.rect(bx, top, bw, bh, mass, mass, 2.0, opacity=0.2),
        fig.line(bx + 14, top, bx + 14, top - 26, fg, 3.0),
        fig.arrow(bx + 18, top - 22, bx + 72, top - 22, colors.energy["added"], 2.0),
        fig.math_label(bx + 80, top - 6, "k<sub>2</sub>s + c<sub>2</sub>ṡ", fg, "start"),
        fig.arrow(cx, top, cx - 52, top, force, 2.0),
        fig.math_label(cx - 58, top + 16, "F<sub>t</sub>", fg, "end"),
        fig.arrow(bx, top + 16, bx - 50, top + 16, colors.energy["potential"], 2.0),
        fig.math_label(bx - 4, top + 36, "k<sub>1</sub>x + c<sub>1</sub>ẋ", fg, "end"),
        fig.arrow(bx + bw / 2 + 40, top + bh, bx + bw / 2 + 90, top + bh, colors.energy["friction"], 2.0),
        fig.math_label(bx + bw / 2 + 100, top + bh + 6, "F", fg, "start"),
        fig.text(bx + bw / 2, top + bh + 26, "the block (F: the floor's friction)", muted),
    ]
    return fig.svg(360, 205, "".join(parts))


def double_pendulum_svg() -> str:
    """Left: bobs m1, m2 on rods L1, L2 at angles θ1, θ2 from the vertical. Right: bob 2 cut free, its weight
    and rod 2's pull the only forces on it."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    mass, force = colors.mass[0], colors.force
    t1, t2 = 22.0, 40.0
    ox, oy, l1, l2 = 95.0, 24.0, 85.0, 80.0
    x1, y1 = hanging(ox, oy, l1, t1)
    x2, y2 = hanging(x1, y1, l2, t2)
    parts = [
        ceiling(55, 135, oy, muted),
        fig.line(ox, oy, ox, oy + 80, faint, 1.0, "4 3"),
        fig.line(x1, y1, x1, y1 + 62, faint, 1.0, "4 3"),
        fig.line(ox, oy, x1, y1, fg, 2.0),
        fig.line(x1, y1, x2, y2, fg, 2.0),
        pivot(ox, oy),
        fig.arc(ox, oy, 55, -90, -90 + t1, fg, 1.2, arrow=True),
        fig.math_label(ox - 5, oy + 62, "θ<sub>1</sub>", fg, "end"),
        fig.arc(x1, y1, 38, -90, -90 + t2, fg, 1.2, arrow=True),
        fig.math_label(x1 + 12, y1 + 52, "θ<sub>2</sub>", fg, "start"),
        fig.math_label(ox + 0.3 * (x1 - ox) + 8, oy + 0.3 * (y1 - oy) + 4, "L<sub>1</sub>", fg, "start"),
        fig.math_label((x1 + x2) / 2 + 10, (y1 + y2) / 2 - 2, "L<sub>2</sub>", fg, "start"),
        fig.circle(x1, y1, 8, mass, mass),
        fig.math_label(x1 - 13, y1 + 4, "m<sub>1</sub>", fg, "end"),
        fig.circle(x2, y2, 8, mass, mass),
        fig.math_label(x2 + 12, y2 + 14, "m<sub>2</sub>", fg, "start"),
        fig.arrow(22, oy + 30, 22, oy + 80, muted, 1.5),
        fig.math_label(30, oy + 60, "g", fg, "start"),
    ]
    # bob 2, cut free: its weight, and rod 2's pull back along the rod toward bob 1
    bx, by = 285.0, 110.0
    a = math.radians(t2)
    ux, uy = -math.sin(a), -math.cos(a)  # from bob 2 toward bob 1
    parts += [
        fig.line(bx + 60 * ux, by + 60 * uy, bx, by, faint, 1.0, "4 3"),
        fig.circle(bx, by, 8, mass, mass),
        fig.math_label(bx + 14, by - 6, "m<sub>2</sub>", fg, "start"),
        fig.arrow(bx, by + 9, bx, by + 60, force, 2.0),
        fig.math_label(bx + 8, by + 52, "m<sub>2</sub>g", fg, "start"),
        fig.arrow(bx + 9 * ux, by + 9 * uy, bx + 52 * ux, by + 52 * uy, force, 2.0),
        fig.text(bx + 52 * ux - 6, by + 52 * uy - 6, "rod's pull", muted, "end"),
        fig.text(bx, 190, "bob 2, cut free", muted),
    ]
    return fig.svg(360, 205, "".join(parts))


FIGURES = {
    "fig:disc-block": disc_block_svg,
    "fig:disc-cut": disc_cut_svg,
    "fig:double-pendulum": double_pendulum_svg,
}
