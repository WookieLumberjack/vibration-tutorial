"""The Rotor measurements page's Theory figures (see `figures`): a bearing seen end on, its two probes at their
angles from the top, the keyphasor and the shaft turning; and the rotor from the side, bowed between its bearings,
its probes inboard of them and a velocity transducer on each pedestal."""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors


def probes_svg() -> str:
    """The bearing from the rotor's far end (z toward the reader), x to the right and y up, the shaft turning
    counterclockwise: probes at 45°L and 45°R, θ<sub>p</sub> measured from the top, + to the right, each reading
    along its own direction n<sub>p</sub>; the keyphasor's notch on the shaft and its pickup at the side."""
    fg, muted, faint, mass, force = colors.foreground, colors.muted, colors.faint, colors.mass[0], colors.force
    cx, cy, house, shaft = 130.0, 104.0, 62.0, 30.0
    ox, oy = cx + 6.0, cy - 4.0  # the shaft's center, off the housing's
    parts = [
        fig.circle(cx, cy, house, fg, width=2.0),
        fig.line(cx - house - 14, cy, cx + house + 14, cy, faint, 1.0, "3 3"),
        fig.line(cx, cy + house + 10, cx, cy - house - 20, faint, 1.0, "3 3"),
        fig.math_label(cx + house + 22, cy + 5, "x", muted),
        fig.math_label(cx, cy - house - 26, "y", muted),
        fig.circle(ox, oy, shaft, mass, width=2.0),
        fig.arc(ox, oy, shaft - 8, 200, 320, mass, 1.5, arrow=True),
        fig.math_label(ox, oy + 6, "Ω", mass),
    ]
    for deg, name in ((-45.0, "45°L"), (45.0, "45°R")):
        n = (math.sin(math.radians(deg)), math.cos(math.radians(deg)))
        x0, y0 = cx + house * n[0], cy - house * n[1]
        x1, y1 = cx + (house + 26) * n[0], cy - (house + 26) * n[1]
        parts += [
            fig.line(x0, y0, x1, y1, fg, 5.0),
            fig.text(cx + (house + 42) * n[0], cy - (house + 38) * n[1], name, fg),
            fig.arrow(
                ox + (shaft + 2) * n[0],
                oy - (shaft + 2) * n[1],
                ox + (shaft + 24) * n[0],
                oy - (shaft + 24) * n[1],
                force,
                1.5,
            ),
        ]
    right = (math.sin(math.radians(45.0)), math.cos(math.radians(45.0)))
    parts += [
        fig.math_label(ox + (shaft + 20) * right[0] + 14, oy - (shaft + 20) * right[1] + 14, "n<sub>p</sub>", force),
        fig.arc(cx, cy, 40, 45, 90, muted, 1.0),
        fig.math_label(cx + 15, cy - 44, "θ<sub>p</sub>", muted),
    ]
    # the keyphasor: a notch on the shaft, a pickup at the side, a pulse once a turn
    kx, ky = fig.point(ox, oy, shaft, -40)
    px0, py0 = fig.point(cx, cy, house, -40)
    px1, py1 = fig.point(cx, cy, house + 26, -40)
    parts += [
        fig.circle(kx, ky, 3.5, fg, colors.background, 1.5),
        fig.line(px0, py0, px1, py1, fg, 5.0),
        fig.text(px1 + 4, py1 + 16, "keyphasor", muted, anchor="start"),
    ]
    return fig.svg(330, 210, "".join(parts))


def side_svg() -> str:
    """The opening rotor from the side: the shaft between bearings 1 and 2, bowed by δ<sub>b</sub> at midspan (the
    arc dashed), the disk at midspan with its heavy spot, a probe pair 40 mm inboard of each bearing, and each
    bearing on a pedestal carrying a velocity transducer."""
    fg, muted, faint, mass, force = colors.foreground, colors.muted, colors.faint, colors.mass[0], colors.force
    left, right, axis = 40.0, 300.0, 92.0
    mid = (left + right) / 2
    sag = 18.0
    pts = [
        (float(x), axis - sag * math.sin(math.pi * (x - left) / (right - left)))
        for x in range(int(left), int(right) + 1, 4)
    ]
    parts = [
        fig.line(left - 16, axis, right + 16, axis, faint, 1.0, "4 3"),
        fig.curve(pts, fg, 2.5),
        fig.line(mid, axis - sag - 34, mid, axis - sag + 34, mass, 6.0),
        fig.circle(mid, axis - sag - 26, 4, force, force),
        fig.arrow(mid + 30, axis, mid + 30, axis - sag, muted, 1.0),
        fig.math_label(mid + 46, axis - sag / 2 + 4, "δ<sub>b</sub>", muted),
        fig.text(mid, axis - sag - 44, "disk, heavy spot", muted),
    ]
    for x, name in ((left, "1"), (right, "2")):
        inboard = x + (16 if x == left else -16)
        parts += [
            fig.rect(x - 9, axis - 6, 18, 18, fg, colors.background, 1.5),
            fig.rect(x - 16, axis + 12, 32, 22, fg, mass, 1.5, opacity=0.15),
            fig.line(x, axis + 34, x, axis + 54, fg, 1.5),
            fig.line(x - 18, axis + 56, x + 18, axis + 56, muted, 2.0),
            fig.rect(x + 16, axis + 16, 8, 10, force, force, 1.0),
            fig.line(inboard, axis - 18, inboard, axis - 30, fg, 4.0),
            fig.text(x, axis + 74, f"bearing {name}", muted),
        ]
    parts += [
        fig.text(left + 16, axis - 36, "probes", muted, anchor="start"),
        fig.text(right - 30, axis + 30, "velocity", force, anchor="end"),
    ]
    return fig.svg(340, 190, "".join(parts))


FIGURES = {"fig:probes": probes_svg, "fig:side": side_svg}
