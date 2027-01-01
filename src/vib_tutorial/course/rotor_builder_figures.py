"""The Rotor builder notes' figures (see `figures`): a stepped shaft cut into sections and elements, its nodes, a
disk of radii R and r and thickness t_d, the bearings as springs and dampers to the ground, and a seal; a node's
four DOFs; a bearing in its pedestal; and the transfer-matrix model, masses at stations on a massless shaft.

Working on it: each is a sketch of what the text says, with no numbers of its own to tie; `tests/test_notes_markup.py`
draws each in every theme."""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors


def model_svg() -> str:
    """A rotor as the page builds it: three sections (the middle one bored, D and d), each cut into elements
    between nodes; a disk at a node; a bearing at each end; a seal."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    shaft, disc, spring = colors.mass[0], colors.mass[1], colors.force
    cy = 96.0
    # (z0, z1, half-height) of each section, and its elements
    sections = ((34.0, 110.0, 12.0, 2), (110.0, 230.0, 20.0, 3), (230.0, 306.0, 12.0, 2))
    parts = [fig.arrow(14, cy, 330, cy, faint, 1.0), fig.text(326, cy + 16, "z", fg, italic=True)]
    nodes: set[float] = set()
    for z0, z1, h, n in sections:
        parts.append(fig.rect(z0, cy - h, z1 - z0, 2 * h, shaft, shaft, 1.5, 0.25))
        for i in range(n + 1):
            nodes.add(z0 + i * (z1 - z0) / n)
    parts.append(fig.line(110, cy - 8, 230, cy - 8, shaft, 1.0, "4,3"))  # the bore
    parts.append(fig.line(110, cy + 8, 230, cy + 8, shaft, 1.0, "4,3"))
    for z in sorted(nodes):
        parts.append(fig.circle(z, cy, 2.8, fg, fg))
    # the disk at z = 190
    parts += [
        fig.rect(184, cy - 58, 12, 116, disc, disc, 1.5, 0.35),
        fig.text(190, cy - 64, "disc", fg),
        fig.line(202, cy, 202, cy - 58, muted, 1.0),
        fig.math_label(206, cy - 34, "R", fg, "start"),
    ]
    # bearings: a spring and a damper from each end node down to the ground
    for z in (34.0, 306.0):
        parts += [
            fig.upright(z - 8, cy + 12, cy + 62, lambda a, b, y: fig.spring(a, b, y, fg, 4, 5.0)),
            fig.upright(z + 9, cy + 12, cy + 62, lambda a, b, y: fig.damper(a, b, y, fg, 6.0)),
            fig.floor(z - 22, z + 24, cy + 62, fg),
        ]
    parts.append(fig.text(34, cy + 84, "bearing", fg))
    parts.append(fig.text(306, cy + 84, "bearing", fg))
    # a seal round the first section
    parts += [
        fig.rect(64, cy - 26, 20, 9, spring, spring, 1.0, 0.4),
        fig.rect(64, cy + 17, 20, 9, spring, spring, 1.0, 0.4),
        fig.text(74, cy - 32, "seal", fg),
    ]
    # labels: a section's D and d, an element, a node
    parts += [
        fig.math_label(130, cy - 26, "D", fg),
        fig.math_label(130, cy + 5, "d", fg),
        fig.text(268, cy - 22, "section", fg),
        fig.line(110, cy + 30, 150, cy + 30, muted, 1.0),
        fig.line(110, cy + 25, 110, cy + 35, muted, 1.0),
        fig.line(150, cy + 25, 150, cy + 35, muted, 1.0),
        fig.text(130, cy + 48, "element", fg),
        fig.text(258, cy + 30, "node", fg, "start"),
        fig.line(256, cy + 26, 232, cy + 3, muted, 1.0),
    ]
    return fig.svg(340, 196, "".join(parts))


def node_svg() -> str:
    """A node on the shaft, the shaft's axis along z drawn slanting into the page: its displacements x and y and
    its slopes θ_x (the axis turning toward x) and θ_y (toward y)."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    shaft, dof = colors.mass[0], colors.force
    cx, cy = 160.0, 120.0
    ux, uy = math.cos(math.radians(32.0)), -math.sin(math.radians(32.0))  # z, into the page
    parts = [
        fig.line(cx - 130 * ux, cy - 130 * uy, cx + 150 * ux, cy + 150 * uy, shaft, 4.0),
        fig.text(cx + 158 * ux, cy + 158 * uy + 4, "z", fg, "start", italic=True),
        fig.circle(cx, cy, 5.0, fg, fg),
        fig.arrow(cx, cy, cx + 64, cy, dof, 2.0),
        fig.math_label(cx + 68, cy + 18, "x", dof, "start"),
        fig.arrow(cx, cy, cx, cy - 70, dof, 2.0),
        fig.math_label(cx - 8, cy - 64, "y", dof, "end"),
        # the slopes: the axis, tilted toward x and toward y
        fig.line(cx, cy, cx + 90 * ux + 22, cy + 90 * uy, faint, 1.0, "4 3"),
        fig.line(cx, cy, cx + 90 * ux, cy + 90 * uy - 24, faint, 1.0, "4 3"),
        fig.arc(cx, cy, 70.0, 20.0, 31.0, dof, 1.5),
        fig.math_label(*fig.point(cx, cy, 84, 20.0), "θ<sub>x</sub>", dof, "start"),
        fig.arc(cx, cy, 52.0, 33.0, 52.0, dof, 1.5),
        fig.math_label(*fig.point(cx, cy, 58, 60.0), "θ<sub>y</sub>", dof, "start"),
        fig.text(14, 226, "the slopes: the axis turning toward x, and toward y", muted, "start"),
    ]
    return fig.svg(360, 240, "".join(parts))


def pedestal_svg() -> str:
    """One direction of a bearing in its pedestal: the journal, the bearing's spring and damper across the gap to
    the pedestal's mass, and the pedestal's support to the ground."""
    fg, muted = colors.foreground, colors.muted
    shaft, block = colors.mass[0], colors.mass[1]
    x = 150.0
    journal, top, bottom, ground = 44.0, 116.0, 154.0, 224.0
    parts = [
        fig.circle(x, journal, 18.0, shaft, shaft, 1.5).replace("fill=", "fill-opacity='0.25' fill="),
        fig.text(x + 28, journal + 5, "journal, at its node", fg, "start"),
        fig.upright(x - 10, journal + 18, top, lambda a, b, y: fig.spring(a, b, y, fg, 4, 5.0)),
        fig.upright(x + 11, journal + 18, top, lambda a, b, y: fig.damper(a, b, y, fg, 6.0)),
        fig.math_label(x + 30, journal + 50, "K<sub>b</sub>, C<sub>b</sub>", fg, "start"),
        fig.rect(x - 40, top, 80, bottom - top, block, block, 1.5, 0.3),
        fig.math_label(x, top + 24, "m<sub>P</sub>", fg),
        fig.text(x + 50, top + 24, "pedestal", fg, "start"),
        fig.upright(x - 10, bottom, ground, lambda a, b, y: fig.spring(a, b, y, fg, 4, 5.0)),
        fig.upright(x + 11, bottom, ground, lambda a, b, y: fig.damper(a, b, y, fg, 6.0)),
        fig.math_label(x + 30, bottom + 40, "k<sub>P</sub>, c<sub>P</sub>", fg, "start"),
        fig.floor(x - 40, x + 40, ground, fg),
        fig.arrow(x - 70, journal + 10, x - 70, journal - 14, muted, 1.2),
        fig.math_label(x - 76, journal, "y", fg, "end"),
        fig.arrow(x - 70, top + 30, x - 70, top + 6, muted, 1.2),
        fig.math_label(x - 76, top + 20, "y<sub>P</sub>", fg, "end"),
        fig.text(14, 250, "the same sideways, with its own masses and supports", muted, "start"),
    ]
    return fig.svg(360, 262, "".join(parts))


def transfer_svg() -> str:
    """The transfer-matrix model: the shaft's mass lumped at stations on a massless shaft; a field matrix F
    carries the state z = [w, θ, M, V] along each stretch, a point matrix P across each station."""
    fg, muted, faint = colors.foreground, colors.muted, colors.faint
    shaft, mass, state = colors.mass[0], colors.mass[1], colors.force
    cy, x0, x1, n = 96.0, 36.0, 324.0, 4
    step = (x1 - x0) / n
    parts = [
        fig.line(x0, cy, x1, cy, shaft, 2.5),
        fig.text(x0, cy + 40, "pinned", muted),
        fig.text(x1, cy + 40, "pinned", muted),
    ]
    for x in (x0, x1):
        parts += [
            f"<polygon points='{x:.1f},{cy:.1f} {x - 9:.1f},{cy + 16:.1f} {x + 9:.1f},{cy + 16:.1f}' fill='none' stroke='{fg}' stroke-width='1.5'/>",
            fig.floor(x - 14, x + 14, cy + 16, fg),
        ]
    for i in range(1, n):
        x = x0 + i * step
        parts += [
            fig.circle(x, cy, 9.0, mass, mass, 1.5),
            fig.math_label(x, cy + 30, f"m<sub>{i}</sub>", fg),
            fig.math_label(x, cy - 44, f"P<sub>{i}</sub>", state),
            fig.line(x, cy - 38, x, cy - 14, state, 1.0),
        ]
    for i in range(n):
        xm = x0 + (i + 0.5) * step
        parts += [
            fig.math_label(xm, cy - 14, f"F<sub>{i + 1}</sub>", state),
        ]
    parts += [
        fig.math_label(x0 + 4, cy - 44, "z<sub>0</sub>", fg, "start"),
        fig.math_label(x1 - 4, cy - 44, "z<sub>4</sub>", fg, "end"),
        fig.line(x0, 164, x1, 164, faint, 1.0),
        fig.math_label(
            180,
            188,
            "z<sub>4</sub> = F<sub>4</sub>P<sub>3</sub>F<sub>3</sub>P<sub>2</sub>F<sub>2</sub>P<sub>1</sub>F<sub>1</sub>z<sub>0</sub>",
            fg,
        ),
        fig.text(180, 214, "z = [w, θ, M, V] at each station", muted),
    ]
    return fig.svg(360, 230, "".join(parts))


FIGURES = {
    "fig:rotor-model": model_svg,
    "fig:node-dofs": node_svg,
    "fig:pedestal": pedestal_svg,
    "fig:transfer": transfer_svg,
}
