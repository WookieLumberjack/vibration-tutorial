"""The Nonlinearity & forces page's Theory figures (see `figures`): the force laws of the elements the page adds
(a linear spring, a cubic one, a gap, Coulomb friction), and force identification's y = Gf, G lower triangular
with each column the impulse response shifted down to start at its sample."""

from __future__ import annotations

import math

from . import figures as fig
from .style import colors


def _panel(x0: float, title: str, law, x_label: str) -> str:
    """One force law: force up, stretch (or velocity) across, both through the panel's center."""
    fg, muted, force = colors.foreground, colors.muted, colors.force
    w, mid, half = 66.0, 78.0, 40.0
    cx = x0 + w / 2
    pts = [(cx + 30 * u, mid - half * law(u)) for u in [i / 40 - 1 for i in range(81)]]
    return "".join(
        [
            fig.line(x0 + 2, mid, x0 + w - 2, mid, muted, 0.8),
            fig.line(cx, mid - half - 4, cx, mid + half + 4, muted, 0.8),
            fig.curve(pts, force, 2.0),
            fig.text(cx, 22, title, fg),
            fig.text(cx, mid + half + 22, x_label, muted),
        ]
    )


def laws_svg() -> str:
    """Force against stretch for a linear spring, a hardening cubic one (kδ + k₃δ³), a gap (k_g past ±g, nothing
    inside), and friction's force against velocity (±F_f, whatever the speed)."""
    gap = 0.4
    panels = [
        ("linear", lambda u: 0.8 * u, "stretch"),
        ("cubic", lambda u: 0.35 * u + 0.6 * u**3, "stretch"),
        ("gap", lambda u: 0.0 if abs(u) <= gap else 1.5 * (u - math.copysign(gap, u)), "stretch"),
        ("friction", lambda u: 0.55 * math.tanh(u / 0.03), "velocity"),
    ]
    parts = [_panel(4 + k * 74, *p) for k, p in enumerate(panels)]
    parts += [
        fig.math_label(4 + 2 * 74 + 33 - 12, 72, "−g", colors.muted, size=12),
        fig.math_label(4 + 2 * 74 + 33 + 12, 94, "g", colors.muted, size=12),
    ]
    return fig.svg(302, 150, "".join(parts))


FIGURES = {"fig:laws": laws_svg}  # its fig:markov is the FRF matrix page's now
