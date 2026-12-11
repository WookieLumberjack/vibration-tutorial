"""The Model updating page's Theory figures (see `figures`): the structure tested and the model with its error,
side by side; each one's lag behind the drive at mode 1; and where spring 3 stretches in each of the uniform
chain's modes (its share of the strain energy, which is what each frequency's sensitivity to it is)."""

from __future__ import annotations

import numpy as np

from ..core.modal import modal_analysis
from ..core.model import ChainSystem
from . import figures as fig
from .style import colors


def _chain(y: float, label: str, stiff: bool) -> str:
    """The uniform 4-mass chain on one line; spring 3 drawn heavier and marked × 1.3 if `stiff`."""
    fg, muted, mass, force = colors.foreground, colors.muted, colors.mass[0], colors.force
    wall, gap, w, h = 80.0, 28.0, 26.0, 24.0
    parts = [fig.ground(wall, y - 18, y + 18, muted), fig.text(6, y + 5, label, fg, "start")]
    x = wall
    for i in range(4):
        left = x + gap
        odd = stiff and i == 2
        parts += [
            fig.spring(x, left, y, force if odd else fg, coils=3, amplitude=6.0 if odd else 5.0),
            fig.rect(left, y - h / 2, w, h, mass, mass, 2.0, opacity=0.2),
            fig.math_label(left + w / 2, y + 6, f"m<sub>{i + 1}</sub>", fg, size=13),
        ]
        if odd:
            parts.append(fig.text((x + left) / 2, y - 16, "× 1.3", force))
        x = left + w
    return "".join(parts)


def model_svg() -> str:
    """Above, the structure (the Simulation page's chain), which the virtual test measures; below, the model,
    the same chain with k3 30 % too stiff. Correlation compares their modes; updating changes the model."""
    muted = colors.muted
    parts = [
        _chain(40.0, "structure", stiff=False),
        _chain(128.0, "model", stiff=True),
        fig.arrow(150, 62, 150, 104, muted, 1.2),
        fig.text(158, 88, "correlate, then update", muted, "start"),
    ]
    return fig.svg(302, 158, "".join(parts))


def stretch_svg() -> str:
    """Each mode of the uniform chain, its mass-normalized displacements against position (the wall at 0), with
    spring 3 (between m2 and m3) drawn heavy, and the share of the mode's strain energy it holds."""
    fg, muted, force = colors.foreground, colors.muted, colors.force
    result = modal_analysis(ChainSystem.uniform(4))
    width, top, half = 68.0, 40.0, 26.0
    parts = []
    for r, mode in enumerate(result.modes):
        phi = np.concatenate(([0.0], mode.shape_mass_normalized))
        stretch = np.diff(phi)
        share = 400.0 * stretch[2] ** 2 / mode.omega_n**2
        x0 = 6 + r * (width + 6)
        mid = top + half
        pts = [(x0 + 6 + i * (width - 12) / 4, mid - 1.4 * half * phi[i]) for i in range(5)]
        parts += [
            fig.line(x0 + 4, mid, x0 + width - 4, mid, muted, 0.8, dash="2,2"),
            fig.curve(pts, fg, 1.4),
            fig.line(*pts[2], *pts[3], force, 3.2),
            fig.text(x0 + width / 2, 22, f"mode {r + 1}", fg),
            fig.text(x0 + width / 2, top + 2 * half + 26, f"{100 * share:.0f} %", force),
        ]
        parts += [fig.circle(px, py, 2.2, fg, fg) for px, py in pts[1:]]
    parts.append(fig.text(151, 140, "spring 3's share of the strain energy", muted))
    return fig.svg(302, 150, "".join(parts))


def lag_svg() -> str:
    """Mode 1's lag behind the force against the drive frequency, for the structure and for the model with k3 30 %
    too stiff (each chain's mode 1 alone, as the notes' equation has it), and the drive at the test's mode 1: the
    structure at its resonance, a quarter period behind, the model's resonance above the drive, so less behind."""
    fg, muted, model_color = colors.foreground, colors.muted, colors.mass[0]
    stiff = ChainSystem.uniform(4).stiffness.copy()
    stiff[2] *= 1.3
    structure = modal_analysis(ChainSystem.uniform(4)).modes[0]
    model = modal_analysis(ChainSystem(np.ones(4), stiff, ChainSystem.uniform(4).damping)).modes[0]
    drive = 2 * np.pi * 1.1075  # the opening test's mode 1 (exact modes with noise, the first seed)
    lo, hi = 6.6, 7.4
    x0, x1, y0, y1 = 44.0, 290.0, 30.0, 146.0

    def at(omega: float, lag: float) -> tuple[float, float]:
        return x0 + (omega - lo) / (hi - lo) * (x1 - x0), y0 + lag / 180.0 * (y1 - y0)

    def lag(mode, omega: float) -> float:
        w, z = mode.omega_n, mode.damped.zeta
        return float(np.degrees(np.arctan2(2 * z * w * omega, w * w - omega * omega)))

    omegas = np.linspace(lo, hi, 161)
    parts = [
        fig.line(x0, y1, x1, y1, muted, 0.8),
        fig.line(x0, y0, x0, y1, muted, 0.8),
        fig.line(x0, (y0 + y1) / 2, x1, (y0 + y1) / 2, muted, 0.6, dash="2,3"),
        fig.text(x0 - 4, y0 + 4, "0°", muted, "end"),
        fig.text(x0 - 4, (y0 + y1) / 2 + 4, "90°", muted, "end"),
        fig.text(x0 - 4, y1 + 4, "180°", muted, "end"),
        fig.text((x0 + x1) / 2, y1 + 22, "drive frequency Ω", muted),
        fig.text(x0 - 4, 12, "lag", muted, "end"),
        fig.line(*at(drive, -4), *at(drive, 184), muted, 1.0, dash="4,3"),
        fig.text(at(drive, 0)[0] + 4, 12, "drive", muted, "start"),
    ]
    for mode, color, name, dx in ((structure, fg, "structure", -6), (model, model_color, "model", 6)):
        parts.append(fig.curve([at(o, lag(mode, o)) for o in omegas], color, 1.6))
        px, py = at(drive, lag(mode, drive))
        parts.append(fig.circle(px, py, 3.0, color, color))
        parts.append(fig.text(px + dx, py + 4, name, color, "end" if dx < 0 else "start"))
    return fig.svg(302, 176, "".join(parts))


FIGURES = {"fig:model": model_svg, "fig:stretch": stretch_svg, "fig:lag": lag_svg}
