"""The notes' figures: SVG drawn from the theme's colors when the notes are laid out.

A notes file shows a figure with ``<img src="fig:<name>" width=… height=…>`` in a centered table cell, and a
figure module builds it (``course/<page>_figures.py``): a function returning SVG text from `colors` (so it follows
the theme, as the plots do), named in that module's ``FIGURES`` dict. The page module passes that dict to the
notes that show it, ``load_notes(<file>, figures=<page>_figures.FIGURES, …)``, which `register`s it, so a
new figure module touches no shared list. `notes_view.NotesBrowser` finds a name (`build`) and draws it
with `notes_render.figure`. Nothing here needs Qt (#316 D7): a label's width, which places its sub- and
superscripts, comes from `measure`, Qt's metrics in the app and `font_metrics`' tables without it.

The house style, so the figures read as one set:

- Draw with the primitives here (`line`, `arrow`, `circle`, `arc`, `text`, `spring`, `damper`, `ground`,
  `floor`, `upright` to stand a spring or damper up, `curve` and `area` for a plotted line and the area under it,
  `svg` for the frame), in `colors.foreground` for what the figure is about, `colors.muted` for axes and
  guides, `colors.faint` for construction lines, and a `colors.mass[i]` or `colors.force` where the plots use
  that color for the same thing (the mass, the force).
- Label symbols with `math_label` (`text(..., italic=True)`): set in the notes' math font (`maths.FONT`), as
  ``<m>`` is; ``k<sub>1</sub>``, ``Ω<sup>2</sup>`` and `UPRIGHT` work in it (drawn as separate texts, since Qt's SVG
  ignores a tspan's shift: never ``baseline-shift`` or ``dy``). Words stay in the UI's font, named
  (``font_metrics.SANS_FAMILY``, the one their widths were measured in), not a generic ``sans-serif``: macOS has
  no such family, and Qt then searched its aliases (41 ms) and drew them in the system's.
- 13 px labels (`FONT`), lines 1.5 px (1 px for guides), about 360 px wide: the narrowest Theory tab is ~400 px
  with the window at 1280 px, less its table cell's padding (the rotor's older figures are wider, and scroll there).

The exported notes show each figure as `exported` makes it, frozen in `native/data/figures/` (`native_data`)
until it's drawn in Rust: rerun `scripts/export_native_data.py` after changing one.

Working on it: `tests/test_notes_markup.py` checks every ``fig:`` name in the notes has a figure, and draws each in
every theme; `tests/test_native_data.py` that the frozen ones are current.
"""

from __future__ import annotations

import dataclasses
import html as html_lib
import math
import re
from collections.abc import Callable
from typing import Any

from . import font_metrics, style
from .maths import FONT as MATH_FONT
from .style import colors

FONT = 13  # px, the labels' size


# Every figure loaded, by name: `links.load_notes(name, figures=…)` adds the figures of the notes it loads.
FIGURES: dict[str, Callable[[], str]] = {}


def register(found: dict[str, Callable[[], str]]) -> None:
    """Add a figure module's FIGURES (``fig:`` name → the function that draws it)."""
    for name, draw in found.items():
        if FIGURES.get(name, draw) is not draw:
            raise ValueError(f"two figures are named {name}")
        FIGURES[name] = draw


def all_figures() -> dict[str, Callable[[], str]]:
    """Every figure in the notes: loads every page's notes (which registers their figures) first."""
    from . import links
    from .notes_pages import page_html

    for _, pages in links.COURSE:
        for page, _, _ in pages:
            page_html(page)
    return dict(FIGURES)


def build(name: str) -> Callable[[], str] | None:
    """The function that draws figure `name` (``fig:…``), or None. The notes that show it registered it."""
    return FIGURES.get(name)


# ------------------------------------------------------------------ as the exported notes show them
EXPORT_SCALE = 1.4  # a figure is drawn ~360 px wide for the app's old notes pane; a browser's column has the room
SVG_COLOR = re.compile(r"""\s(fill|stroke)=(['"])(#0[0-9a-f]{5})\2""")
SVG_TAG = re.compile(r"<[a-zA-Z][^<>]*>")


def exported(name: str) -> str:
    """Figure `name` (without ``fig:``) as the exported notes show it (`native/notes`, from `native_data.figures`):
    drawn in `probe`'s theme, its colors the stylesheet's (`themed`), named for a screen reader by the docstring
    of the function that draws it, and `EXPORT_SCALE` times its size (its viewBox keeps the drawing)."""
    draw = build(f"fig:{name}")
    if draw is None:
        raise KeyError(f"no figure module registered fig:{name}")
    themed_by, roles = probe()
    before = style.current()
    style.set_theme(themed_by)
    try:
        svg = draw()
    finally:
        style.set_theme(before)
    doc = (draw.__doc__ or "").strip().split("\n\n")[0]
    if not doc:
        raise ValueError(f"{draw.__qualname__} draws a figure with no docstring to name it by")
    label = html_lib.escape(" ".join(doc.split()), quote=True)
    named = svg.replace("<svg ", f'<svg role="img" aria-label="{label}" ', 1)
    out = themed(named, roles)

    def size(m: re.Match[str]) -> str:
        return f"{m.group(1)}='{round(float(m.group(2)) * EXPORT_SCALE, 1)}'"

    end = out.index(">")
    return re.sub(r"\b(width|height)=['\"]([\d.]+)['\"]", size, out[:end], count=2) + out[end:]


def probe() -> tuple[style.Theme, dict[str, str]]:
    """Light, each of its color roles given a color of its own no theme uses (#0nnnnn), and the role each stands
    for: a figure drawn in it says, color by color, which role it drew with."""
    base = style.THEMES["Light"]
    roles: dict[str, str] = {}

    def own(role: str) -> str:
        color = f"#0{len(roles) + 1:05x}"
        roles[color] = role
        return color

    changes: dict[str, Any] = {}
    for f in dataclasses.fields(base):
        name, value = f.name.replace("_", "-"), getattr(base, f.name)
        if isinstance(value, str) and value.startswith("#"):
            changes[f.name] = own(name)
        elif isinstance(value, tuple) and value and all(isinstance(v, str) for v in value):
            changes[f.name] = tuple(own(f"{name}-{i}") for i in range(len(value)))
        elif isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            changes[f.name] = {k: own(f"{name}-{k}") for k in value}
    return dataclasses.replace(base, **changes), roles


def themed(svg: str, roles: dict[str, str]) -> str:
    """`svg` (drawn in `probe`'s theme) with each color a role's CSS variable, so the stylesheet's theme paints it:
    a tag's `fill='#0nnnnn'` and `stroke=…` become its `style="fill:var(--role)"`."""

    def tag(m: re.Match[str]) -> str:
        props: list[str] = []

        def take(a: re.Match[str]) -> str:
            props.append(f"{a.group(1)}:var(--{roles[a.group(3)]})")
            return ""

        t = SVG_COLOR.sub(lambda a: take(a) if a.group(3) in roles else a.group(0), m.group(0))
        if not props:
            return t
        end = -2 if t.endswith("/>") else -1
        return f'{t[:end]} style="{";".join(props)}"{t[end:]}'

    out = SVG_TAG.sub(tag, svg)
    if left := sorted({c for c in re.findall(r"#0[0-9a-f]{5}\b", out) if c in roles}):
        raise ValueError(f"a figure kept {left}: only fill and stroke take a theme's colors")
    return out


# ------------------------------------------------------------------ primitives
SCRIPT = re.compile(r"<(sub|sup)>(.*?)</\1>")
SCRIPT_SIZE = 0.72  # a sub- or superscript's size over its text's
SCRIPT_SHIFT = {"sub": 0.3, "sup": -0.42}  # and how far it drops (rises), over the text's size
UPRIGHT = "<tspan font-style='normal'>{}</tspan>"  # a stretch upright inside a math_label (a digit, a unit)


def text(x: float, y: float, s: str, color: str, anchor: str = "middle", italic: bool = False, size: int = FONT) -> str:
    """Text at (x, y). `s` may hold ``<sub>…</sub>`` and ``<sup>…</sup>``: Qt's SVG renderer ignores a tspan's
    shift (``baseline-shift``, ``dy``), so each piece is a text of its own, placed by the font's widths."""
    if SCRIPT.search(s):
        return _scripted(x, y, s, color, anchor, italic, size)
    return _text(x, y, s, color, anchor, italic, size)


def _text(x: float, y: float, s: str, color: str, anchor: str, italic: bool, size: float) -> str:
    style = f" font-style='italic' font-family='{MATH_FONT}'" if italic else ""
    return f"<text x='{x:.1f}' y='{y:.1f}' fill='{color}' font-size='{size:g}' text-anchor='{anchor}'{style}>{s}</text>"


# How wide a label sets, in px: `font_metrics`' tables, or the toolkit's own measure (`notes_render.install`).
measure: Callable[[str, bool, float], float] = font_metrics.width


def _width(s: str, italic: bool, size: float) -> float:
    return measure(s, italic, size)


def _scripted(x: float, y: float, s: str, color: str, anchor: str, italic: bool, size: float) -> str:
    pieces: list[tuple[str, float, float]] = []  # (text, size, baseline shift)
    at = 0
    for m in SCRIPT.finditer(s):
        if m.start() > at:
            pieces.append((s[at : m.start()], size, 0.0))
        pieces.append((m.group(2), size * SCRIPT_SIZE, size * SCRIPT_SHIFT[m.group(1)]))
        at = m.end()
    if at < len(s):
        pieces.append((s[at:], size, 0.0))
    widths = [_width(t, italic, z) for t, z, _ in pieces]
    start = x - {"start": 0.0, "middle": sum(widths) / 2, "end": sum(widths)}[anchor]
    out = []
    for (t, z, shift), w in zip(pieces, widths, strict=True):
        out.append(_text(start, y + shift, t, color, "start", italic, z))
        start += w
    return "".join(out)


def line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.5, dash: str = "") -> str:
    d = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' stroke-width='{width}'{d}/>"


def head(x: float, y: float, angle: float, color: str, size: float = 9.0) -> str:
    """An arrowhead with its tip at (x, y), pointing along `angle` (radians, SVG axes: y down)."""
    pts = [(x, y)]
    for side in (-1, 1):
        a = angle + math.pi - side * 0.4
        pts.append((x + size * math.cos(a), y + size * math.sin(a)))
    return "<polygon points='" + " ".join(f"{px:.1f},{py:.1f}" for px, py in pts) + f"' fill='{color}'/>"


def arrow(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.5, dash: str = "") -> str:
    return line(x1, y1, x2, y2, color, width, dash) + head(x2, y2, math.atan2(y2 - y1, x2 - x1), color)


def circle(
    x: float, y: float, r: float, stroke: str = "none", fill: str = "none", width: float = 1.5, dash: str = ""
) -> str:
    d = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.1f}' stroke='{stroke}' fill='{fill}' stroke-width='{width}'{d}/>"


def point(cx: float, cy: float, r: float, deg: float) -> tuple[float, float]:
    """The point at `deg` (counterclockwise from +x, as on the page) on a circle; SVG's y points down."""
    a = math.radians(deg)
    return cx + r * math.cos(a), cy - r * math.sin(a)


def arc(
    cx: float, cy: float, r: float, start: float, end: float, color: str, width: float = 1.5, arrow: bool = False
) -> str:
    """An arc counterclockwise from `start` to `end` degrees, with an arrowhead at `end` if asked."""
    x1, y1 = point(cx, cy, r, start)
    x2, y2 = point(cx, cy, r, end)
    large = 1 if (end - start) % 360 > 180 else 0
    path = (
        f"<path d='M {x1:.1f} {y1:.1f} A {r:.1f} {r:.1f} 0 {large} 0 {x2:.1f} {y2:.1f}' fill='none' "
        f"stroke='{color}' stroke-width='{width}'/>"
    )
    if arrow:  # the tangent, counterclockwise on the page, is clockwise in SVG's axes
        path += head(x2, y2, -math.radians(end) - math.pi / 2, color)
    return path


def svg(width: int, height: int, body: str) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' font-family='{font_metrics.SANS_FAMILY}'>"
        f"<rect x='0.5' y='0.5' width='{width - 1}' height='{height - 1}' fill='{colors.background}' "
        f"stroke='{colors.faint}'/>{body}</svg>"
    )


def rect(
    x: float, y: float, w: float, h: float, stroke: str, fill: str = "none", width: float = 1.5, opacity: float = 1.0
) -> str:
    return (
        f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' stroke='{stroke}' fill='{fill}' "
        f"fill-opacity='{opacity}' stroke-width='{width}'/>"
    )


def spring(x1: float, x2: float, y: float, color: str, coils: int = 6, amplitude: float = 8.0) -> str:
    """A horizontal coil spring from x1 to x2 at height y: straight leads and a zigzag between."""
    lead = 0.15 * (x2 - x1)
    a, b = x1 + lead, x2 - lead
    pts = [(x1, y), (a, y)]
    for i in range(2 * coils):
        pts.append((a + (i + 0.5) * (b - a) / (2 * coils), y + (amplitude if i % 2 == 0 else -amplitude)))
    pts += [(b, y), (x2, y)]
    return (
        "<polyline points='" + " ".join(f"{px:.1f},{py:.1f}" for px, py in pts) + f"' fill='none' stroke='{color}' "
        "stroke-width='1.5' stroke-linejoin='round'/>"
    )


def damper(x1: float, x2: float, y: float, color: str, half: float = 9.0) -> str:
    """A horizontal dashpot from x1 to x2 at height y: a cylinder open to the right, a piston in it."""
    mid = (x1 + x2) / 2
    left, right = mid - 18, mid + 14
    return "".join(
        [
            line(x1, y, left, y, color),
            line(left, y - half, left, y + half, color),
            line(left, y - half, right, y - half, color),
            line(left, y + half, right, y + half, color),
            line(mid + 2, y - half + 3, mid + 2, y + half - 3, color, 2.5),
            line(mid + 2, y, x2, y, color),
        ]
    )


def ground(x: float, y1: float, y2: float, color: str, side: int = -1) -> str:
    """A fixed wall at x from y1 to y2, hatched on the `side` away from the system (-1: its left)."""
    parts = [line(x, y1, x, y2, color, 2.0)]
    step = 9.0
    y = y1 + 4
    while y < y2:
        parts.append(line(x, y, x + side * 8, y + 8, color, 1.0))
        y += step
    return "".join(parts)


def math_label(x: float, y: float, s: str, color: str, anchor: str = "middle", size: int = FONT + 2) -> str:
    """A symbol, in the math font's italic, a little larger than the words (its x-height is smaller)."""
    return text(x, y, s, color, anchor, italic=True, size=size)


def floor(x1: float, x2: float, y: float, color: str) -> str:
    """A fixed floor at y from x1 to x2, hatched below."""
    parts = [line(x1, y, x2, y, color, 2.0)]
    x = x1 + 4
    while x < x2:
        parts.append(line(x, y, x - 8, y + 8, color, 1.0))
        x += 9.0
    return "".join(parts)


def upright(x: float, y_top: float, y_bottom: float, draw: Callable[[float, float, float], str]) -> str:
    """A horizontal element (`spring`, `damper`: drawn by `draw(x1, x2, y)`) stood upright at x, from y_top
    down to y_bottom."""
    return f"<g transform='translate({x:.1f} {y_top:.1f}) rotate(90)'>{draw(0.0, y_bottom - y_top, 0.0)}</g>"


def curve(points: list[tuple[float, float]], color: str, width: float = 1.5, dash: str = "") -> str:
    """A line through `points` (a plotted curve)."""
    d = f" stroke-dasharray='{dash}'" if dash else ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='{width}' stroke-linejoin='round'{d}/>"


def area(points: list[tuple[float, float]], fill: str, opacity: float = 0.25) -> str:
    """A filled region bounded by `points` (closed back to the first), unstroked: the area under a curve."""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f"<polygon points='{pts}' fill='{fill}' fill-opacity='{opacity}' stroke='none'/>"
