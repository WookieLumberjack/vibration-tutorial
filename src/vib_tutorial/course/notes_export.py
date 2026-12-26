"""The notes as static HTML and SVG: every page's Theory, readable in a browser with no Qt (#478 item 9).

`export(out, theme)` writes a page's notes to `<out>/<page>.html` for every page in the course's order, the
glossary to `glossary.html` and the contents to `index.html`, with the bundled fonts in `<out>/fonts` and KaTeX in
`<out>/katex`. Each page is `notes_pages.page_html`'s, made to stand alone by `standalone`:

- an `<eq>`'s image (`eq:` key) becomes its LaTeX, which KaTeX typesets in the browser (#915): selectable,
  searchable and copyable, with MathML beside it for screen readers. KaTeX is the package's own copy (`KATEX_DIR`,
  version `KATEX`, its script's and stylesheet's hashes `KATEX_JS` and `KATEX_CSS`), copied beside the notes, so
  they work offline. Until it has (or with no JavaScript), the equation's plain text shows, and screen readers read
  it as its `aria-label`, which the typesetting takes off once MathML is there. With `equations="svg"`, it's an
  SVG instead, typeset by `maths.equation_svg` in the theme's text color (outlines: not selectable, ~5× the bytes);
- a figure (`fig:` name) becomes its SVG, drawn by its figure module in `_probe`'s theme, each color one no theme
  uses, then each `fill`/`stroke` turned into its role's CSS variable (`themed`), so the stylesheet paints it in
  any theme;
- a `page:` link becomes a link to that page's file, at the same anchor; a goal's *Try it · Practice it*, which
  sets up the running page, goes, since there's no page to set up, and a recap's problem keeps its title as text;
- inline math keeps its STIX Two Text and the text its IBM Plex Sans, from the bundled fonts.

Every page shares `notes.css` (`stylesheet`: the fonts, the page's look, and each of `style.THEMES`' colors as CSS
variables) and `notes.js` (`SCRIPT`), which picks the theme before the page paints: `?theme=<name>` (the egui app
passes its own, `notes_link.rs`), else the one chosen last, else the system's light or dark, and carries it on in
the pages' links.

None of that needs Qt: `maths`, `figures` and `style` are Qt-free, and a figure's labels are measured from
`font_metrics`' tables. A page's notes still come from its module, which for a page not yet rebuilt is a Qt
widget's (see `notes_pages`), so exporting those loads Qt's libraries without using them. `scripts/export_notes.py`
runs it.

Working on it: `tests/test_notes_export.py` exports the glossary and a page and checks what they hold, checks the
copy of KaTeX is the pinned build, and runs it (in QuickJS) over every equation the course loads, so each parses;
`test_qt_free` imports this module without Qt.
"""

from __future__ import annotations

import dataclasses
import html as html_lib
import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import figures, links, maths, style
from .notes_pages import GLOSSARY, page_html

FONTS = Path(__file__).resolve().parent.parent / "fonts"
TEXT_PX = 16  # the text's size in a browser; the equations are typeset to match it
EQ_IMG = re.compile(r'<img src="eq:([0-9a-f]+)"(?: alt="([^"]*)")?[^>]*>')
FIG_IMG = re.compile(r'<img src="fig:([^"]+)"[^>]*>')
PAGE_LINK = re.compile(r'href="page:([a-z_]+)(#[^"]*)?"')
# A goal's "Try it · Practice it" (`links.goals`) sets up the running page: with no page, the pair goes.
GOAL_ACTIONS = re.compile(r' <a href="trial:[^"]*">[^<]*</a> · <a href="practice:[^"]*">[^<]*</a>')
# KaTeX for the "katex" equations: the package's copy (its script and stylesheet as npm's katex@KATEX ships them,
# by their sha384 hashes, and its woff2 fonts), copied beside the notes; the tests run the same script.
KATEX = "0.19.1"
KATEX_DIR = Path(__file__).resolve().parent.parent / "katex"
KATEX_JS = "sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE"
KATEX_CSS = "sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG"
# a failure shows the LaTeX in red; HTML to see, MathML beside it for screen readers
KATEX_OPTIONS = {"displayMode": True, "throwOnError": False, "strict": "error", "output": "htmlAndMathml"}
EQUATIONS = ("svg", "katex")
INLINE_MATH_STYLE = ' style="font-family:\'STIX Two Text\'; white-space:nowrap"'  # Qt's, on each <m>
ACTION_LINK = re.compile(r'<a href="(?:trial|practice):[^"]*">(.*?)</a>', re.S)  # a recap's problem: its title


def file_name(name: str) -> str:
    return f"{name}.html"


def _font_faces() -> str:
    faces = []
    for path in sorted(FONTS.glob("*.otf")):
        family = "STIX Two Text" if path.name.startswith("STIX") else "IBM Plex Sans"
        stem = path.stem.split("-", 1)[1]
        weight = "bold" if "Bold" in stem else "normal"
        slant = "italic" if "Italic" in stem else "normal"
        faces.append(
            f"@font-face {{ font-family: '{family}'; src: url('fonts/{path.name}'); "
            f"font-weight: {weight}; font-style: {slant}; }}"
        )
    return "\n".join(faces)


def slug(theme: str) -> str:
    """A theme's name as the notes' stylesheet and `?theme=` spell it: "Light" is light."""
    return theme.lower().replace(" ", "-")


def color_roles(theme: style.Theme) -> dict[str, str]:
    """Every color role of `theme` by its CSS name ("mass-0", "energy-added", "force"), and the page's own: its text,
    background and links (Light keeps the platform's palette for those, so they fall back to the plots' colors)."""
    out: dict[str, str] = {}
    for f in dataclasses.fields(theme):
        name, value = f.name.replace("_", "-"), getattr(theme, f.name)
        if isinstance(value, str) and value.startswith("#"):
            out[name] = value
        elif isinstance(value, tuple) and value and all(isinstance(v, str) for v in value):
            out.update({f"{name}-{i}": v for i, v in enumerate(value)})
        elif isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            out.update({f"{name}-{k}": v for k, v in value.items()})
    out["page-text"] = theme.text or theme.foreground
    out["page-background"] = theme.base or theme.background
    out["page-link"] = theme.link or theme.mass[0]
    return out


def _probe() -> tuple[style.Theme, dict[str, str]]:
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


SVG_COLOR = re.compile(r"""\s(fill|stroke)=(['"])(#0[0-9a-f]{5})\2""")
SVG_TAG = re.compile(r"<[a-zA-Z][^<>]*>")


def themed(svg: str, roles: dict[str, str]) -> str:
    """`svg` (drawn in `_probe`'s theme) with each color a role's CSS variable, so the stylesheet's theme paints it:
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


def standalone(name: str, html: str, equations: str = "katex") -> str:
    """Page `name`'s notes `html` (`page_html`'s) as a document of its own, its equations for KaTeX or as SVG and its
    figures in the stylesheet's colors: see the module."""
    if equations not in EQUATIONS:
        raise ValueError(f"equations are one of {EQUATIONS}, not {equations!r}")
    probe, roles = _probe()

    def equation(m: re.Match[str]) -> str:
        latex = maths.EQUATIONS[m.group(1)]
        alt = m.group(2) or ""
        if equations == "katex":
            tex = html_lib.escape(latex, quote=True)
            return f'<span class="eq" role="math" aria-label="{alt}" data-tex="{tex}">{alt}</span>'
        svg = maths.equation_svg(latex, TEXT_PX, "currentColor")
        return f'<span class="eq" role="img" aria-label="{alt}">{svg}</span>'

    def figure(m: re.Match[str]) -> str:
        draw = figures.build(f"fig:{m.group(1)}")
        if draw is None:
            raise KeyError(f"{name}'s notes show fig:{m.group(1)}, which no figure module registered")
        before = style.current()
        style.set_theme(probe)
        try:
            svg = draw()
        finally:
            style.set_theme(before)
        return f'<span class="fig">{themed(svg, roles)}</span>'

    body = EQ_IMG.sub(equation, html)
    body = FIG_IMG.sub(figure, body)
    body = PAGE_LINK.sub(lambda m: f'href="{file_name(m.group(1))}{m.group(2) or ""}"', body)
    body = ACTION_LINK.sub(r"\1", GOAL_ACTIONS.sub("", body))
    body = body.replace(INLINE_MATH_STYLE, "")  # the stylesheet's .m
    title = "Glossary of symbols" if name == GLOSSARY else links.title(name)
    nav = f'<p class="nav"><a href="index.html">Contents</a></p>\n{body}'
    return _document(title, nav, katex=equations == "katex" and 'data-tex="' in body)


def _katex_head() -> str:
    """KaTeX's stylesheet and script, from the copy beside the notes, and the line that typesets each `.eq` from its
    LaTeX, then takes off its stand-in name (the MathML is read instead). No integrity attributes: a browser refuses
    them on a file:// page, and the copy is checked against the hashes when it's made."""
    typeset = (
        "document.querySelectorAll('.eq[data-tex]').forEach(e => {"
        f" katex.render(e.dataset.tex, e, {json.dumps(KATEX_OPTIONS)});"
        " e.removeAttribute('role'); e.removeAttribute('aria-label') })"
    )
    return f"""<link rel="stylesheet" href="katex/katex.min.css">
<script defer src="katex/katex.min.js" onload="{html_lib.escape(typeset, quote=True)}"></script>
"""


def _document(title: str, body: str, katex: bool = False) -> str:
    """A page: `notes.css` for its look and `notes.js` for its theme, read before it paints."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<script src="notes.js"></script>
<link rel="stylesheet" href="notes.css">
{_katex_head() if katex else ""}</head>
<body>
{body}
</body>
</html>
"""


def _variables(theme: style.Theme) -> str:
    roles = "; ".join(f"--{k}: {v}" for k, v in color_roles(theme).items())
    return f"color-scheme: {'dark' if theme.dark else 'light'}; {roles}"


def stylesheet(default: str = "Light") -> str:
    """`notes.css`: the fonts, the page's look in its theme's colors, and every theme's colors as CSS variables.
    `default` paints a page nothing chooses for; a system set to dark gets Dark instead (when `default` is light);
    `<html data-theme="…">` (`notes.js`, from `?theme=`) picks any theme by its `slug`."""
    themes = style.THEMES
    blocks = [f":root {{ {_variables(themes[default])} }}"]
    if not themes[default].dark:
        blocks.append(
            f"@media (prefers-color-scheme: dark) {{ :root:not([data-theme]) {{ {_variables(themes['Dark'])} }} }}"
        )
    blocks += [f':root[data-theme="{slug(n)}"] {{ {_variables(t)} }}' for n, t in themes.items()]
    rules = f"""body {{ font-family: 'IBM Plex Sans', sans-serif; font-size: {TEXT_PX}px; line-height: 1.5;
       color: var(--page-text); background: var(--page-background); max-width: 760px; margin: 0 auto; padding: 16px; }}
a {{ color: var(--page-link); }}
.m {{ font-family: 'STIX Two Text', serif; white-space: nowrap; font-size: {maths.INLINE_SIZE}em; }}
.eq > svg, .fig > svg {{ max-width: 100%; height: auto; }}  /* not KaTeX's own: its radicals are SVGs */
.eq[data-tex] {{ display: block; text-align: center; margin: 0.5em 0; }}
.fig {{ display: block; text-align: center; }}
table {{ border-collapse: collapse; }}
td, th {{ padding: 2px 8px; vertical-align: top; }}
.nav {{ font-size: 0.9em; }}"""
    return "\n".join([_font_faces(), *blocks, rules]) + "\n"


# `notes.js`: the theme, before the page paints (#915).
SCRIPT = """// The notes' theme (#915): ?theme=<name> (the app passes its own), else the one chosen last, else the system's
// light or dark (notes.css). Carried on to the next page by its links.
(function () {
  var key = "vib-theme", theme = null;
  try { theme = new URLSearchParams(location.search).get("theme"); } catch (e) {}
  try { if (theme) localStorage.setItem(key, theme); else theme = localStorage.getItem(key); } catch (e) {}
  if (!theme) return;
  theme = theme.toLowerCase();
  document.documentElement.setAttribute("data-theme", theme);
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("a[href]").forEach(function (a) {
      var href = a.getAttribute("href"), at = href.indexOf("#");
      if (!/^[a-z_]+\\.html(#|$)/.test(href)) return;
      var page = at < 0 ? href : href.slice(0, at), anchor = at < 0 ? "" : href.slice(at);
      a.setAttribute("href", page + "?theme=" + encodeURIComponent(theme) + anchor);
    });
  });
})();
"""


def contents() -> str:
    """The index: the course's groups and pages in order, each linking to its notes, and the glossary."""
    parts = [
        "<h1>Vibration tutorial: the notes</h1>",
        f'<p><a href="{file_name(GLOSSARY)}">Glossary of symbols</a></p>',
    ]
    for group, pages in links.COURSE:
        items = "".join(
            f'<li><a href="{file_name(page)}">{html_lib.escape(title)}</a>: {html_lib.escape(about)}</li>'
            for page, title, about in pages
        )
        parts.append(f"<h2>{html_lib.escape(group)}</h2>\n<ul>{items}</ul>")
    return _document("Vibration tutorial: the notes", "\n".join(parts))


def export(out: Path, theme: str = "Light", pages: Sequence[str] | None = None, equations: str = "katex") -> list[Path]:
    """Write the notes of `pages` (every page and the glossary when None) to `out` as static HTML (see the
    module), `theme` the one a page shows when nothing chooses (`stylesheet`), the equations for KaTeX or as SVG
    (`equations`); returns the pages written."""
    if theme not in style.THEMES:
        raise ValueError(f"the theme is one of {sorted(style.THEMES)}, not {theme!r}")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(FONTS, out / "fonts", dirs_exist_ok=True)
    if equations == "katex":
        shutil.copytree(KATEX_DIR, out / "katex", dirs_exist_ok=True)  # its script, stylesheet, fonts and license
    (out / "notes.css").write_text(stylesheet(theme), encoding="utf-8")
    (out / "notes.js").write_text(SCRIPT, encoding="utf-8")
    names = [GLOSSARY, *links.order()] if pages is None else list(pages)
    written = []
    for name in names:
        path = out / file_name(name)
        path.write_text(standalone(name, page_html(name), equations), encoding="utf-8")
        written.append(path)
    index = out / "index.html"
    index.write_text(contents(), encoding="utf-8")
    return [index, *written]
