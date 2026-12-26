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
- a figure (`fig:` name) becomes its SVG, drawn by its figure module in the theme's colors (`style.colors`);
- a `page:` link becomes a link to that page's file, at the same anchor; a goal's *Try it · Practice it*, which
  sets up the running page, goes, since there's no page to set up, and a recap's problem keeps its title as text;
- inline math keeps its STIX Two Text and the text its IBM Plex Sans, from the bundled fonts.

None of that needs Qt: `maths`, `figures` and `style` are Qt-free, and a figure's labels are measured from
`font_metrics`' tables. A page's notes still come from its module, which for a page not yet rebuilt is a Qt
widget's (see `notes_pages`), so exporting those loads Qt's libraries without using them. `scripts/export_notes.py`
runs it.

Working on it: `tests/test_notes_export.py` exports the glossary and a page and checks what they hold, checks the
copy of KaTeX is the pinned build, and runs it (in QuickJS) over every equation the course loads, so each parses;
`test_qt_free` imports this module without Qt.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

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


def _colours(theme: style.Theme) -> tuple[str, str, str]:
    """(text, background, links) of `theme`; Light keeps the platform's palette, so it has none of its own."""
    return theme.text or theme.foreground, theme.base or theme.background, theme.link or theme.mass[0]


def standalone(name: str, html: str, theme: style.Theme, equations: str = "katex") -> str:
    """Page `name`'s notes `html` (`page_html`'s) as a document of its own, its equations as SVG or for KaTeX: see
    the module."""
    if equations not in EQUATIONS:
        raise ValueError(f"equations are one of {EQUATIONS}, not {equations!r}")
    text, background, link = _colours(theme)

    def equation(m: re.Match[str]) -> str:
        latex = maths.EQUATIONS[m.group(1)]
        alt = m.group(2) or ""
        if equations == "katex":
            tex = html_lib.escape(latex, quote=True)
            return f'<span class="eq" role="math" aria-label="{alt}" data-tex="{tex}">{alt}</span>'
        svg = maths.equation_svg(latex, TEXT_PX, text)
        return f'<span class="eq" role="img" aria-label="{alt}">{svg}</span>'

    def figure(m: re.Match[str]) -> str:
        draw = figures.build(f"fig:{m.group(1)}")
        if draw is None:
            raise KeyError(f"{name}'s notes show fig:{m.group(1)}, which no figure module registered")
        return f'<span class="fig">{draw()}</span>'

    body = EQ_IMG.sub(equation, html)
    body = FIG_IMG.sub(figure, body)
    body = PAGE_LINK.sub(lambda m: f'href="{file_name(m.group(1))}{m.group(2) or ""}"', body)
    body = ACTION_LINK.sub(r"\1", GOAL_ACTIONS.sub("", body))
    title = "Glossary of symbols" if name == GLOSSARY else links.title(name)
    nav = f'<p class="nav"><a href="index.html">Contents</a></p>\n{body}'
    return _document(title, nav, text, background, link, katex=equations == "katex" and 'data-tex="' in body)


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
<style>.eq[data-tex] {{ display: block; text-align: center; margin: 0.5em 0; }}</style>
"""


def _document(title: str, body: str, text: str, background: str, link: str, katex: bool = False) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
{_katex_head() if katex else ""}<style>
{_font_faces()}
body {{ font-family: 'IBM Plex Sans', sans-serif; font-size: {TEXT_PX}px; line-height: 1.5; color: {text};
       background: {background}; max-width: 760px; margin: 0 auto; padding: 16px; }}
a {{ color: {link}; }}
.m {{ font-size: {maths.INLINE_SIZE}em; }}
.eq > svg, .fig > svg {{ max-width: 100%; height: auto; }}  /* not KaTeX's own: its radicals are SVGs */
.fig {{ display: block; text-align: center; }}
table {{ border-collapse: collapse; }}
td, th {{ padding: 2px 8px; vertical-align: top; }}
.nav {{ font-size: 0.9em; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def contents(theme: style.Theme) -> str:
    """The index: the course's groups and pages in order, each linking to its notes, and the glossary."""
    text, background, link = _colours(theme)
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
    return _document("Vibration tutorial: the notes", "\n".join(parts), text, background, link)


def export(out: Path, theme: str = "Light", pages: Sequence[str] | None = None, equations: str = "katex") -> list[Path]:
    """Write the notes of `pages` (every page and the glossary when None) to `out` as static HTML (see the
    module), drawn in `theme`, the equations as SVG or for KaTeX (`equations`); returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(FONTS, out / "fonts", dirs_exist_ok=True)
    if equations == "katex":
        shutil.copytree(KATEX_DIR, out / "katex", dirs_exist_ok=True)  # its script, stylesheet, fonts and license
    names = [GLOSSARY, *links.order()] if pages is None else list(pages)
    before = style.current()
    chosen = style.THEMES[theme]
    style.set_theme(chosen)
    try:
        written = []
        for name in names:
            path = out / file_name(name)
            path.write_text(standalone(name, page_html(name), chosen, equations), encoding="utf-8")
            written.append(path)
        index = out / "index.html"
        index.write_text(contents(chosen), encoding="utf-8")
        return [index, *written]
    finally:
        style.set_theme(before)
