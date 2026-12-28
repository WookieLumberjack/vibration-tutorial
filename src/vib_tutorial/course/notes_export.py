"""The notes as static HTML and SVG: every page's Theory, readable in a browser with no Qt (#478 item 9).

The release's notes are the Rust's now (`native/notes`, `vib-notes`, #950 B2), a port of this module that writes
the same pages (`scripts/compare_notes.py`); this stays as its reference until it's retired, with only small fixes.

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
- a `page:` link becomes a link to that page's file, at the same anchor; a `trial:` or `practice:` link (a goal's
  *Try it · Practice it*, a recap's problems), which sets up the running page, becomes `go?page=…&trial=…` (or
  `&problem=…`), which the egui app answers when it serves the notes (`notes_server.rs`): the page shown, its
  trial set up or its problem in Practice. `notes.js` marks a served page (`<html class="served">`); anywhere else
  (a file, no JavaScript) there's no app to answer, so the goals' pair stays hidden and a recap's problem reads as
  its title (`app_links`);
- inline math keeps its STIX Two Text and the text its IBM Plex Sans: the same fonts as the app's, as the
  projects' own unmodified WOFF2 release files (`WEBFONTS`, its README: about half the size of the `.otf`s, and a
  subset would be an OFL Modified Version, barred from Plex's Reserved Font Name), copied to `<out>/fonts` with
  their licenses.

Every page shares `notes.css` (`stylesheet`: the fonts, each of `style.THEMES`' colors as CSS variables, then the
page's look, `notes_static/notes.css`) and `notes.js` (`notes_static/notes.js`, `SCRIPT`), which picks the theme
before the page paints: `?theme=<name>` (the egui app passes its own, `notes_link.rs`), else the one chosen last,
else the system's light or dark, and carries it on in the pages' links.

Printed (#915 phase 2, `PRINT`), a page is its notes alone, in Light whatever the theme on screen: no course list,
contents, pager or skip link; no break inside an equation, a figure or a table, nor straight after a heading; and
each link out of the notes followed by where it goes.

Search (#915 phase 2): every page and the contents have a search box (`SEARCH_FORM`, hidden without JavaScript).
The export writes the notes' plain text, a section a row, to `search-index.js` (`search_index`: a script, not
JSON, since a browser won't fetch a file from a `file://` page), which `notes.js` loads the first time the box is
used; its `notesSearch` finds the sections holding every word typed (accents and case ignored), the words as
typed together and a heading's words first, and lists them with the words marked in a snippet.

Symbols (#915 phase 2): an inline maths that is one of the symbols in the page's notation table, alone (`<m>ζ</m>`,
not `<m>ζ = c/c<sub>c</sub></m>`), becomes an `<abbr class="sym">` (`_symbols`), its row (the symbols it writes, their meaning and units)
its `title`, so a pointer over it says what it is: the whole row, since a row's meanings don't pair with its
letters one by one. With JavaScript, `notes.js` shows that as a popover instead, from
the page's `symbols` (a JSON script of its notation rows), with a link to the symbol's row in the glossary
(`glossary.html#sym-<key>`). The notation table itself is left as it is.

A derivation (`<derivation summary="…">`, `links.derivation`'s div) is folded into a `<details>` under its summary
(`DERIVATION`), opened when a link lands inside it and for printing (`notes.js`).

Check yourself (#915 phase 2): each page ends, before its notation, with its own questions to try in the browser
(`quiz_html`): every practice problem but the specs (which need the page's controls), asked once with seed
`QUIZ_SEED` (a number is typed and checked within its tolerance; a choice says why it's wrong, its options in an
order of its own, `_quiz_order`) with its working as the answer. Without JavaScript, each answer still opens by hand.
The trials' predictions stay in the app, asked after play about a case not yet tried (#950 A10, C-3): a page
read first would give them away.

A page is laid out for reading in a browser (#915): the course down the side (`_sidebar`, this page marked, folded on a
narrow screen), an `<h1>` title, the "Before this page" line as chips (`_chips`), a table of contents of its sections
(`_headings`: each heading's `<a name>` its `id`, so the app's deep links still land, and its levels under the
`<h1>`), previous and next (`_pager`, in place of the notes' own Next line), and its figures `FIG_SCALE` times the
size they're drawn for Qt's pane. For a screen reader and a keyboard: a figure is a `<figure>` (`_figures`, out of
Qt's centering table, its caption row a `<figcaption>`), its SVG an image named by the docstring of the function that
draws it (`_described`); a notation table has a caption and scoped headers (`_notation`); a skip link leads to `<main>`.

None of that needs Qt: `maths`, `figures` and `style` are Qt-free, and a figure's labels are measured from
`font_metrics`' tables. A page's notes still come from its module, which for a page not yet rebuilt is a Qt
widget's (see `notes_pages`), so exporting those loads Qt's libraries without using them. `scripts/export_notes.py`
runs it.

Working on it: `tests/test_notes_export.py` exports the glossary and a page and checks what they hold, checks the
copy of KaTeX is the pinned build, and runs it (in QuickJS) over every equation the course loads, so each parses.
"""

from __future__ import annotations

import dataclasses
import html as html_lib
import importlib
import json
import re
import shutil
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.practice import Question
from . import figures, links, maths, notation, style
from .notes_pages import GLOSSARY, page_html

WEBFONTS = Path(__file__).resolve().parent.parent / "webfonts"
TEXT_PX = 16  # the text's size in a browser; the equations are typeset to match it
EQ_IMG = re.compile(r'<img src="eq:([0-9a-f]+)"(?: alt="([^"]*)")?[^>]*>')
FIG_IMG = re.compile(r'<img src="fig:([^"]+)"[^>]*>')
PAGE_LINK = re.compile(r'href="page:([a-z_]+)(#[^"]*)?"')
# A goal's "Try it · Practice it" (`links.goals`) sets up the running page: shown only where the app answers it.
GOAL_ACTIONS = re.compile(r' (<a href="trial:[^"]*">[^<]*</a> · <a href="practice:[^"]*">[^<]*</a>)')
# KaTeX for the "katex" equations: the package's copy (its script and stylesheet as npm's katex@KATEX ships them,
# by their sha384 hashes, and its woff2 fonts), copied beside the notes; the tests run the same script.
KATEX = "0.19.1"
KATEX_DIR = Path(__file__).resolve().parent.parent / "katex"
# `notes.js` and the static rules of `notes.css`, as files (#950 B2, A-1): linted as what they are, and shared with the
# Rust exporter to come.
STATIC = Path(__file__).resolve().parent.parent / "notes_static"
KATEX_JS = "sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE"
KATEX_CSS = "sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG"
# a failure shows the LaTeX in red; HTML to see, MathML beside it for screen readers
KATEX_OPTIONS = {"displayMode": True, "throwOnError": False, "strict": "error", "output": "htmlAndMathml"}
EQUATIONS = ("svg", "katex")
INLINE_MATH_STYLE = ' style="font-family:\'STIX Two Text\'; white-space:nowrap"'  # Qt's, on each <m>
ACTION_LINK = re.compile(r'<a href="(trial|practice):([a-z_]+)#([^"]+)">(.*?)</a>', re.S)


def file_name(name: str) -> str:
    return f"{name}.html"


def _font_faces() -> str:
    faces = []
    for path in sorted(WEBFONTS.glob("*.woff2")):
        family = "STIX Two Text" if path.name.startswith("STIX") else "IBM Plex Sans"
        stem = path.stem.split("-", 1)[1]
        weight = "bold" if "Bold" in stem else "normal"
        slant = "italic" if "Italic" in stem else "normal"
        faces.append(
            f"@font-face {{ font-family: '{family}'; src: url('fonts/{path.name}') format('woff2'); "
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


def figure_svg(name: str) -> str:
    """Figure `name` as the notes show it: drawn in `_probe`'s theme, its colors the stylesheet's (`themed`), named
    for a screen reader (`_described`) and `FIG_SCALE` times its size."""
    draw = figures.build(f"fig:{name}")
    if draw is None:
        raise KeyError(f"no figure module registered fig:{name}")
    probe, roles = _probe()
    before = style.current()
    style.set_theme(probe)
    try:
        svg = draw()
    finally:
        style.set_theme(before)
    named = svg.replace("<svg ", f'<svg role="img" aria-label="{_described(draw)}" ', 1)
    return _scaled(themed(named, roles))


def standalone(name: str, html: str, equations: str = "katex") -> str:
    """Page `name`'s notes `html` (`page_html`'s) as a document of its own, its equations for KaTeX or as SVG and its
    figures in the stylesheet's colors: see the module."""
    if equations not in EQUATIONS:
        raise ValueError(f"equations are one of {EQUATIONS}, not {equations!r}")
    if name in links.NOTES_MODULES:
        html = _with_quiz(html, quiz_html(name))

    def equation(m: re.Match[str]) -> str:
        latex = maths.EQUATIONS[m.group(1)]
        alt = m.group(2) or ""
        if equations == "katex":
            tex = html_lib.escape(latex, quote=True)
            return f'<span class="eq" role="math" aria-label="{alt}" data-tex="{tex}">{alt}</span>'
        svg = maths.equation_svg(latex, TEXT_PX, "currentColor")
        return f'<span class="eq" role="img" aria-label="{alt}">{svg}</span>'

    def figure(m: re.Match[str]) -> str:
        if figures.build(f"fig:{m.group(1)}") is None:
            raise KeyError(f"{name}'s notes show fig:{m.group(1)}, which no figure module registered")
        return f'<span class="fig">{figure_svg(m.group(1))}</span>'

    body = EQ_IMG.sub(equation, html)
    body = _figures(FIG_IMG.sub(figure, body))
    body = NOTATION.sub(_notation, body)
    body = DERIVATION.sub(r'<details class="derivation"><summary>\1</summary>\2</details>', body)
    body = NEXT_LINE.sub("", body)  # the pager says it
    body = PAGE_LINK.sub(lambda m: f'href="{file_name(m.group(1))}{m.group(2) or ""}"', body)
    body = app_links(body)
    body = body.replace(INLINE_MATH_STYLE, "")  # the stylesheet's .m
    title = "Glossary of symbols" if name == GLOSSARY else page_title(name)
    body, toc = _headings(body, title)
    body = BEFORE.sub(_chips, body, count=1)
    if name != GLOSSARY:
        body = _symbols(body, page_symbols(name))
    head = f"<h1>{html_lib.escape(title)}</h1>\n{toc}"
    main = f"{head}\n{body}\n{_pager(name)}"
    return _document(title, main, katex=equations == "katex" and 'data-tex="' in body, sidebar=_sidebar(name))


HEADING = re.compile(r'<h([2-6])>(?:<a name="([^"]+)"></a>)?(.*?)</h\1>', re.S)
ANCHOR = re.compile(r'<a name="([^"]+)"></a>')
TAGS = re.compile(r"<[^>]+>")
# The sections every page's notes share (`links`' markup writes them as <h3>): the top level, whatever the page's own
# sections are (the rotor pages' are <h2> parts).
TOP_LEVEL = {"goals", "try-it", "takeaways", "check-yourself", "notation", "further-reading"}
FIG_SCALE = 1.4  # a figure is drawn ~360 px wide for Qt's notes pane; a browser's column has the room


def app_links(body: str) -> str:
    """`body`'s `trial:` and `practice:` links as the app's `go` links, each marked `app-link`, and a goal's pair in an
    `app-actions` span (hidden unless served, see the module)."""
    body = GOAL_ACTIONS.sub(r' <span class="app-actions">\1</span>', body)

    def link(m: re.Match[str]) -> str:
        scheme, page, what, text = m.groups()
        ask = "trial" if scheme == "trial" else "problem"
        title = "Set this up in the app" if scheme == "trial" else "Open this problem in the app's Practice window"
        href = f"go?page={page}&amp;{ask}={html_lib.escape(what, quote=True)}"
        return f'<a class="app-link" href="{href}" title="{title}">{text}</a>'

    return ACTION_LINK.sub(link, body)


SEARCH_FORM = (
    '<form class="search" role="search" hidden><input type="search" aria-label="Search the notes" '
    'placeholder="Search the notes" autocomplete="off"><p class="search-count" aria-live="polite"></p>'
    '<ol class="search-results"></ol></form>'
)
SECTION = re.compile(r'<h([23]) id="([^"]+)">(.*?)</h\1>', re.S)
UNSEARCHED = re.compile(
    r'<span class="eq"[^>]*>.*?</span>|<nav\b.*?</nav>|<svg\b.*?</svg>|<script\b.*?</script>|<caption>.*?</caption>|<h1>.*?</h1>',
    re.S,
)


def sections(document: str) -> list[tuple[str, str, str]]:
    """A page's notes (`standalone`'s) as plain text, a section a row: its heading's id ("" before the first), the
    heading and the text under it (its inline maths kept; the display equations, navigation, figures and scripts left
    out: an equation's plain text is a screen reader's, which reads poorly as a snippet)."""
    main = document.split("<main", 1)[1].split("</main>", 1)[0]
    parts = SECTION.split(UNSEARCHED.sub(" ", main.split(">", 1)[1]))
    rows = [("", "", _plain(parts[0]))] if _plain(parts[0]) else []
    for i in range(1, len(parts), 4):
        rows.append((parts[i + 1], _plain(parts[i + 2]), _plain(parts[i + 3])))
    return rows


def _plain(fragment: str) -> str:
    return " ".join(html_lib.unescape(TAGS.sub(" ", fragment)).split())


def search_index(documents: dict[str, str]) -> str:
    """`search-index.js`: each page (`documents`, its notes by name) as its file, its title and its `sections`."""
    rows = [
        [file_name(name), "Glossary of symbols" if name == GLOSSARY else page_title(name), sections(doc)]
        for name, doc in documents.items()
    ]
    return "window.NOTES_SEARCH = " + json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + ";\n"


INLINE_MATH = re.compile(r'<span class="m">((?:(?!</?span\b).)*)</span>', re.S)
SYMBOLS_JSON = '<script type="application/json" id="symbols">{}</script>'


def page_symbols(page: str) -> list[notation.Symbol]:
    """The symbols page `page`'s notation table lists, in its order."""
    keys = " ".join(notation.NOTATION.findall(links.notes_source(page))).split()
    return [notation.BY_KEY[k] for k in keys]


def _symbols(body: str, symbols: list[notation.Symbol]) -> str:
    """`body` with each inline maths that is one of `symbols`, alone, an `<abbr class="sym">` naming it (see the
    module), outside the notation table; and the rows, for `notes.js`'s popover, as a JSON script at its end."""
    by_text: dict[str, notation.Symbol] = {}
    for s in symbols:
        for letter in notation.letters(s):
            by_text.setdefault(letter, s)
    if not by_text:
        return body
    used: dict[str, notation.Symbol] = {}

    def wrap(m: re.Match[str]) -> str:
        s = by_text.get(_text(m.group(1)))
        if s is None:
            return m.group(0)
        used[s.key] = s
        units = "" if s.units in ("–", "") else f" ({_text(s.units)})"
        tip = html_lib.escape(f"{_text(s.symbol)}: {_text(s.meaning)}{units}", quote=True)
        return f'<abbr class="sym" data-sym="{s.key}" title="{tip}">{m.group(0)}</abbr>'

    caption = body.find("<caption>Each symbol on this page")
    if caption >= 0:
        start = body.rfind("<table", 0, caption)
        end = body.index("</table>", caption) + len("</table>")
        body = INLINE_MATH.sub(wrap, body[:start]) + body[start:end] + INLINE_MATH.sub(wrap, body[end:])
    else:
        body = INLINE_MATH.sub(wrap, body)
    if not used:
        return body
    rows = {k: [maths.inline(s.symbol).replace(INLINE_MATH_STYLE, ""), s.meaning, s.units] for k, s in used.items()}
    return body + "\n" + SYMBOLS_JSON.format(json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))


QUIZ_SEED = 1  # the one set of numbers a page's problems are asked with in the notes


def quiz_html(page: str) -> str:
    """Page `page`'s Check yourself: its problems, but the specs (see the module)."""
    module = importlib.import_module(f"vib_tutorial.course.{links.NOTES_MODULES[page]}")
    blocks = []
    for problem in getattr(module, "PROBLEMS", ()):
        q = problem.question(QUIZ_SEED)
        if q.is_spec:
            continue
        kind = f"Problem: {problem.title}"
        if q.is_choice:
            choices = [
                (q.choices[i], i == q.answer, q.why[i] if q.why else "") for i in _quiz_order(page, problem.title, q)
            ]
            blocks.append(_choice(kind, q.prompt, choices, q.solution))
        else:
            blocks.append(_number(kind, q.prompt, float(q.answer), q.tolerance, q.unit, q.solution))
    if not blocks:
        return ""
    lead = (
        "<p>This page's practice problems, to try here with one set of numbers (the app's Practice window asks them "
        "afresh each time).</p>"
    )
    return '<h3><a name="check-yourself"></a>Check yourself</h3>\n' + lead + "\n" + "\n".join(blocks) + "\n"


def _quiz_order(page: str, title: str, q: Question) -> tuple[int, ...]:
    """A choice problem's options in the order its Check yourself shows them, seeded by its page and title: the
    same in every export. `QUIZ_SEED` alone gave every 3-choice problem one order (most draw nothing), the right
    answer, written first, still first in 138 of 149 (#950 A10, N-1)."""
    rng = np.random.default_rng(zlib.crc32(f"{page}/{title}".encode()))
    return tuple(int(k) for k in rng.permutation(len(q.choices)))


def _choice(kind: str, prompt: str, choices: list[tuple[str, bool, str]], answer: str) -> str:
    items = "".join(
        f'<li><button type="button" class="quiz-choice"{" data-right" if right else ""}>{text}</button>'
        + (f'<div class="quiz-why" hidden>{why}</div>' if why and not right else "")
        + "</li>"
        for text, right, why in choices
    )
    right = next(text for text, r, _ in choices if r)
    return (
        f'<div class="quiz"><p class="quiz-kind">{kind}</p><div class="quiz-prompt">{maths.markup(prompt)}</div>'
        f'<ul class="quiz-choices">{items}</ul><details class="quiz-answer"><summary>The answer</summary>'
        f"<p><b>{right}</b></p><p>{maths.markup(answer)}</p></details></div>"
    )


def _number(kind: str, prompt: str, answer: float, tolerance: float, unit: str, working: str) -> str:
    unit_html = f' <span class="quiz-unit">{unit}</span>' if unit else ""
    return (
        f'<div class="quiz"><p class="quiz-kind">{kind}</p><div class="quiz-prompt">{maths.markup(prompt)}</div>'
        f'<form class="quiz-number" data-answer="{answer!r}" data-tolerance="{tolerance!r}">'
        f'<input type="text" inputmode="decimal" autocomplete="off" aria-label="Your answer{" in " + _text(unit) if unit else ""}">'
        f'{unit_html} <button type="submit">Check</button><span class="quiz-verdict" aria-live="polite"></span></form>'
        f'<details class="quiz-answer"><summary>The answer</summary><p>{maths.markup(working)}</p></details></div>'
    )


def _with_quiz(html: str, quiz: str) -> str:
    """`html` with `quiz` before its notation (or its Further reading, or at its end)."""
    for anchor in ('<h3><a name="notation"></a>', '<h3><a name="further-reading"></a>'):
        if anchor in html:
            return html.replace(anchor, quiz + anchor, 1)
    return html + quiz


def page_title(page: str) -> str:
    """A page's title as the reader sees it (`links.COURSE` doubles an "&" for Qt's labels)."""
    return links.title(page).replace("&&", "&")


def _text(fragment: str) -> str:
    return html_lib.unescape(TAGS.sub("", fragment)).strip()


def _headings(body: str, title: str) -> tuple[str, str]:
    """`body` with its headings under the page's `<h1>` (a page's top level becomes `<h2>`: most pages' sections are
    `<h3>`, the rotor pages' parts `<h2>` under an `<h2>` title, which goes; the shared sections, `TOP_LEVEL`, are
    always `<h2>`) and each one's `<a name>` its `id` (one
    made from its words when it has none), the other `<a name>`s `id`s too; and the table of contents of its top level."""
    named = next((m for m in HEADING.finditer(body) if m.group(1) == "2" and _text(m.group(3)) == title), None)
    if named:
        body = body[: named.start()] + body[named.end() :].lstrip("\n")
    levels = [int(m.group(1)) for m in HEADING.finditer(body) if m.group(2) not in TOP_LEVEL]
    shift = min(levels, default=2) - 2
    taken = set(ANCHOR.findall(body))
    entries: list[str] = []

    def heading(m: re.Match[str]) -> str:
        level, anchor, inner = int(m.group(1)) - shift, m.group(2), m.group(3)
        if anchor in TOP_LEVEL:
            level = 2
        if not anchor:
            stem = re.sub(r"[^a-z0-9]+", "-", _text(inner).lower()).strip("-") or "section"
            anchor, n = stem, 2
            while anchor in taken:
                anchor, n = f"{stem}-{n}", n + 1
            taken.add(anchor)
        if level == 2:
            entries.append(f'<li><a href="#{anchor}">{ANCHOR.sub("", inner)}</a></li>')  # no link in a link
        return f'<h{level} id="{anchor}">{inner}</h{level}>'

    body = ANCHOR.sub(r'<a id="\1"></a>', HEADING.sub(heading, body))
    toc = ""
    if len(entries) > 2:
        toc = (
            '<nav class="toc" aria-label="On this page"><details><summary>On this page</summary>'
            f"<ol>{''.join(entries)}</ol></details></nav>"
        )
    return body, toc


NEXT_LINE = re.compile(r'<p align="right"><a href="page:[a-z_]+"><b>Next: [^<]*</b></a></p>\n?')  # `links.next_html`
BEFORE = re.compile(r"<p><i>Before this page: (.*?)\.</i></p>", re.S)
BEFORE_ITEM = re.compile(r'<a href="([^"]+)">(.*?)</a> \(([^)]*)\)', re.S)


def _chips(m: re.Match[str]) -> str:
    """The "Before this page" line (`links.before`) as a row of chips, each a section and the page it's on."""
    chips = "".join(
        f'<li><a class="chip" href="{href}">{section}<span class="chip-page">{page.removesuffix(" page")}</span></a></li>'
        for href, section, page in BEFORE_ITEM.findall(m.group(1))
    )
    return f'<nav class="before" aria-label="Before this page"><span>Before this page</span><ul>{chips}</ul></nav>'


def _sidebar(current: str) -> str:
    """The course down the side: Contents, the glossary, then each group's pages in order, `current` marked."""

    def item(page: str, title: str) -> str:
        mark = ' aria-current="page"' if page == current else ""
        return f'<li><a href="{file_name(page)}"{mark}>{html_lib.escape(title)}</a></li>'

    groups = "".join(
        f'<p class="group">{html_lib.escape(group)}</p><ul>{"".join(item(p, page_title(p)) for p, _, _ in pages)}</ul>'
        for group, pages in links.COURSE
    )
    return (
        f'<div class="side">{SEARCH_FORM}<nav class="course" aria-label="The course"><details open><summary>The course</summary>'
        f'<ul class="top"><li><a href="index.html">Contents</a></li>{item(GLOSSARY, "Glossary of symbols")}</ul>'
        f"{groups}</details></nav></div>"
    )


def _pager(name: str) -> str:
    """Previous and next in the course's order (`links.order`); none for the glossary."""
    order = links.order()
    if name not in order:
        return ""
    i = order.index(name)
    parts = []
    if i > 0:
        parts.append(
            f'<a rel="prev" href="{file_name(order[i - 1])}">← {html_lib.escape(page_title(order[i - 1]))}</a>'
        )
    if i + 1 < len(order):
        parts.append(
            f'<a rel="next" href="{file_name(order[i + 1])}">{html_lib.escape(page_title(order[i + 1]))} →</a>'
        )
    return f'<nav class="pager" aria-label="Previous and next">{"".join(parts)}</nav>'


DERIVATION = re.compile(r'<div class="derivation"><p><b>(.*?)</b></p>(.*?)</div>', re.S)  # `links.derivation`
FIG_SPAN = r'<span class="fig">(<svg.*?</svg>)</span>'
FIG_WRAPPED = re.compile(
    rf"<table[^>]*>\s*<tr><td[^>]*>\s*{FIG_SPAN}\s*</td></tr>(?:\s*<tr><td[^>]*>(.*?)</td></tr>)?\s*</table>"
    rf"|<p[^>]*>\s*{FIG_SPAN}\s*</p>",
    re.S,
)
NOTATION = re.compile(r'(<table[^>]*>)(<tr><th align="left">Symbol</th>.*?</tr>)')


def _described(draw: Callable[[], str]) -> str:
    """A figure's accessible name: the first paragraph of the docstring of the function that draws it."""
    doc = (draw.__doc__ or "").strip().split("\n\n")[0]
    if not doc:
        raise ValueError(f"{draw.__qualname__} draws a figure with no docstring to name it by")
    return html_lib.escape(" ".join(doc.split()), quote=True)


def _figures(body: str) -> str:
    """Each figure's wrapper (Qt's centering table, its second row a caption when it has one, or a paragraph of its
    own) becomes a `<figure>`, the caption its `<figcaption>`."""

    def figure(m: re.Match[str]) -> str:
        svg, caption = m.group(1) or m.group(3), m.group(2)
        if caption:
            caption = re.sub(r"^\s*<i>(.*)</i>\s*$", r"\1", caption, flags=re.S)
            return f'<figure class="fig">{svg}<figcaption>{caption}</figcaption></figure>'
        return f'<figure class="fig">{svg}</figure>'

    body = FIG_WRAPPED.sub(figure, body)
    if left := body.count('<span class="fig">'):
        raise ValueError(f"{left} figures in a wrapper the export doesn't know")
    return body


def _notation(m: re.Match[str]) -> str:
    """A notation table (`notes_pages`) with a caption and its header cells' scope. (A visually hidden caption
    widened Chrome's first column, so it shows.)"""
    header = m.group(2).replace("<th ", '<th scope="col" ')
    return f'{m.group(1)}<caption>Each symbol on this page, what it means and its units</caption>{header}'


def _scaled(svg: str) -> str:
    """`svg` drawn `FIG_SCALE` times its size (its viewBox keeps the drawing; the stylesheet keeps it in the column)."""

    def size(m: re.Match[str]) -> str:
        return f"{m.group(1)}='{round(float(m.group(2)) * FIG_SCALE, 1)}'"

    end = svg.index(">")
    return re.sub(r"\b(width|height)=['\"]([\d.]+)['\"]", size, svg[:end], count=2) + svg[end:]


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


def _document(title: str, body: str, katex: bool = False, sidebar: str = "") -> str:
    """A page: `notes.css` for its look and `notes.js` for its theme, read before it paints; `body` in its `<main>`,
    beside the course's `sidebar` when there is one."""
    main = f'<main id="content" tabindex="-1">\n{body}\n</main>'
    layout = f'<div class="layout">\n{sidebar}\n{main}\n</div>' if sidebar else main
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
<a class="skip" href="#content">Skip to the notes</a>
{layout}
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
    printed = PRINT.replace("VARIABLES", _variables(themes["Light"]))
    sizes = f":root {{ --text-size: {TEXT_PX}px; --inline-maths: {maths.INLINE_SIZE}em; }}"
    rules = (STATIC / "notes.css").read_text(encoding="utf-8")
    return "\n".join([_font_faces(), *blocks, sizes, printed, rules])


# Printing: the notes alone, in Light (`VARIABLES`, `stylesheet`'s), kept together where a break would hurt.
PRINT = "@media print { :root, :root[data-theme] { VARIABLES; } }"

# `notes.js`: the theme, before the page paints, and the search (#915).
SCRIPT = (STATIC / "notes.js").read_text(encoding="utf-8")


def contents() -> str:
    """The index: the course's groups and pages in order, each linking to its notes, and the glossary."""
    parts = [
        "<h1>Vibration tutorial: the notes</h1>",
        SEARCH_FORM,
        f'<p><a href="{file_name(GLOSSARY)}">Glossary of symbols</a></p>',
    ]
    for group, pages in links.COURSE:
        items = "".join(
            f'<li><a href="{file_name(page)}">{html_lib.escape(page_title(page))}</a>: {html_lib.escape(about)}</li>'
            for page, _, about in pages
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
    shutil.copytree(WEBFONTS, out / "fonts", dirs_exist_ok=True, ignore=shutil.ignore_patterns("README.md"))
    if equations == "katex":
        shutil.copytree(KATEX_DIR, out / "katex", dirs_exist_ok=True)  # its script, stylesheet, fonts and license
    (out / "notes.css").write_text(stylesheet(theme), encoding="utf-8")
    (out / "notes.js").write_text(SCRIPT, encoding="utf-8")
    names = [GLOSSARY, *links.order()] if pages is None else list(pages)
    written, documents = [], {}
    for name in names:
        path = out / file_name(name)
        documents[name] = standalone(name, page_html(name), equations)
        path.write_text(documents[name], encoding="utf-8")
        written.append(path)
    (out / "search-index.js").write_text(search_index(documents), encoding="utf-8")
    index = out / "index.html"
    index.write_text(contents(), encoding="utf-8")
    return [index, *written]
