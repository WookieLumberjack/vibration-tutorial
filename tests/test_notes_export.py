"""The notes exported as static HTML and SVG (`course/notes_export.py`, `scripts/export_notes.py`)."""

import json
import re
import subprocess
import sys
from pathlib import Path
from xml.dom import minidom

import pytest

from vib_tutorial.course import links, notes_export

ROOT = Path(__file__).resolve().parent.parent
LEFT_BEHIND = re.compile(r'src="(?:eq|fig):|href="(?:page|trial|practice):')


def test_a_page_exports_with_its_equations_figures_and_links(tmp_path):
    written = notes_export.export(tmp_path, "Light", ["glossary", "isolation_page"])
    assert [p.name for p in written] == ["index.html", "glossary.html", "isolation_page.html"]
    fonts = {p.name for p in (tmp_path / "fonts").iterdir()}
    assert "STIXTwoText-Regular.woff2" in fonts and "OFL-IBMPlexSans.txt" in fonts and "OFL.txt" in fonts
    assert not any(name.endswith(".otf") for name in fonts), "the web fonts, not the app's"
    assert (tmp_path / "katex" / "katex.min.js").exists() and (tmp_path / "katex" / "LICENSE").exists()
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    assert not LEFT_BEHIND.search(page)  # nothing only the app can show or follow
    assert page.count('<span class="eq"') > 5 and page.count('<figure class="fig"><svg') >= 2
    goals = page.split('<h2 id="goals">')[1].split("</ul>")[0]
    goal = links.goals_of("isolation_page")[0]  # (trial, problem, text)
    assert (
        f'<span class="app-actions"><a class="app-link" href="go?page=isolation_page&amp;trial={goal[0]}"' in goals
        and f'href="go?page=isolation_page&amp;problem={goal[1]}"' in goals
    ), "a goal's Try it and Practice it ask the app that serves the notes"
    css = (tmp_path / "notes.css").read_text(encoding="utf-8")
    assert "html:not(.served) .app-actions { display: none; }" in css, "hidden where no app answers"
    assert 'classList.add("served")' in (tmp_path / "notes.js").read_text(encoding="utf-8")
    pages = set(links.order())
    targets = re.findall(r'href="([a-z_]+)\.html(?:#[^"]*)?"', page)
    assert "sdof_page" in targets and set(targets) <= pages | {"index", "glossary"}
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(f'href="{p}.html"' in index for p in pages)


def test_a_page_has_the_course_beside_it_its_contents_and_the_pages_either_side(tmp_path):
    """#915 navigation: the course down the side (this page marked), an <h1> title, the "Before this page" line as
    chips, a table of contents of its sections (each heading's anchor its id), previous and next, figures larger."""
    notes_export.export(tmp_path, "Light", ["isolation_page", "bearings_page", "glossary"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    course = page.split('<nav class="course"')[1].split("</nav>")[0]
    assert course.count("<li>") == len(links.order()) + 2  # every page, Contents and the glossary
    assert '<a href="isolation_page.html" aria-current="page">Vibration isolation</a>' in course
    assert "Coordinates &amp; bases" in course and "&amp;&amp;" not in page, "a title's && is Qt's escape"
    assert "<h1>Vibration isolation</h1>" in page
    chips = page.split('<nav class="before"')[1].split("</nav>")[0]
    assert chips.count('class="chip"') == 3 and '<span class="chip-page">Single oscillator</span>' in chips
    assert "Before this page:" not in page.split("</nav>", 3)[-1]
    toc = page.split('<nav class="toc"')[1].split("</nav>")[0]
    assert '<a href="#transmissibility">Transmissibility</a>' in toc and '<h2 id="transmissibility">' in page
    assert '<h2 id="goals">' in page and "<h3" not in page  # the sections are the top level
    pager = page.split('<nav class="pager"')[1].split("</nav>")[0]
    assert 'rel="prev" href="pendulum_page.html"' in pager and 'rel="next" href="forcing_page.html"' in pager
    assert "Next: " not in page, "the pager replaces the notes' own Next line"
    widths = [float(w) for w in re.findall(r"<figure class=\"fig\"><svg[^>]*? width='([\d.]+)'", page)]
    assert widths and min(widths) > 400, "figures drawn for Qt's ~360 px pane, larger in a browser"
    rotor = (tmp_path / "bearings_page.html").read_text(encoding="utf-8")
    assert "<h2>Bearings</h2>" not in rotor and '<h2 id="film">1. The fluid-film bearing</h2>' in rotor
    assert '<h2 id="goals">' in rotor and '<h3 id="coefficients">' in rotor and '<h2 id="further-reading">' in rotor
    glossary = (tmp_path / "glossary.html").read_text(encoding="utf-8")
    assert 'class="pager"' not in glossary and 'aria-current="page">Glossary of symbols' in glossary
    assert 'class="course"' not in (tmp_path / "index.html").read_text(encoding="utf-8"), "the index is the list"


def test_figures_are_named_and_captioned_and_the_notation_is_a_table_with_headers(tmp_path):
    """#915 accessibility: a figure is a <figure>, its SVG an image named by the docstring of the function that draws
    it, a caption its <figcaption> (not Qt's centering table); the notation table has a caption and scoped headers;
    a skip link leads past the course to the notes."""
    from vib_tutorial.course import figures

    notes_export.export(tmp_path, "Light", ["isolation_page", "bearings_page"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    draw = figures.FIGURES["fig:mounts"]
    name = " ".join(draw.__doc__.strip().split("\n\n")[0].split()).replace("'", "&#x27;")
    assert f'<svg role="img" aria-label="{name}"' in page
    assert '<table width="100%"><tr><td align="center"><figure' not in page and "<p><figure" not in page
    notation = page.split('<h2 id="notation">')[1].split("</table>")[0]
    assert "<caption>" in notation and notation.count('<th scope="col"') == 3
    body = page.split("<body>")[1]
    assert body.lstrip().startswith('<a class="skip" href="#content">'), "the first thing a keyboard reaches"
    rotor = (tmp_path / "bearings_page.html").read_text(encoding="utf-8")
    caption = re.search(r"<figure class=\"fig\"><svg.*?</svg><figcaption>(.*?)</figcaption></figure>", rotor, re.S)
    assert caption and caption.group(1).startswith("A plain journal bearing"), "the caption row, not italics in a cell"
    css = (tmp_path / "notes.css").read_text(encoding="utf-8")
    assert ".skip:focus" in css and "figcaption" in css


def test_one_stylesheet_paints_every_theme_and_the_figures_take_its_colors(tmp_path):
    """#915: the pages share notes.css, every theme's colors in it as CSS variables (Light unless the system is dark,
    or `?theme=` picks one, through notes.js), and the figures paint with them, no color of their own baked in."""
    from vib_tutorial.course import style

    notes_export.export(tmp_path, "Light", ["isolation_page"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    head = page.split("<body>")[0]
    assert '<link rel="stylesheet" href="notes.css">' in head and '<script src="notes.js"></script>' in head
    assert "<style" not in page and "STIX Two Text'; white-space" not in page, "nothing styled page by page"
    figs = re.findall(r'<figure class="fig">(<svg.*?</svg>)', page, re.S)
    assert len(figs) >= 2 and all("var(--" in f for f in figs)
    assert not any(re.search(r"(?:fill|stroke)=['\"]#", f) for f in figs), "the figures' colors are the theme's"
    css = (tmp_path / "notes.css").read_text(encoding="utf-8")
    light, dark = style.THEMES["Light"], style.THEMES["Dark"]
    assert css.index(f"--force: {light.force}") < css.index("prefers-color-scheme: dark")
    for name, theme in style.THEMES.items():
        block = css.split(f':root[data-theme="{notes_export.slug(name)}"]')[1].split("}")[0]
        assert f"--page-text: {theme.text or theme.foreground};" in block and f"--mass-0: {theme.mass[0]}" in block
    assert f"--page-text: {dark.text};" in css.split("prefers-color-scheme: dark")[1].split("}")[0]
    script = (tmp_path / "notes.js").read_text(encoding="utf-8")
    assert 'get("theme")' in script and "data-theme" in script and "localStorage" in script


def test_a_figure_drawn_in_the_probe_names_every_role_it_used():
    """`themed` turns each probe color into its role's variable, fill and stroke both, on one style attribute."""
    probe, roles = notes_export._probe()
    force, faint = probe.force, probe.faint
    svg = f"<svg><line x1='0' stroke='{force}' fill='{faint}'/><text fill='#123456'>x</text></svg>"
    assert notes_export.themed(svg, roles) == (
        "<svg><line x1='0' style=\"stroke:var(--force);fill:var(--faint)\"/><text fill='#123456'>x</text></svg>"
    )


def test_the_export_draws_without_qt(tmp_path):
    """The glossary's notes need no page module, so exporting them loads no Qt at all: the drawing needs none."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from vib_tutorial.course import notes_export\n"
        f"notes_export.export(Path({str(tmp_path)!r}), 'Light', ['glossary'])\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'PySide6', 'shiboken6', 'pyqtgraph'}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
    assert (tmp_path / "glossary.html").read_text(encoding="utf-8").count("<svg") == 0  # no math: just text


def test_the_script_exports_every_page(tmp_path):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_notes.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.startswith(f"{len(links.order()) + 2} files")  # the index, the glossary and every page
    texts = {f.name: f.read_text(encoding="utf-8") for f in tmp_path.glob("*.html")}
    ids = {name: set(re.findall(r' id="([^"]+)"', text)) for name, text in texts.items()}
    for name, text in texts.items():
        assert not LEFT_BEHIND.search(text), name
        assert text.count("<h1>") == 1 and "<a name=" not in text, name
        assert '<a class="skip" href="#content">' in text and '<main id="content"' in text, name
        figs = re.findall(r'<figure class="fig"><svg role="img" aria-label="([^"]+)"', text)
        assert len(figs) == text.count("<figure") == text.count("<svg role="), f"{name}: every figure named"
        assert '<span class="fig">' not in text and "<td align=\"center\"><figure" not in text, name
        for target, anchor in re.findall(r'href="([a-z_]+\.html)#([^"]+)"', text):
            assert anchor in ids[target], f"{name} links to {target}#{anchor}, which has no such id"
        for anchor in re.findall(r'href="#([^"]+)"', text):
            assert anchor in ids[name], f"{name} links to its own #{anchor}, which has no such id"


def test_a_page_prints_as_its_notes_alone_in_light():
    """#915 print stylesheet: the navigation hidden, Light's colors whatever the theme, nothing broken inside an
    equation or a figure, and a link out printed with where it goes."""
    from vib_tutorial.course import style

    css = notes_export.stylesheet("Light")
    printed = "".join(css.split("@media print {")[1:])  # its Light colors, then its rules (notes_static/notes.css)
    assert css.index("@media print") > css.index(':root[data-theme="dark"]'), "after the themes, so it wins"
    light = notes_export.color_roles(style.THEMES["Light"])
    assert f"--page-background: {light['page-background']}" in printed.split("}")[0]
    assert ".course, .toc, .pager, .skip" in printed and "display: none" in printed
    assert ".eq, .fig, figure, table" in printed and "break-inside: avoid" in printed
    assert 'a[href^="http"]::after { content: " (" attr(href) ")"' in printed


def test_the_notes_are_searched_by_their_plain_text(tmp_path):
    """#915 search: a box on every page and the contents (hidden without JavaScript), the notes' text a section a
    row in search-index.js, and notes.js's search over it (run here in QuickJS): every word, accents and case
    ignored, a heading's words first, the words marked in the snippet."""
    import quickjs

    notes_export.export(tmp_path, "Light", ["isolation_page", "sdof_page", "glossary"])
    for name in ("isolation_page.html", "index.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert '<form class="search" role="search" hidden>' in text, name
    index_js = (tmp_path / "search-index.js").read_text(encoding="utf-8")
    assert index_js.startswith("window.NOTES_SEARCH = ")
    index = json.loads(index_js.removeprefix("window.NOTES_SEARCH = ").rstrip().removesuffix(";"))
    pages = {file: (title, sections) for file, title, sections in index}
    assert set(pages) == {"isolation_page.html", "sdof_page.html", "glossary.html"}
    title, rows = pages["isolation_page.html"]
    assert title == "Vibration isolation"
    ids = [row[0] for row in rows]
    assert "transmissibility" in ids and "goals" in ids
    text = " ".join(row[2] for row in rows)
    assert "<" not in text and "Previous and next" not in text and "Vibration isolation" not in rows[0][2]
    ctx = quickjs.Context()
    ctx.eval((tmp_path / "notes.js").read_text(encoding="utf-8"))  # no document here: only notesSearch is made
    run = ctx.eval("(function (index, q) { return JSON.stringify(notesSearch(JSON.parse(index), q, 30)) })")

    def search(query):
        return json.loads(run(json.dumps(index), query))

    found = search("TRANSMISSIBÍLITY")
    assert found and (found[0]["file"], found[0]["id"]) == ("isolation_page.html", "transmissibility")
    assert "<mark>" in found[0]["snippet"] and "<" not in found[0]["snippet"].replace("<mark>", "").replace(
        "</mark>", ""
    )
    assert all(
        "isolation" in f["title"].lower() or "isolat" in (f["heading"] + f["snippet"]).lower()
        for f in search("isolation transmissibility")
    )
    assert search("zzqx") == [] and search("   ") == []


def test_a_symbol_on_its_own_says_what_it_is_and_links_to_the_glossary(tmp_path):
    """#915 notation hover: an inline maths that is one of the page's notation symbols, alone, is an <abbr> whose
    title is its row; its rows ride along as JSON for notes.js's popover, which links to the glossary's row. The
    notation table itself is left alone."""
    notes_export.export(tmp_path, "Light", ["isolation_page", "glossary"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    zeta = '<abbr class="sym" data-sym="zeta" title="ζ: damping ratio, c/cc"><span class="m"><i>ζ</i></span></abbr>'
    assert zeta in page
    table = page.split("<caption>Each symbol on this page")[1].split("</table>")[0]
    assert "<abbr" not in table, "the notation table says it already"
    rows = json.loads(page.split('<script type="application/json" id="symbols">')[1].split("</script>")[0])
    assert set(rows) == set(re.findall(r'data-sym="([^"]+)"', page)) and rows["zeta"][1].startswith("damping ratio")
    glossary = (tmp_path / "glossary.html").read_text(encoding="utf-8")
    assert all(f'id="sym-{key}"' in glossary for key in rows), "each links to its glossary row"
    assert "<abbr" not in glossary
    script = (tmp_path / "notes.js").read_text(encoding="utf-8")
    assert '"#sym-" + abbr.dataset.sym' in script and 'getElementById("symbols")' in script


def test_a_derivation_is_folded_under_its_summary(tmp_path):
    """#915 collapsible derivations: `<derivation summary="…">` is the app's bold lead over the text, and the
    exported notes' <details>, opened by notes.js for a link into it and for printing."""
    from vib_tutorial.course.notes_pages import page_html

    app = page_html("coupling_page")
    assert '<div class="derivation"><p><b>Why one entry of φ, squared, is a mass</b></p><p>A mode shape' in app
    notes_export.export(tmp_path, "Light", ["coupling_page"])
    page = (tmp_path / "coupling_page.html").read_text(encoding="utf-8")
    folded = page.split('<details class="derivation"><summary>Why one entry of φ, squared, is a mass</summary>')[1]
    assert folded.lstrip().startswith("<p>A mode shape") and '<span class="eq"' in folded.split("</details>")[0]
    assert 'class="derivation"><p><b>' not in page
    script = (tmp_path / "notes.js").read_text(encoding="utf-8")
    assert '"beforeprint"' in script and 'e.tagName === "DETAILS"' in script


def test_a_derivation_needs_its_summary(tmp_path, monkeypatch):
    from vib_tutorial.course import links

    (tmp_path / "bare.html").write_text("<p>a</p><derivation>b</derivation>", encoding="utf-8")
    monkeypatch.setattr(links, "THEORY", tmp_path)
    with pytest.raises(ValueError, match="without a summary"):
        links.load_notes("bare")


def test_each_page_ends_with_its_own_questions_to_check_yourself(tmp_path):
    """#915 self-check quizzes: before the notation, every problem but the specs, a choice with one right answer and
    each wrong one's why, a number checked against the answer worked for QUIZ_SEED, and the working under The
    answer; no trial's prediction, which the app asks after play (#950 A10, C-3)."""
    from vib_tutorial.course import isolation_trials as trials

    notes_export.export(tmp_path, "Light", ["isolation_page"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    assert '<h2 id="check-yourself">Check yourself</h2>' in page and '<a href="#check-yourself">' in page
    assert page.index('id="check-yourself"') < page.index('id="notation"')
    quiz = page.split('<h2 id="check-yourself">')[1].split('<h2 id="notation">')[0]
    blocks = quiz.split('<div class="quiz">')[1:]
    questions = [(p, p.question(notes_export.QUIZ_SEED)) for p in trials.PROBLEMS]
    asked = [(p, q) for p, q in questions if not q.is_spec]
    assert len(blocks) == len(asked) and len(asked) < len(questions), "the specs are left out"
    for block in blocks:
        assert block.count('<details class="quiz-answer">') == 1
        if "quiz-choice" in block:
            assert block.count(" data-right>") == 1
            assert block.count('class="quiz-why"') == block.count('class="quiz-choice"') - 1
    assert 'class="quiz-kind">Predict' not in quiz
    numbers = [(p, q) for p, q in asked if not q.is_choice]
    for problem, q in numbers:
        block = next(b for b in blocks if f"Problem: {problem.title}<" in b)
        assert f'data-answer="{float(q.answer)!r}" data-tolerance="{q.tolerance!r}"' in block
    script = (tmp_path / "notes.js").read_text(encoding="utf-8")
    assert '"quiz-number"' in script and 'closest(".quiz-choice")' in script


def test_a_quizs_right_choice_is_anywhere():
    """#950 A10 (N-1): the right answer, which `make` mostly writes first, is first in about its share of the
    course's choice problems (it was 138 of 149), and each problem's order is the same in every export."""
    first = asked = 0
    for page in links.NOTES_MODULES:
        quiz = notes_export.quiz_html(page)
        assert quiz == notes_export.quiz_html(page), "a fixed order"
        for block in quiz.split('<div class="quiz">')[1:]:
            choices = re.findall(r'<button type="button" class="quiz-choice"[^>]*>', block)
            if choices:
                asked += 1
                first += " data-right" in choices[0]
    assert asked > 100 and first < 0.45 * asked, (first, asked)


def test_the_web_fonts_are_the_apps_fonts_as_released_woff2():
    """#915: the notes' fonts are the app's (`fonts/*.otf`), each as its project's own WOFF2 file, with the licenses
    beside them; every one is @font-face'd in the stylesheet."""
    web = notes_export.WEBFONTS
    app = notes_export.WEBFONTS.parent / "fonts"
    woff2 = sorted(p.stem for p in web.glob("*.woff2"))
    assert woff2 == sorted(p.stem for p in app.glob("*.otf"))
    assert all((web / f"{stem}.woff2").read_bytes()[:4] == b"wOF2" for stem in woff2)
    for license in ("OFL.txt", "OFL-IBMPlexSans.txt"):
        assert (web / license).read_text(encoding="utf-8") == (app / license).read_text(encoding="utf-8")
    css = notes_export.stylesheet()
    assert all(f"url('fonts/{stem}.woff2') format('woff2')" in css for stem in woff2)
    assert ".otf" not in css


KATEX = notes_export.KATEX_DIR


def test_katex_notes_carry_their_latex_and_load_the_katex_beside_them(tmp_path):
    """The equations (#915, the default): each is its LaTeX for KaTeX, its plain text shown (and named for screen
    readers) until it's typeset; KaTeX's stylesheet, script and fonts are the copy beside the notes, no CDN."""
    import html

    from vib_tutorial.course import maths

    notes_export.export(tmp_path, "Light", ["glossary", "isolation_page"])
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    eqs = re.findall(r'<span class="eq" role="math" aria-label="([^"]*)" data-tex="([^"]*)">([^<]*)</span>', page)
    assert len(eqs) > 5 and "<svg" not in page.split("<body>")[1].split('class="fig"')[0]
    assert all(alt == shown and html.unescape(tex) in maths.EQUATIONS.values() for alt, tex, shown in eqs)
    assert (
        '<link rel="stylesheet" href="katex/katex.min.css">' in page
        and '<script defer src="katex/katex.min.js"' in page
    )
    assert "http" not in page.split("<body>")[0], "nothing from the network: the notes work offline"
    assert "&quot;displayMode&quot;: true" in page and "&quot;output&quot;: &quot;htmlAndMathml&quot;" in page
    assert "removeAttribute(&#x27;aria-label&#x27;)" in page, "the stand-in name goes once MathML is there"
    fonts = re.findall(r"url\((fonts/[^)]+\.woff2)\)", (tmp_path / "katex" / "katex.min.css").read_text())
    assert len(fonts) == 20 and all((tmp_path / "katex" / f).exists() for f in fonts), "every woff2 it names"
    css = (tmp_path / "notes.css").read_text(encoding="utf-8")
    assert ".eq > svg" in css and ".eq svg" not in css, "the SVG equations' sizing leaves KaTeX's radicals be"
    glossary = (tmp_path / "glossary.html").read_text(encoding="utf-8")
    assert "katex.min.js" not in glossary, "a page with no equations loads no KaTeX"
    try:
        notes_export.export(tmp_path, "Light", ["glossary"], equations="mathjax")
    except ValueError as e:
        assert "svg" in str(e) and "katex" in str(e)
    else:
        raise AssertionError("an unknown way to typeset is refused")


def test_svg_equations_are_still_there_to_choose(tmp_path):
    """`equations="svg"`: each equation typeset now, as outlines, named for screen readers; no KaTeX copied."""
    notes_export.export(tmp_path, "Light", ["isolation_page"], equations="svg")
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    assert page.count('<span class="eq" role="img" aria-label="') > 5 and "katex" not in page
    assert "fill='currentColor'" in page or 'fill="currentColor"' in page, "in the text's color, whatever the theme"
    assert not (tmp_path / "katex").exists()


def test_the_katex_copy_is_the_pinned_build():
    """The package's KaTeX is npm's katex@KATEX as shipped: the script's and stylesheet's bytes match their hashes,
    and the parse test below runs the same script."""
    import base64
    import hashlib

    def sha384(name: str) -> str:
        return f"sha384-{base64.b64encode(hashlib.sha384((KATEX / name).read_bytes()).digest()).decode()}"

    assert sha384("katex.min.js") == notes_export.KATEX_JS and sha384("katex.min.css") == notes_export.KATEX_CSS
    assert notes_export.KATEX.encode() in (KATEX / "katex.min.js").read_bytes() and (KATEX / "LICENSE").exists()


def test_every_equation_parses_in_katex():
    """Every display equation the course loads (`maths.EQUATIONS`, filled as each page's notes gather) typesets in
    KaTeX with nothing unknown (strict mode): a web front end shows them all. KaTeX runs in QuickJS here."""
    import quickjs

    from vib_tutorial.course import maths
    from vib_tutorial.course.notes_pages import page_html

    for name in links.order():
        page_html(name)
    assert len(maths.EQUATIONS) > 400
    ctx = quickjs.Context()
    ctx.eval((KATEX / "katex.min.js").read_text(encoding="utf-8"))
    options = {**notes_export.KATEX_OPTIONS, "throwOnError": True}
    check = ctx.eval(
        "(function (tex, options) { try { katex.renderToString(tex, JSON.parse(options)); return '' }"
        " catch (e) { return String(e.message) } })"
    )
    failed = {tex: err for tex in maths.EQUATIONS.values() if (err := check(tex, json.dumps(options)))}
    assert not failed, "\n".join(f"{tex}\n    {err}" for tex, err in list(failed.items())[:10])
    # and the MathML KaTeX writes beside it, for screen readers, is well formed: a script or a fraction has
    # its two (or three) parts. `_{\max}` didn't (the name and an invisible operator, unwrapped): Firefox
    # rejects it. A label in a subscript is \text{max}.
    mathml = ctx.eval("(function (tex) { return katex.renderToString(tex, {displayMode: true, output: 'mathml'}) })")
    parts = {"msub": 2, "msup": 2, "msubsup": 3, "mfrac": 2, "munder": 2, "mover": 2, "munderover": 3, "mroot": 2}
    malformed = [
        (tag, tex)
        for tex in maths.EQUATIONS.values()
        for tag, n in parts.items()
        for node in minidom.parseString(mathml(tex)).getElementsByTagName(tag)
        if sum(c.nodeType == c.ELEMENT_NODE for c in node.childNodes) != n
    ]
    assert not malformed, "\n".join(f"<{tag}> in {tex}" for tag, tex in malformed)


def test_the_notes_keys_are_the_egui_apps_and_an_equation_scrolls_in_its_own_box(tmp_path):
    """#950 A10: the Single oscillator's keys table leaves the Python app's own keys out (N-5), which its About box
    keeps; a display equation wider than a phone scrolls sideways by itself, not the page (N-2)."""
    notes_export.export(tmp_path, "Light", ["sdof_page"])
    page = (tmp_path / "sdof_page.html").read_text(encoding="utf-8")
    assert "Space" in page and links.PYTHON_ONLY not in page
    assert links.PYTHON_ONLY in links.keys_html(python=True)
    assert "overflow-x: auto" in notes_export.stylesheet().split(".eq[data-tex]")[1].split("}")[0]
