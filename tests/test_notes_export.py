"""The notes exported as static HTML and SVG (`course/notes_export.py`, `scripts/export_notes.py`)."""

import json
import re
import subprocess
import sys
from pathlib import Path
from xml.dom import minidom

from vib_tutorial.course import links, notes_export

ROOT = Path(__file__).resolve().parent.parent
LEFT_BEHIND = re.compile(r'src="(?:eq|fig):|href="(?:page|trial|practice):')


def test_a_page_exports_with_its_equations_figures_and_links(tmp_path):
    written = notes_export.export(tmp_path, "Light", ["glossary", "isolation_page"])
    assert [p.name for p in written] == ["index.html", "glossary.html", "isolation_page.html"]
    assert (tmp_path / "fonts" / "STIXTwoText-Regular.otf").exists()
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    assert not LEFT_BEHIND.search(page)  # nothing only the app can show or follow
    assert page.count('<span class="eq"') > 5 and page.count('<span class="fig"><svg') >= 2
    assert "Try it" not in page and "Practice it" not in page  # a goal's links set up the running page
    pages = set(links.order())
    targets = re.findall(r'href="([a-z_]+)\.html(?:#[^"]*)?"', page)
    assert "sdof_page" in targets and set(targets) <= pages | {"index", "glossary"}
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(f'href="{p}.html"' in index for p in pages)


def test_dark_notes_draw_light_on_dark(tmp_path):
    notes_export.export(tmp_path, "Dark", ["glossary"])
    page = (tmp_path / "glossary.html").read_text(encoding="utf-8")
    assert "background: #" in page and "color: #e4e6e9" in page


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
    for page in links.order():
        assert not LEFT_BEHIND.search((tmp_path / f"{page}.html").read_text(encoding="utf-8")), page


VENDOR = ROOT / "tests" / "vendor" / "katex"


def test_katex_notes_carry_their_latex_and_load_katex_by_its_hashes(tmp_path):
    """`equations="katex"` (#689 item 12): each equation is its LaTeX for KaTeX, its plain text shown until it's
    typeset; the stylesheet and script come by their integrity hashes."""
    import html

    from vib_tutorial.course import maths

    notes_export.export(tmp_path, "Light", ["glossary", "isolation_page"], equations="katex")
    page = (tmp_path / "isolation_page.html").read_text(encoding="utf-8")
    eqs = re.findall(r'<span class="eq" role="math" aria-label="([^"]*)" data-tex="([^"]*)">([^<]*)</span>', page)
    assert len(eqs) > 5 and "<svg" not in page.split("<body>")[1].split('class="fig"')[0]
    assert all(alt == shown and html.unescape(tex) in maths.EQUATIONS.values() for alt, tex, shown in eqs)
    assert f'integrity="{notes_export.KATEX_JS}"' in page and f'integrity="{notes_export.KATEX_CSS}"' in page
    assert f"katex@{notes_export.KATEX}/dist/katex.min.js" in page and "&quot;displayMode&quot;: true" in page
    assert ".eq > svg" in page and ".eq svg" not in page, "the SVG equations' sizing leaves KaTeX's radicals be"
    glossary = (tmp_path / "glossary.html").read_text(encoding="utf-8")
    assert "katex.min.js" not in glossary, "a page with no equations loads no KaTeX"
    try:
        notes_export.export(tmp_path, "Light", ["glossary"], equations="mathjax")
    except ValueError as e:
        assert "svg" in str(e) and "katex" in str(e)
    else:
        raise AssertionError("an unknown way to typeset is refused")


def test_the_tests_katex_is_the_one_the_notes_load():
    """The KaTeX the parse test runs is the build the notes load: the same version, the same bytes (its hash)."""
    import base64
    import hashlib

    js = (VENDOR / "katex.min.js").read_bytes()
    assert f"sha384-{base64.b64encode(hashlib.sha384(js).digest()).decode()}" == notes_export.KATEX_JS
    assert notes_export.KATEX.encode() in js and (VENDOR / "LICENSE").exists()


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
    ctx.eval((VENDOR / "katex.min.js").read_text(encoding="utf-8"))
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
