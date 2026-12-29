"""What the exported notes are made from, beside the theory files (#950 B2): the Rust exporter (`native/notes`)
writes the pages and its own tests check them; these check what it takes from the package. The web fonts, the
pinned KaTeX (which every equation must parse in), `notes.js`'s search (run in QuickJS), and the figures as the
notes show them."""

import base64
import hashlib
import json
import re
from pathlib import Path
from xml.dom import minidom

import pytest

from vib_tutorial.course import figures, links, maths

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "vib_tutorial"
KATEX = PACKAGE / "katex"
WEBFONTS = PACKAGE / "webfonts"
NOTES_JS = PACKAGE / "notes_static" / "notes.js"
# The package's KaTeX: npm's katex@KATEX_VERSION as shipped, its script's and stylesheet's sha384 hashes.
KATEX_VERSION = "0.19.1"
KATEX_JS = "sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE"
KATEX_CSS = "sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG"
# As the notes call it (`native/notes/src/page.rs`' `katex_head`), but throwing: a failure is the test's.
KATEX_OPTIONS = {"displayMode": True, "throwOnError": True, "strict": "error", "output": "htmlAndMathml"}


def test_a_figure_drawn_in_the_probe_names_every_role_it_used():
    """`themed` turns each probe color into its role's variable, fill and stroke both, on one style attribute."""
    probe, roles = figures.probe()
    force, faint = probe.force, probe.faint
    svg = f"<svg><line x1='0' stroke='{force}' fill='{faint}'/><text fill='#123456'>x</text></svg>"
    assert figures.themed(svg, roles) == (
        "<svg><line x1='0' style=\"stroke:var(--force);fill:var(--faint)\"/><text fill='#123456'>x</text></svg>"
    )


def test_a_figure_as_the_notes_show_it_is_named_and_larger():
    """`figures.exported`: named for a screen reader by its function's docstring, its colors the theme's
    variables, drawn `EXPORT_SCALE` times the size it's drawn for the app."""
    figures.all_figures()
    draw = figures.FIGURES["fig:mounts"]
    name = " ".join(draw.__doc__.strip().split("\n\n")[0].split()).replace("'", "&#x27;")
    svg = figures.exported("mounts")
    assert svg.startswith(f'<svg role="img" aria-label="{name}"') and "var(--" in svg
    assert not re.search(r"(?:fill|stroke)=['\"]#0", svg), "every probe color a role"
    width = float(re.search(r"width='([\d.]+)'", svg).group(1))
    assert width == round(float(re.search(r"width=['\"]([\d.]+)", draw()).group(1)) * figures.EXPORT_SCALE, 1)
    with pytest.raises(KeyError):
        figures.exported("no-such-figure")


def test_the_web_fonts_are_the_apps_fonts_as_released_woff2():
    """#915: the notes' fonts are the app's (`fonts/*.otf`), each as its project's own WOFF2 file, with the licenses
    beside them."""
    app = PACKAGE / "fonts"
    woff2 = sorted(p.stem for p in WEBFONTS.glob("*.woff2"))
    assert woff2 == sorted(p.stem for p in app.glob("*.otf"))
    assert all((WEBFONTS / f"{stem}.woff2").read_bytes()[:4] == b"wOF2" for stem in woff2)
    for license in ("OFL.txt", "OFL-IBMPlexSans.txt"):
        assert (WEBFONTS / license).read_text(encoding="utf-8") == (app / license).read_text(encoding="utf-8")


def test_the_katex_copy_is_the_pinned_build():
    """The package's KaTeX is npm's katex@KATEX_VERSION as shipped: the script's and stylesheet's bytes match their
    hashes, its fonts are there, and the parse test below runs the same script."""

    def sha384(name: str) -> str:
        return f"sha384-{base64.b64encode(hashlib.sha384((KATEX / name).read_bytes()).digest()).decode()}"

    assert sha384("katex.min.js") == KATEX_JS and sha384("katex.min.css") == KATEX_CSS
    assert KATEX_VERSION.encode() in (KATEX / "katex.min.js").read_bytes() and (KATEX / "LICENSE").exists()
    fonts = re.findall(r"url\((fonts/[^)]+\.woff2)\)", (KATEX / "katex.min.css").read_text(encoding="utf-8"))
    assert len(fonts) == 20 and all((KATEX / f).exists() for f in fonts), "every woff2 it names"


def test_every_equation_parses_in_katex():
    """Every display equation the course loads (`maths.EQUATIONS`, filled as each page's notes gather) typesets in
    KaTeX with nothing unknown (strict mode): the browser shows them all. KaTeX runs in QuickJS here."""
    import quickjs

    from vib_tutorial.course.notes_pages import page_html

    for name in links.order():
        page_html(name)
    assert len(maths.EQUATIONS) > 400
    ctx = quickjs.Context()
    ctx.eval((KATEX / "katex.min.js").read_text(encoding="utf-8"))
    check = ctx.eval(
        "(function (tex, options) { try { katex.renderToString(tex, JSON.parse(options)); return '' }"
        " catch (e) { return String(e.message) } })"
    )
    failed = {tex: err for tex in maths.EQUATIONS.values() if (err := check(tex, json.dumps(KATEX_OPTIONS)))}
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


def test_the_notes_are_searched_by_their_plain_text():
    """#915 search: notes.js's `notesSearch` (run here in QuickJS) over an index as `search-index.js` writes it, a
    page its file, its title and its sections: every word, accents and case ignored, a heading's words first, the
    words marked in the snippet."""
    import quickjs

    index = [
        [
            "isolation_page.html",
            "Vibration isolation",
            [
                ["goals", "On this page you'll", "see how a machine's mounts cut the force reaching the floor"],
                [
                    "transmissibility",
                    "Transmissibility",
                    "Transmissibility is the ratio of the force transmitted to the force applied.",
                ],
            ],
        ],
        ["sdof_page.html", "Single oscillator", [["damping", "Damping", "Isolation needs some damping as well."]]],
    ]
    ctx = quickjs.Context()
    ctx.eval(NOTES_JS.read_text(encoding="utf-8"))  # no document here: only notesSearch is made
    run = ctx.eval("(function (index, q) { return JSON.stringify(notesSearch(JSON.parse(index), q, 30)) })")

    def search(query):
        return json.loads(run(json.dumps(index), query))

    found = search("TRANSMISSIBÍLITY")
    assert found and (found[0]["file"], found[0]["id"]) == ("isolation_page.html", "transmissibility")
    snippet = found[0]["snippet"]
    assert "<mark>" in snippet and "<" not in snippet.replace("<mark>", "").replace("</mark>", "")
    both = search("isolation damping")
    assert [f["file"] for f in both] == ["sdof_page.html"], "every word, in one section"
    assert search("zzqx") == [] and search("   ") == []
    # a Greek letter by its name, a dash by any other (N-10)
    index[1][2].append(["natural", "ζ and ωn", "The ratio ζ sets the Craig–Bampton reduction’s decay."])
    assert search("zeta")[0]["id"] == "natural" and search("omega_n")[0]["id"] == "natural"
    assert search("craig-bampton")[0]["id"] == "natural"
    # a word found whole first, then starting a longer word, then inside one (#950 N3-3): "mode" isn't "model"
    index.append(
        [
            "updating_page.html",
            "Updating",
            [["model", "Model updating", "The model is updated."], ["shapes", "Mode shapes", "A mode is a shape."]],
        ]
    )
    assert [f["id"] for f in search("mode")] == ["shapes", "model"]
    index.append(["x.html", "X", [["inside", "Furniture", "two commodes"], ["whole", "Notes", "one mode"]]])
    assert [f["id"] for f in search("mode")][-1] == "inside", "inside a word, last"


def test_the_python_and_the_rust_read_an_equation_alike():
    """`maths.SYMBOLS` and `native/notes`' `maths.rs` give each LaTeX command the same character, so an equation's
    plain text (its name until KaTeX typesets it, and the search's) is the same from either."""
    rust = (PACKAGE.parent.parent / "native" / "notes" / "src" / "maths.rs").read_text(encoding="utf-8")
    table = rust[rust.index("const SYMBOLS") :]
    pairs = {
        f"\\{k}": (chr(int(v[3:-1], 16)) if v.startswith("\\u{") else v)
        for k, v in re.findall(r'\("(\w+)", "([^"]+)"\)', table)
    }
    assert pairs == maths.SYMBOLS


def test_a_derivation_needs_its_summary(tmp_path, monkeypatch):
    (tmp_path / "bare.html").write_text("<p>a</p><derivation>b</derivation>", encoding="utf-8")
    monkeypatch.setattr(links, "THEORY", tmp_path)
    with pytest.raises(ValueError, match="without a summary"):
        links.load_notes("bare")
