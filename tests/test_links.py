"""The Theory notes' links: every page link lands on a section that exists, and "Before this page" only
sends the reader back to pages earlier in the course."""

import itertools
import re

import pytest

from vib_tutorial.course.links import COURSE, PAGE_TITLES


def notes() -> dict[str, str]:
    from vib_tutorial.course import (
        bearings_trials,
        cms_trials,
        continuum_trials,
        coupling_trials,
        frf_trials,
        integration_trials,
        jeffcott_trials,
        sim_trials,
        stability_trials,
    )
    from vib_tutorial.gui import (
        active_control,
        bases,
        deriving,
        diagnostics,
        duffing,
        fatigue,
        fluid_structure,
        forcing,
        frame_builder,
        gyroscope,
        isolation,
        modal_test,
        model_updating,
        oma,
        pendulum,
        quarter_car,
        random_vibration,
        rigid_body,
        rigid_mounts,
        rotor_builder,
        rotor_measurements,
        sdof,
        self_excited,
        shock,
        signals,
        state_space,
        test_planning,
        torsional,
        variability,
        vibroacoustics,
    )

    return {
        "sdof_page": sdof.NOTES_HTML,
        "forcing_page": forcing.NOTES_HTML,
        "isolation_page": isolation.NOTES_HTML,
        "deriving_page": deriving.NOTES_HTML,
        "bases_page": bases.NOTES_HTML,
        "state_page": state_space.NOTES_HTML,
        "sim_page": sim_trials.NOTES_HTML,
        "frf_page": frf_trials.NOTES_HTML,
        "continuum_page": continuum_trials.NOTES_HTML,
        "random_page": random_vibration.NOTES_HTML,
        "shock_page": shock.NOTES_HTML,
        "coupling_page": coupling_trials.NOTES_HTML,
        "cms_page": cms_trials.NOTES_HTML,
        "frame_page": frame_builder.NOTES_HTML,
        "planning_page": test_planning.NOTES_HTML,
        "signals_page": signals.NOTES_HTML,
        "test_page": modal_test.NOTES_HTML,
        "oma_page": oma.NOTES_HTML,
        "rotor_measurements_page": rotor_measurements.NOTES_HTML,
        "updating_page": model_updating.NOTES_HTML,
        "torsional_page": torsional.NOTES_HTML,
        "duffing_page": duffing.NOTES_HTML,
        "fluid_page": fluid_structure.NOTES_HTML,
        "rotor_page": jeffcott_trials.NOTES_HTML,
        "stability_page": stability_trials.NOTES_HTML,
        "bearings_page": bearings_trials.NOTES_HTML,
        "rotor_builder_page": rotor_builder.NOTES_HTML,
        "diagnostics_page": diagnostics.NOTES_HTML,
        "variability_page": variability.NOTES_HTML,
        "quarter_car_page": quarter_car.NOTES_HTML,
        "mounts_page": rigid_mounts.NOTES_HTML,
        "acoustics_page": vibroacoustics.NOTES_HTML,
        "pendulum_page": pendulum.NOTES_HTML,
        "active_control_page": active_control.NOTES_HTML,
        "self_excited_page": self_excited.NOTES_HTML,
        "fatigue_page": fatigue.NOTES_HTML,
        "integration_page": integration_trials.NOTES_HTML,
        "gyroscope_page": gyroscope.NOTES_HTML,
        "rigid_body_page": rigid_body.NOTES_HTML,
    }


ORDER = [name for _, pages in COURSE for name, _, _ in pages]


def test_the_course_lists_every_page_once():
    assert sorted(ORDER) == sorted(PAGE_TITLES) == sorted(notes())


def test_every_page_but_the_main_windows_names_its_class():
    from PySide6 import QtWidgets

    from vib_tutorial.course.links import PAGE_CLASSES, page_class

    assert list(PAGE_CLASSES) == [name for name in ORDER if name != "sim_page"], "in the course's order"
    for name in PAGE_CLASSES:
        assert issubclass(page_class(name), QtWidgets.QWidget), name


@pytest.mark.parametrize("page", ORDER)
def test_page_links_land_on_a_section(page):
    html = notes()
    anchors = {p: set(re.findall(r'<a name=["\']([^"\']+)["\']', h)) for p, h in html.items()}
    text = html[page]
    for target, anchor in re.findall(r'href="page:([a-z_]+)(?:#([^"]+))?"', text):
        assert target in html, target
        assert not anchor or anchor in anchors[target], f"{page} links to {target}#{anchor}"
    for anchor in re.findall(r'href="#([^"]+)"', text):
        assert anchor in anchors[page], f"{page} links to its own #{anchor}"


@pytest.mark.parametrize("page", ORDER[1:])
def test_before_this_page_points_back(page):
    text = notes()[page]
    line = re.search(r"<p><i>Before this page: (.*?)</i></p>", text)
    assert line, f"{page} has no Before this page line"
    for target in re.findall(r'href="page:([a-z_]+)', line.group(1)):
        assert ORDER.index(target) < ORDER.index(page), f"{page} asks for {target} first"


@pytest.mark.parametrize("page", ORDER)
def test_every_page_ends_with_its_takeaways(page):
    assert '<a name="takeaways"></a>What to take away' in notes()[page]


def test_notes_files_write_out_their_tags(tmp_path, monkeypatch):
    from vib_tutorial.course import links

    (tmp_path / "page.html").write_text(
        '<before>\n<a href="page:sdof_page#equation">The equation</a>\n</before>\n<h3>Text</h3>\n<!--TRIALS-->\n'
        "<takeaways>\n<li>One.</li>\n<li>Two,\nover two lines.</li>\n</takeaways>\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(links, "THEORY", tmp_path)
    html = links.load_notes("page", trials="<ul><li>A trial.</li></ul>")
    assert html == (
        links.before(("sdof_page", "equation", "The equation"))
        + "\n<h3>Text</h3>\n<ul><li>A trial.</li></ul>\n"
        + links.takeaways("One.", "Two,\nover two lines.")
        + "\n"
    )
    with pytest.raises(ValueError, match="TRIALS"):
        links.load_notes("page")
    with pytest.raises(ValueError, match="COURSE"):
        links.load_notes("page", trials="", course="")


def test_every_notes_file_is_loaded():
    from pathlib import Path

    from vib_tutorial.course import links

    package = Path(links.__file__).parent.parent  # course/ and gui/: a page's notes load in either
    loaded = set(
        re.findall(
            r'load_notes\(\s*"([a-z_]+)"',
            "".join(p.read_text(encoding="utf-8") for d in ("course", "gui") for p in (package / d).glob("*.py")),
        )
    )
    files = {p.stem for p in Path(str(links.THEORY)).glob("*.html")}
    assert files == loaded


def test_the_glossarys_links_land():
    from vib_tutorial.course.notes_pages import page_html

    html = notes()
    anchors = {p: set(re.findall(r'<a name=["\']([^"\']+)["\']', h)) for p, h in html.items()}
    links_ = re.findall(r'href="page:([a-z_]+)(?:#([^"]+))?"', page_html("glossary"))
    assert len(links_) > 30
    for target, anchor in links_:
        assert target in html, target
        assert not anchor or anchor in anchors[target], f"glossary links to {target}#{anchor}"


# What the notes' markup may hold: Qt's rich-text tags the notes use, and the loader's own.
NOTES_TAGS = {
    "a",
    "b",
    "br",
    "h2",
    "h3",
    "h4",
    "i",
    "img",
    "li",
    "ol",
    "p",
    "sub",
    "sup",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}
NOTES_TAGS |= {"before", "goals", "recap", "takeaways", "eq", "m", "rm", "notation", "cite", "reading"}
ENTITIES = {"amp", "lt", "gt", "nbsp"}


def test_notes_files_parse_strictly():
    """Every `<` in a notes file opens a known tag or a comment, and every `&` an entity: Qt reads "k < k<sub>x"
    as the start of a tag and drops the text up to the next `>`, on the page and in the search index alike."""
    from vib_tutorial.course.links import THEORY

    bad = []
    for path in sorted(THEORY.iterdir()):
        if not path.name.endswith(".html"):
            continue
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"<eq>.*?</eq>", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)  # raw LaTeX
        for number, line in enumerate(text.splitlines(), 1):
            for m in re.finditer(r"<(?!!--)(/?)([A-Za-z][A-Za-z0-9]*)?", line):
                if m.group(2) is None or m.group(2).lower() not in NOTES_TAGS:
                    bad.append(f"{path.name}:{number}: {line[m.start() : m.start() + 20]!r}")
            for m in re.finditer(r"&(#?\w*);?", line):
                if not m.group(0).endswith(";") or m.group(1) not in ENTITIES:
                    bad.append(f"{path.name}:{number}: {line[m.start() : m.start() + 20]!r}")
    assert not bad, "write < as &lt; and & as &amp;:\n" + "\n".join(bad)


AHEAD = re.compile(r"\blater\b|\bahead\b|\bnext\b", re.I)


def forward_links() -> list[str]:
    """The links in each page's notes (not its "Before this page") to a page later in the course whose sentence
    doesn't say it's later ("later", "ahead", "next")."""
    from vib_tutorial.course.links import course_map, paths_html
    from vib_tutorial.course.notes_pages import page_html

    order = [name for _, pages in COURSE for name, *_ in pages]
    found = []
    for i, name in enumerate(order):
        html = page_html(name).replace(course_map(), "").replace(paths_html(), "")  # lists of pages
        text = re.sub(r'<a href="page:(\w+)[^"]*">', "\x00\\1\x00", html)  # each link a marker, then no tags
        text = re.sub(r"<[^>]+>", " ", text).replace("&amp;", "&")
        for m in re.finditer("\x00(\\w+)\x00", text):
            if m.group(1) not in order or order.index(m.group(1)) <= i:
                continue
            start = max(text.rfind(c, 0, m.start()) for c in ".!?(") + 1
            ends = [e for e in (text.find(c, m.end()) for c in ".!?)") if e >= 0]
            sentence = re.sub("\x00\\w+\x00", "", text[start : min(ends, default=len(text))])
            if not AHEAD.search(sentence):
                found.append(f"{PAGE_TITLES[name]} → {PAGE_TITLES[m.group(1)]}: {' '.join(sentence.split())}")
    return found


BEHIND = re.compile(r"\bearlier\b|\babove\b|\bbefore this\b|\blast page\b", re.I)


def pointers_the_wrong_way() -> list[str]:
    """The links whose sentence points the wrong way through the course (#478, the Theory notes audit's A1: the
    reorder left "next" and "later" on pages that had moved): to an earlier page while saying "later", "ahead" or
    "next", to a later page while saying "earlier" or "the page before", or "next" to a page that isn't the next."""
    from vib_tutorial.course.links import course_map, paths_html
    from vib_tutorial.course.notes_pages import page_html

    order = [name for _, pages in COURSE for name, *_ in pages]
    found = []
    for i, name in enumerate(order):
        html = page_html(name).replace(course_map(), "").replace(paths_html(), "")
        html = re.sub(r'<p class="next".*?</p>', "", html, flags=re.S)  # the footer's "Next: … →"
        text = re.sub(r'<a href="page:(\w+)[^"]*">', "\x00\\1\x00", html)
        text = re.sub(r"<[^>]+>", " ", text).replace("&amp;", "&")
        for m in re.finditer("\x00(\\w+)\x00", text):
            target = m.group(1)
            if target not in order or target == name:
                continue
            start = max(text.rfind(c, 0, m.start()) for c in ".!?(;") + 1
            ends = [e for e in (text.find(c, m.end()) for c in ".!?);") if e >= 0]
            sentence = text[start : min(ends, default=len(text))]
            if sentence.count("\x00") > 2:  # two links in one clause: which word is whose can't be told
                continue
            at = m.start() - start
            before = re.sub("\x00\\w+\x00", " ", sentence[:at]).split()[-4:]
            after = re.sub("\x00\\w+\x00", " ", sentence[at:]).split()[1:8]
            sentence = " ".join([*before, "…", *after])  # the words beside the link: "Fatigue page, next"
            j = order.index(target)
            ahead, behind = AHEAD.search(sentence), BEHIND.search(sentence)
            wrong = (
                (j < i and ahead and not behind)
                or (j > i and behind and not ahead)
                or (re.search(r"\bnext\b", sentence, re.I) and j > i and j != i + 1 and "later" not in sentence)
            )
            if wrong:
                found.append(f"{PAGE_TITLES[name]} → {PAGE_TITLES[target]}: {sentence}")
    return found


def test_a_pointer_says_the_right_way_through_the_course():
    found = pointers_the_wrong_way()
    assert not found, "\n".join(found)


def test_prose_says_when_a_link_goes_ahead():
    """Each page uses only ideas from the pages before it: a link to a later page is a pointer, and says so
    ("later", "ahead", "next"), so that the reader knows the page doesn't lean on it."""
    found = forward_links()
    assert not found, "\n".join(found)


def test_paths_hold_every_page_they_build_on():
    """Each path has, for each of its pages, every page that one's "Before this page" names (and theirs), once
    each and in the course's order, so it reads front to back like the course."""
    from vib_tutorial.course.links import PATHS
    from vib_tutorial.course.notes_pages import page_html

    order = [name for _, pages in COURSE for name, *_ in pages]
    needs = {}
    for name in order:
        line = re.search(r"Before this page:(.*?)</p>", page_html(name), re.S)
        needs[name] = set(re.findall(r"page:(\w+)", line.group(1))) - {name} if line else set()
    for title, _, pages in PATHS:
        assert list(pages) == sorted(set(pages), key=order.index), f"{title}: out of order or repeated"
        for page in pages:
            missing = needs[page] - set(pages)
            assert not missing, f"{title}: {page} builds on {sorted(missing)}"


def test_headings_without_an_anchor_get_one_for_the_contents():
    from vib_tutorial.course.notes_pages import anchored

    html = anchored('<h3>One</h3><p>text</p><h3><a name="two"></a>Two</h3><h3>Three</h3>')
    assert html == (
        '<h3><a name="section-1"></a>One</h3><p>text</p><h3><a name="two"></a>Two</h3>'
        '<h3><a name="section-3"></a>Three</h3>'
    )
    assert anchored(html) == html  # anchoring twice changes nothing


@pytest.mark.parametrize("page", ORDER)
def test_goals_set_up_the_pages_own_trials_and_problems(page):
    """A goal's or a recap's `trial:` and `practice:` links name its own page, a Thing to try it has and a problem
    it asks."""
    from vib_tutorial.course.links import page_module
    from vib_tutorial.gui.practice import problems

    text = notes()[page]
    found = re.findall(r'href="(trial|practice):([a-z_]+)#([^"]+)"', text)
    if not found:
        return
    from vib_tutorial.course import sim_trials

    trials = sim_trials.TRIALS if page == "sim_page" else getattr(page_module(page), "TRIALS", ())
    keys = {p.key for p in problems(page)}
    if any(scheme == "trial" for scheme, _, _ in found):
        assert '<a name="goals"></a>' in text  # a recap links problems only
    for scheme, target, what in found:
        assert target == page, f"{page}'s goal links to {target}"
        if scheme == "trial":
            assert 1 <= int(what) <= len(trials), f"{page} has no trial {what}"
        else:
            assert what in keys, f"{page} has no problem {what}"


def test_a_parts_recap_links_its_problems_by_title():
    from vib_tutorial.core.practice import Problem
    from vib_tutorial.course import links

    found = Problem("spin", "A spin", "rotor_page", "", lambda rng: None)  # type: ignore[arg-type, return-value]
    html = links.RECAP.sub(
        lambda m: links.recap(
            links.ITEM.findall(m.group(2)), [(found.page, k, found.title) for k in m.group(1).split()]
        ),
        '<recap problems="spin">\n<li>One.</li>\n<li>Two.</li>\n</recap>',
    )
    assert html == (
        "<p><b>From this part</b></p><ul><li>One.</li><li>Two.</li></ul>"
        '<p><i>Practice it:</i> <a href="practice:rotor_page#spin">A spin</a></p>'
    )
    assert links.recap(["Only."], []) == "<p><b>From this part</b></p><ul><li>Only.</li></ul>"


def test_goals_are_written_out_with_their_links():
    from vib_tutorial.course.links import GOAL, GOALS, goals

    html = '<goals page="sdof_page">\n<li trial="2" problem="quickest-return">see it;</li>\n</goals>'
    out = GOALS.sub(lambda m: goals(m.group(1), *GOAL.findall(m.group(2))), html)
    assert out == (
        '<h3><a name="goals"></a>On this page you\'ll</h3><ul><li>see it; '
        '<a href="trial:sdof_page#2">Try it</a> · <a href="practice:sdof_page#quickest-return">Practice it</a>'
        "</li></ul>"
    )


def test_every_page_closes_with_a_link_to_the_next_and_the_keys_step_through_them(main_window):
    """The notes end on "Next: … →" (the last page's on nothing), in the Theory window and the page's tab alike;
    Ctrl+PgDown and Ctrl+PgUp step through the course in its order."""
    from PySide6 import QtGui

    from vib_tutorial.course.links import next_html, order, title
    from vib_tutorial.course.notes_pages import page_html

    pages = order()
    for name, after in itertools.pairwise(pages):
        assert page_html(name).endswith(
            f'<a href="page:{after}"><b>Next: {title(after).replace('&&', '&amp;')} →</b></a></p>'
        ), name
    assert next_html(pages[-1]) == "" and "Next:" not in page_html(pages[-1])[-300:]

    w = main_window
    keys = {s.key().toString(): s for s in w.findChildren(QtGui.QShortcut)}
    w.show_page("sim_page")
    assert f"Next: {title(pages[pages.index('sim_page') + 1])} →" in w.sim_page.theory.toPlainText()
    keys["Ctrl+PgDown"].activated.emit()
    assert w.page_name(w.pages.currentWidget()) == pages[pages.index("sim_page") + 1]
    keys["Ctrl+PgUp"].activated.emit()
    keys["Ctrl+PgUp"].activated.emit()
    assert w.page_name(w.pages.currentWidget()) == pages[pages.index("sim_page") - 1]
    w.show_page(pages[0])
    keys["Ctrl+PgUp"].activated.emit()  # the first has none before it
    assert w.page_name(w.pages.currentWidget()) == pages[0]


def test_the_next_line_prints_an_ampersand_once():
    """A course title's && is Qt's mnemonic escape for one &: the notes' "Next: … →" line shows one (the Theory
    Notes Audit's P2: eight pages ended "Next: Coordinates && bases →")."""
    from vib_tutorial.course import links

    lines = [links.next_html(attr) for attr in links.order()]
    assert any("Coordinates &amp; bases" in line for line in lines)
    assert not [line for line in lines if "&&" in line]


def test_every_page_is_on_a_path():
    """Each page is on at least one of the paths through the course (eleven were on none, #689 item 7)."""
    from vib_tutorial.course.links import PATHS, order

    on = {page for _, _, pages in PATHS for page in pages}
    assert [p for p in order() if p not in on] == []


def test_each_page_opens_on_what_it_builds_on():
    """The page standard's item 5: a page builds on an earlier page's system and says so in one line. Each page's
    notes, after its Before links and goals, open on a paragraph that names or links an earlier page (the course's
    first page has none to name). #689 item 18 added the eight that didn't."""
    import html
    from pathlib import Path

    from vib_tutorial.course import links

    course = Path(links.__file__).parent
    order = links.order()
    missing = []
    for i, page in enumerate(order[1:], start=1):
        module = course / f"{links.NOTES_MODULES[page]}.py"
        name = re.search(r'load_notes\(\s*"(\w+)"', module.read_text(encoding="utf-8"))
        assert name, f"{page}: no load_notes in {module.name}"
        text = (Path(str(links.THEORY)) / f"{name.group(1)}.html").read_text(encoding="utf-8")
        text = re.sub(r"<goals.*?</goals>|<!--.*?-->|<h\d.*?</h\d>", "", text.split("</before>", 1)[-1], flags=re.S)
        paragraphs = [p for p in re.findall(r"<p[^>]*>(.*?)</p>", text, re.S) if "Symbols are defined" not in p]
        first = paragraphs[0] if paragraphs else ""
        earlier = order[:i]
        plain = html.unescape(re.sub(r"<[^>]+>", "", first))
        titles = [links.title(e).replace("&&", "&").split(" (")[0].split(" &")[0] for e in earlier]
        if not set(re.findall(r"page:(\w+)", first)) & set(earlier) and not any(t in plain for t in titles):
            missing.append(page)
    assert not missing, f"open on the earlier page each builds on: {missing}"
