"""The README and docs/: every relative link and image lands (on a heading, for an anchor), and each course
group's page has a section for each of its pages, in the course's order."""

import re
from pathlib import Path

import pytest

from vib_tutorial.course.links import COURSE

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FENCE = re.compile(r"^```.*?^```", re.S | re.M)


def headings(path: Path) -> list[str]:
    return re.findall(r"^#{1,6} (.+)$", FENCE.sub("", path.read_text(encoding="utf-8")), re.M)


def anchors(path: Path) -> set[str]:
    """GitHub's anchors for the headings: lower case, punctuation dropped, spaces to hyphens, repeats numbered."""
    seen: dict[str, int] = {}
    out = set()
    for title in headings(path):
        a = re.sub(r"[^\w\- ]", "", re.sub(r"<[^>]+>|[`*]", "", title).lower()).replace(" ", "-")
        n = seen.get(a, 0)
        seen[a] = n + 1
        out.add(a if n == 0 else f"{a}-{n}")
    return out


def group_file(group: str) -> Path:
    return ROOT / "docs" / (re.sub(r"[^a-z0-9]+", "-", group.lower()).strip("-") + ".md")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_land(page):
    text = FENCE.sub("", page.read_text(encoding="utf-8"))
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    for target in targets:
        if re.match(r"[a-z]+:", target):  # http(s), mailto
            continue
        file, _, anchor = target.partition("#")
        path = (page.parent / file).resolve() if file else page
        assert path.exists(), f"{page.name} links to {target}"
        if anchor:
            assert anchor in anchors(path), f"{page.name} links to {target}"


@pytest.mark.parametrize("group, pages", COURSE, ids=[g for g, _ in COURSE])
def test_each_group_has_its_pages_in_order(group, pages):
    path = group_file(group)
    sections = re.findall(r"^## (.+)$", FENCE.sub("", path.read_text(encoding="utf-8")), re.M)
    titles = [tab.replace("&&", "&") for _, tab, _ in pages]
    # each page's section is named by its tab's title (Substructuring's spells out CMS)
    assert [t.split(" (")[0] for t in sections] == [t.split(" (")[0] for t in titles], path.name


def test_each_groups_list_at_the_top_names_its_pages_in_order():
    """The list at the top of a group's page names every page in the course's order (three had missed one)."""
    for group, pages in COURSE:
        path = group_file(group)
        listed = re.findall(r"^- \[([^\]]+)\]\(#", FENCE.sub("", path.read_text(encoding="utf-8")), re.M)
        titles = [tab.replace("&&", "&") for _, tab, _ in pages]
        assert listed[: len(titles)] == titles, path.name


def test_the_readme_lists_every_page():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for group, pages in COURSE:
        for _, tab, _ in pages:
            assert f"[{tab.replace('&&', '&')}](docs/{group_file(group).name}#" in text, tab


def test_the_readme_describes_each_page_as_the_course_map_does():
    """Each page's line in the README's Contents is the course map's (`links.COURSE`): the two drifted apart on
    nine pages as they were rebuilt (#689 item 7)."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for _, pages in COURSE:
        for _, tab, about in pages:
            line = re.search(rf"^- \[{re.escape(tab.replace('&&', '&'))}\]\([^)]*\): (.*)$", text, re.M)
            assert line and line.group(1) == about, tab


def test_code_layout_indexes_every_page():
    """docs/code-layout.md's list of the pages' modules (CLAUDE.md points to it) has every page, by a GUI module
    that exists."""
    text = (ROOT / "docs" / "code-layout.md").read_text(encoding="utf-8")
    for _, pages in COURSE:
        for attr, _, _ in pages:
            line = re.search(rf"^  - .*\(`{attr}`\): `gui/(\w+)\.py`", text, re.M)
            assert line, attr
            assert (ROOT / "src/vib_tutorial/gui" / f"{line.group(1)}.py").exists(), attr


def test_no_text_counts_the_pages_by_hand():
    """A page count written into the notes, the docs or the window's text matches the course (the first page's
    notes said "All 41 pages" when there were 39): better, the text doesn't count them (#689 item 7)."""
    from vib_tutorial.course.links import order

    n = len(order())
    texts = [
        *PAGES,
        *sorted((ROOT / "src/vib_tutorial/theory").glob("*.html")),
        *(ROOT / "src/vib_tutorial/gui").glob("*.py"),
    ]
    for path in texts:
        for count in re.findall(r"\b(\d+) pages\b", path.read_text(encoding="utf-8")):
            assert int(count) == n, f"{path.name} says {count} pages, the course has {n}"


def test_the_changelog_opens_on_whats_unreleased_or_on_this_version():
    """What's merged since the last release is under *Unreleased* (#689 item 20); a release renames it to its version,
    which `pyproject.toml` then carries, so the first heading is one or the other."""
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert version is not None
    headings = re.findall(r"^## (.+)$", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    assert headings[0] == "Unreleased" or headings[0].startswith(version[1] + " "), headings[0]
    assert headings.count("Unreleased") <= 1
