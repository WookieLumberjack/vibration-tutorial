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
    """docs/code-layout.md's list of the pages' modules (CLAUDE.md points to it) has every page, by its egui module and
    its course module, both of which exist."""
    text = (ROOT / "docs" / "code-layout.md").read_text(encoding="utf-8")
    for _, pages in COURSE:
        for attr, _, _ in pages:
            line = re.search(rf"^  - .*\(`{attr}`\): `(\w+)\.rs`.*?`course/(\w+)\.py`", text, re.M)
            assert line, attr
            assert (ROOT / "native/app/src" / f"{line.group(1)}.rs").exists(), attr
            assert (ROOT / "src/vib_tutorial/course" / f"{line.group(2)}.py").exists(), attr


def test_no_text_counts_the_pages_by_hand():
    """A page count written into the notes, the docs or the window's text matches the course (the first page's
    notes said "All 41 pages" when there were 39): better, the text doesn't count them (#689 item 7)."""
    from vib_tutorial.course.links import order

    n = len(order())
    texts = [
        *PAGES,
        *sorted((ROOT / "src/vib_tutorial/theory").glob("*.html")),
        *(ROOT / "native/app/src").glob("*.rs"),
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


def test_the_release_notes_take_the_versions_changelog_section():
    """`.github/release-notes.md` is a template (#950 R3-7): `scripts/release_notes.py` fills its slot with the
    tag's CHANGELOG section, and stops a tag whose version has none."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts" / "release_notes.py")
    assert spec is not None and spec.loader is not None
    release_notes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release_notes)
    template = (ROOT / ".github" / "release-notes.md").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    written = release_notes.notes(template, changelog, "v0.5.0")
    assert written.startswith("## 0.5.0 (2026-12-28)\n") and "{changes}" not in written
    assert "## 0.4.0" not in written and "## Downloads" in written
    with pytest.raises(ValueError, match=r"no section for 9\.9\.9"):
        release_notes.notes(template, changelog, "v9.9.9")


def test_the_changelog_fragments_are_one_bullet_each_and_fold_in():
    """A pull request's CHANGELOG line is a fragment in changelog.d (its README), so pull requests never conflict
    over the changelog; `scripts/changelog.py` folds them under *Unreleased*, newest at the top."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("changelog", ROOT / "scripts" / "changelog.py")
    assert spec is not None and spec.loader is not None
    changelog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(changelog)
    assert [p for path in changelog.fragments() if (p := changelog.problem(path))] == []
    top = "# Changelog\n\nIntro.\n\n"
    released = "## 0.3.0 (2026-12-26)\n\n- shipped\n"
    new = ["- newer (#2)", "- new\n  wrapped (#1)"]
    assert changelog.fold(top + "## Unreleased\n\n- old\n\n" + released, new) == (
        top + "## Unreleased\n\n- newer (#2)\n- new\n  wrapped (#1)\n- old\n\n" + released
    )
    assert changelog.fold(top + released, new[:1]) == top + "## Unreleased\n\n- newer (#2)\n\n" + released
    assert changelog.fold(top + "## Unreleased\n\n" + released, new[:1]) == (
        top + "## Unreleased\n\n- newer (#2)\n\n" + released
    )
    # into a version bumped but not yet tagged (#1073 TST4): below its summary, above its bullets, redated
    bumped = "## 0.4.0 (2026-12-27)\n\nSummary.\n\n- first\n\n"
    assert changelog.fold_into(top + bumped + released, "0.4.0", new, "2026-12-30") == (
        top + "## 0.4.0 (2026-12-30)\n\nSummary.\n\n- newer (#2)\n- new\n  wrapped (#1)\n- first\n\n" + released
    )
    assert changelog.fold_into(
        top + "## 0.4.0 (2026-12-27)\n\nSummary.\n\n" + released, "0.4.0", new[:1], "2026-12-30"
    ) == (top + "## 0.4.0 (2026-12-30)\n\nSummary.\n\n- newer (#2)\n\n" + released)
    with pytest.raises(ValueError, match=r"no section for 9\.9\.9"):
        changelog.fold_into(top + released, "9.9.9", new, "2026-12-30")


def test_every_test_the_docs_name_exists():
    """A test named in backticks in the docs, CLAUDE.md, a docstring or a comment (a module's path or a test's name)
    exists, as a test module or a test function (Python or Rust); a name ending in an underscore or "..." is a
    prefix of one (test_numbers_ and the notes' name). A test renamed or split otherwise leaves its old name behind (#689 item 19 found 8)."""
    tests = ROOT / "tests"
    rust = [p for p in (ROOT / "native").rglob("*.rs") if "target" not in p.parts]
    modules = {p.stem for p in tests.rglob("*.py")} | {p.stem for p in rust}
    functions = set()
    for p in [*tests.rglob("*.py"), *rust]:
        functions |= set(re.findall(r"(?:def|fn) (test_\w+|\w+)\s*\(", p.read_text(encoding="utf-8")))
    names = modules | functions
    texts = [
        *(ROOT / "src").rglob("*.py"),
        *(ROOT / "scripts").rglob("*.py"),
        *tests.rglob("*.py"),
        *rust,
        *PAGES,
        ROOT / "CLAUDE.md",
        ROOT / "CONTRIBUTING.md",
    ]
    stale = []
    for path in texts:
        text = path.read_text(encoding="utf-8")
        for quoted in re.findall(r"`([^`\n]+)`", text):
            for m in re.finditer(r"(?<![\w])(test_\w+)(\.py|\.rs)?(\.\.\.)?", quoted):
                name, prefix = m.group(1), m.group(3) or m.group(1).endswith("_")
                found = any(n.startswith(name) for n in names) if prefix else name in names
                if not found:
                    stale.append(f"{path.relative_to(ROOT)}: {quoted}")
        for m in re.finditer(r"(?<![\w/])tests/([\w/]+\.py)\b", text):
            if not (tests / m.group(1)).exists():
                stale.append(f"{path.relative_to(ROOT)}: tests/{m.group(1)}")
    assert not stale, f"tests named that don't exist: {sorted(set(stale))}"


def test_the_egui_app_and_the_package_share_a_version():
    """The egui app's version (native/Cargo.toml's workspace, which vib-app and vib-native take) is
    pyproject.toml's: the release's tag check reads both (#950 A5)."""
    py = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    cargo = (ROOT / "native" / "Cargo.toml").read_text(encoding="utf-8")
    ws = re.search(r'^\[workspace\.package\]\nversion = "([^"]+)"', cargo, re.M)
    assert py and ws and py.group(1) == ws.group(1)
    for crate in ("app",):
        assert "version.workspace = true" in (ROOT / "native" / crate / "Cargo.toml").read_text(encoding="utf-8")
