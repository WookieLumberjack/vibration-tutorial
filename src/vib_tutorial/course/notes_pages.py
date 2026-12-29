"""Every page's notes as HTML, gathered from the course's Qt-free modules (#478 item 9; #950 A12).

`page_html(name)` is a page's notes as the export starts from them (`native/notes`' `load.rs` does the same): its module's `NOTES_HTML`
(`links.page_module`, the module `links.NOTES_MODULES` names), its headings anchored and its "Next: …" line after
them; or the glossary's.

Working on it: `test_links` and `test_notes_markup` read every page through it.
"""

from __future__ import annotations

import re

from . import links

HEADING = re.compile(r"<h3>(.*?)</h3>", re.S)
ANCHOR = re.compile(r'<a name="([^"]+)"></a>')
NAMED = re.compile(r'\b(?:name|id)="([^"]+)"')
TAG_OR_ENTITY = re.compile(r"<[^>]*>|&[#\w]+;")
GLOSSARY = "glossary"  # the glossary's name where a page's would be


def page_html(name: str) -> str:
    """Page `name`'s notes (an attribute from links.COURSE); or the glossary."""
    if name == GLOSSARY:
        from .abbreviations import abbreviations_html
        from .notation import glossary_html

        return anchored(links.load_notes("glossary", glossary=glossary_html(), abbreviations=abbreviations_html()))
    html = links.page_module(name).NOTES_HTML
    return anchored(html) + links.next_html(name)


def anchored(html: str) -> str:
    """`html` with an anchor on every <h3> that lacks one, so the contents reach it: made of its words, so a link to it
    holds when a heading is added before it (#950 N3-4); one already on the page gets -2, -3, …, and a heading with
    no letter or digit section-<n>. `native/notes`' `load::anchored` is the same."""
    count = 0
    taken = set(NAMED.findall(html))

    def add(match: re.Match) -> str:
        nonlocal count
        count += 1
        inner = match.group(1)
        if ANCHOR.search(inner):
            return match.group(0)
        words = re.findall(r"[a-z0-9]+", TAG_OR_ENTITY.sub(" ", inner).lower())
        base = "-".join(words) if words else f"section-{count}"
        name, n = base, 2
        while name in taken:
            name, n = f"{base}-{n}", n + 1
        taken.add(name)
        return f'<h3><a name="{name}"></a>{inner}</h3>'

    return HEADING.sub(add, html)
