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
    """`html` with an anchor on every <h3> that lacks one (section-1, section-2, …), so the contents reach it."""
    count = 0

    def add(match: re.Match) -> str:
        nonlocal count
        count += 1
        inner = match.group(1)
        return match.group(0) if ANCHOR.search(inner) else f'<h3><a name="section-{count}"></a>{inner}</h3>'

    return HEADING.sub(add, html)
