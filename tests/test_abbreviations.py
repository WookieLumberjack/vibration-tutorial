"""The glossary's abbreviations (`course/abbreviations.py`, #689 item 18): every abbreviation the notes use is
listed with its words, and nothing listed is unused."""

from pathlib import Path

from vib_tutorial.course import abbreviations, links


def used() -> set[str]:
    """The capitals every notes file's prose uses, the glossary's own text included."""
    words: set[str] = set()
    for path in Path(str(links.THEORY)).glob("*.html"):
        words |= abbreviations.capitals(path.read_text(encoding="utf-8"))
    return words


def test_every_abbreviation_in_the_notes_is_listed():
    words = used()
    unlisted = sorted(words - set(abbreviations.ABBREVIATIONS) - abbreviations.NOT_ABBREVIATIONS)
    assert not unlisted, f"add to ABBREVIATIONS with its words (or NOT_ABBREVIATIONS if a product): {unlisted}"
    unused = sorted((set(abbreviations.ABBREVIATIONS) | abbreviations.NOT_ABBREVIATIONS) - words)
    assert not unused, f"listed but no notes use them: {unused}"
    assert not set(abbreviations.ABBREVIATIONS) & abbreviations.NOT_ABBREVIATIONS


def test_the_glossary_lists_each_with_its_first_page():
    from vib_tutorial.course.notes_pages import page_html

    glossary = page_html("glossary")
    first = abbreviations.first_pages()
    for word, words in abbreviations.ABBREVIATIONS.items():
        page = first.get(word)
        where = f'<a href="page:{page}">' if page else "<td>–</td>"
        assert f"<td>{word}</td><td>{words}</td>" in glossary, word
        assert where in glossary.split(f"<td>{word}</td>", 1)[1].split("</tr>", 1)[0], word
    assert set(abbreviations.ABBREVIATIONS) - set(first) == {"SI"}  # only in the glossary's own words
