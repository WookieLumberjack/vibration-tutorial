"""The abbreviations the notes use (#478's C-17, #689 item 18): each one's words, listed in the glossary after the
symbols, with the page that first uses it in the course's order.

`ABBREVIATIONS` maps each to its words; the page is found from the notes, not kept here, so it stays right as
pages change. `NOT_ABBREVIATIONS` holds the capitals in the notes that aren't abbreviations: matrix products
written in a line of text (Tᵀ**KT**, **EI**), units (**MN**, **GN**) and a product's name.

Working on it: `tests/test_abbreviations.py` checks every abbreviation in the notes is listed here or in
`NOT_ABBREVIATIONS`, and every one listed is used.
"""

from __future__ import annotations

import html
import re
from functools import cache
from pathlib import Path

ABBREVIATIONS: dict[str, str] = {
    "ABS": "absolute sum, of the modes' peaks",
    "AF": "amplification factor, 1/2ζ",
    "API": "American Petroleum Institute, whose standards set rotating machines' limits",
    "ASTM": "ASTM International, a standards body (once the American Society for Testing and Materials)",
    "AVMI": "added virtual mass incremental (factor)",
    "BPFI": "ball-pass frequency, inner race",
    "BPFO": "ball-pass frequency, outer race",
    "BSF": "ball spin frequency",
    "CMS": "component mode synthesis",
    "COMAC": "coordinate modal assurance criterion",
    "CQC": "complete quadratic combination",
    "DC": "direct current: a signal's constant, zero-frequency part",
    "DFT": "discrete Fourier transform",
    "DOF": "degree of freedom",
    "DPR": "driving-point residue",
    "EFDD": "enhanced frequency domain decomposition",
    "EMF": "electromotive force",
    "ENBW": "equivalent noise bandwidth",
    "FDD": "frequency domain decomposition",
    "FDS": "fatigue damage spectrum",
    "FFT": "fast Fourier transform",
    "FIR": "finite impulse response",
    "FOH": "first-order hold",
    "FRF": "frequency response function",
    "FTF": "fundamental train frequency, the cage's",
    "HHT": "Hilber–Hughes–Taylor, the HHT-α scheme",
    "IIR": "infinite impulse response",
    "ISO": "International Organization for Standardization",
    "LSCE": "least-squares complex exponential",
    "LSCF": "least-squares complex frequency",
    "LSFD": "least-squares frequency domain",
    "LSRF": "least-squares rational fraction",
    "LTM": "loads transformation matrix",
    "MAC": "modal assurance criterion",
    "MIMO": "multiple input, multiple output",
    "MPC": "modal phase collinearity",
    "MPD": "mean phase deviation",
    "NRL": "Naval Research Laboratory, whose rule combines modes' peaks",
    "ODS": "operational deflection shape",
    "OMA": "operational modal analysis",
    "OTM": "output transformation matrix",
    "PA": "pseudo-acceleration",
    "PD": "proportional–derivative, a control loop",
    "PID": "proportional–integral–derivative, a control loop",
    "PSD": "power spectral density",
    "PV": "pseudo-velocity",
    "RK4": "the classical fourth-order Runge–Kutta method",
    "RMS": "root mean square",
    "SDOF": "single degree of freedom",
    "SEA": "statistical energy analysis",
    "SI": "the International System of Units",
    "SM": "separation margin",
    "SRS": "shock response spectrum",
    "SRSS": "square root of the sum of the squares",
    "SSI": "stochastic subspace identification",
    "SVD": "singular value decomposition",
    "TL": "transmission loss",
    "TMD": "tuned mass damper",
}

# Capitals in the notes that aren't abbreviations: products of matrices or symbols written in a line (Tᵀ KT, CM⁻¹K,
# EI, FL³/3EI, √(BT)), units (MN, GN) and a product's name.
NOT_ABBREVIATIONS = frozenset(
    {
        "AT", "AY", "BK", "BL", "BT", "CA", "CM", "CT", "DA", "EA", "EI", "FL", "GA", "GN", "HF", "KG", "KM", "KT",
        "KV", "MATLAB", "MN", "MT", "MV", "NS", "QG", "TG", "UR",
    }
)  # fmt: skip

CAPITALS = re.compile(r"\b[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*\b")


def plain_text(notes_html: str) -> str:
    """A notes file's prose: its equations, comments, citations' keys and tags taken out."""
    text = re.sub(r"<eq>.*?</eq>|<!--.*?-->|<cite>.*?</cite>|<reading>.*?</reading>", " ", notes_html, flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


def capitals(notes_html: str) -> set[str]:
    """The words in capitals a notes file's text uses (its inline maths too: AF = 1/2ζ), a plural's s dropped (FRFs
    is FRF). A product of two symbols is written with a space (A F), as its equation writes it."""
    text = plain_text(notes_html)
    words = set(CAPITALS.findall(text))
    words |= {w.removesuffix("s") for w in re.findall(r"\b[A-Z][A-Z0-9]*[A-Z]s\b", text)}
    return words


@cache
def notes_files() -> tuple[tuple[str, Path], ...]:
    """Each page's notes file, in the course's order."""
    from . import links

    course = Path(__file__).parent
    out = []
    for page in links.order():
        source = (course / f"{links.NOTES_MODULES[page]}.py").read_text(encoding="utf-8")
        name = re.search(r'load_notes\(\s*"(\w+)"', source)
        assert name, f"{page}'s notes module loads no notes"
        out.append((page, Path(str(links.THEORY)) / f"{name.group(1)}.html"))
    return tuple(out)


def first_pages() -> dict[str, str]:
    """Each abbreviation's first page in the course's order, from the notes."""
    first: dict[str, str] = {}
    for page, path in notes_files():
        for word in capitals(path.read_text(encoding="utf-8")) & set(ABBREVIATIONS):
            first.setdefault(word, page)
    return first


def abbreviations_html() -> str:
    """The glossary's table of abbreviations, in alphabetical order, each with the page that first uses it."""
    from . import links

    first = first_pages()
    rows = []
    for word, words in sorted(ABBREVIATIONS.items()):
        page = first.get(word)
        where = f'<a href="page:{page}">{links.PAGE_TITLES[page].removesuffix(" page")}</a>' if page else "–"
        rows.append(f"<tr><td>{word}</td><td>{words}</td><td>{where}</td></tr>")
    head = '<tr><th align="left">Abbreviation</th><th align="left">Stands for</th><th align="left">First on</th></tr>'
    return (
        '<h3><a name="abbreviations"></a>Abbreviations</h3><table cellspacing="0" cellpadding="3">'
        + head
        + "".join(rows)
        + "</table>"
    )
