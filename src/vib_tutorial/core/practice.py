"""Practice problems: questions made afresh from a seed, answered from the same models the pages draw.

A `Problem` belongs to a page and makes a `Question` from a random generator, so each attempt has new numbers.
Its answer is worked out by the page's own `core` function from the numbers as the question prints them, so the
key can't drift from what the page shows. A question is either a number, typed in its `unit` and right within a
relative `tolerance`, or a choice among `choices` (each wrong one with its reason in `why`, said when it's
picked: what the slip behind it overlooks). A *prediction* is a choice whose `setup` (the page's settings
that show the answer, as its trials take them) is held back until it's answered: predict, then run it. A *spec*
has a `goal` instead: the reader tunes the page's own controls until its settings (the page's `practice_state`,
its trial's fields) meet every `Requirement`, and `design` is settings that do.

A trial on a page may carry a `Prediction`: one question the Things to try box asks before it sets the trial
up (predict first, then see), whose explanation is the trial's own note, shown once it runs.

`check` marks an answer and, when a number is wrong, says if it's off by one of the usual slips (2π: rad/s for
Hz; 1000: a unit's prefix; 2: amplitude for peak to peak). No Qt here: the Practice window shows them.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

TOLERANCE = 0.02  # a number's relative tolerance, unless the question sets its own
SLIPS = (  # (factor, what it suggests) for a number that's out by a factor, either way
    (2.0 * math.pi, "a factor of 2π: rad/s where the question wants Hz, or the other way?"),
    (1000.0, "a factor of 1000: check the unit's prefix (mm against m, g against kg)."),
    (2.0, "a factor of 2: an amplitude against a peak to peak, or a missing 2 in 2ζ?"),
    (math.sqrt(2.0), "a factor of √2: the half-power points are where |H| falls to 1/√2 of the peak."),
)
SLIP_BAND = 0.03  # how close the ratio has to come to a slip's factor for the hint
KEEP = 0.005  # how near a spec's given number has to stay to what it says (the page's boxes round)


@dataclass(frozen=True)
class Requirement:
    """One condition of a spec: what's wanted, what the page has now, and whether that meets it (rich text).
    `given`: a number the spec gives, to be left as it is (`kept`), which a list may leave out while it's met."""

    wanted: str
    now: str
    met: bool
    given: bool = False


@dataclass(frozen=True)
class Question:
    """One problem's question, with its numbers filled in.

    `answer` is the number (in `unit`) or the index into `choices` (unused by a spec). `setup` is the page's
    settings that show the situation (keyword arguments for its trials), or None; with `predict` it's offered
    only once answered. A spec's `goal` takes the page's settings (its trial) and says what they meet; its
    `setup` is where the tuning starts and `design` settings that meet it.
    """

    prompt: str  # rich text
    answer: float | int
    solution: str  # rich text: the working
    unit: str = ""
    choices: tuple[str, ...] = ()
    tolerance: float = TOLERANCE
    setup: dict | None = None
    predict: bool = False
    goal: Callable[[Any], tuple[Requirement, ...]] | None = field(default=None, compare=False, repr=False)
    design: dict | None = None
    why: tuple[str, ...] = ()  # a choice's: why each is wrong (rich text), in `choices`' order; the right one's ""

    def __post_init__(self) -> None:
        if not self.choices:  # a plain float, whatever NumPy type the key was worked out in
            object.__setattr__(self, "answer", float(self.answer))
        if self.why and len(self.why) != len(self.choices):
            raise ValueError(f"{len(self.why)} reasons for {len(self.choices)} choices")

    @property
    def is_choice(self) -> bool:
        return bool(self.choices)

    @property
    def is_spec(self) -> bool:
        return self.goal is not None


@dataclass(frozen=True)
class Prediction:
    """A trial's question, asked before it runs: `choices` as written, `answer` the right one's index. The trial's
    note, shown as it runs, is the explanation; `why` says, for each wrong choice, why it's wrong (in `choices`'
    order, the right one's ""), shown when it's picked, as a Practice problem's are.

    They show in `shown_order()`: shuffled, as the right one was most often written last (#409 C-7), but the same
    each time the trial is picked. An `ordered` scale (shorter, the same, longer; 1 s, 2 s, 6 s) stays a scale:
    shown as written or reversed."""

    prompt: str  # rich text
    choices: tuple[str, ...]
    answer: int
    ordered: bool = False
    why: tuple[str, ...] = ()  # rich text

    def shown_order(self) -> tuple[int, ...]:
        """The choices' indices in the order they show, seeded by the prompt: a re-pick, or another window, shows
        the same order."""
        rng = np.random.default_rng(zlib.crc32(self.prompt.encode("utf-8")))
        n = len(self.choices)
        if self.ordered:
            return tuple(range(n))[:: -1 if rng.random() < 0.5 else 1]
        return tuple(int(k) for k in rng.permutation(n))

    def __post_init__(self) -> None:
        if not 0 <= self.answer < len(self.choices):
            raise ValueError(f"answer {self.answer} isn't one of {len(self.choices)} choices")
        if self.why and (len(self.why) != len(self.choices) or self.why[self.answer]):
            raise ValueError(f"{len(self.why)} reasons for {len(self.choices)} choices, the right one's not empty")


@dataclass(frozen=True)
class Placement:
    """A trial's question answered on a plot (#409 I-6): the reader drags a line on the page's `plot` (the page's
    attribute) to where they think `answer` will be, on its `axis` ("y": a level, a horizontal line; "x": a time
    or a frequency, a vertical one), within `span` (data units, the axis's range while they guess). Then the trial
    runs and the guess stays on the plot beside the result. A guess within `tolerance` (relative) is right; `low`
    and `high` say why one too low or too high is off, as a choice's `why` does. `scale` and `unit` print a value
    (data × scale, in unit: 0.025 m as 25 mm)."""

    prompt: str  # rich text
    plot: str
    answer: float
    span: tuple[float, float]
    low: str  # rich text
    high: str
    axis: str = "y"
    log: bool = False
    tolerance: float = 0.25
    scale: float = 1.0
    unit: str = ""

    def __post_init__(self) -> None:
        lo, hi = self.span
        if self.axis not in ("x", "y") or not lo < self.answer < hi or not (self.low and self.high):
            raise ValueError(f"{self.prompt!r}: the answer inside the span, an x or y axis, and both reasons")

    def shown(self, value: float) -> str:
        """`value` (data units) as the verdict prints it."""
        return f"{number(value * self.scale)} {self.unit}".strip()

    def start(self) -> float:
        """Where the line starts: the span's middle (on a log axis, its geometric middle)."""
        lo, hi = self.span
        return math.sqrt(lo * hi) if self.log else (lo + hi) / 2

    def judge(self, guess: float) -> tuple[bool, str]:
        """Whether `guess` is right, and the verdict (rich text)."""
        said = f"You placed it at {self.shown(guess)}; it's {self.shown(self.answer)}."
        if is_close(guess, self.answer, self.tolerance):
            return True, f"<b>✓ Close:</b> {said} Here it is:"
        return False, f"<b>✗ Not quite:</b> {said} {self.low if guess < self.answer else self.high} Here it is:"


@dataclass(frozen=True)
class Problem:
    """A kind of question on a page: `make(rng)` gives a fresh one. `key` is stable (progress is kept by it).
    `figure`: a figure of the page's notes (`fig:…`) that shows the situation, drawn above the question."""

    key: str
    title: str
    page: str  # the page's attribute, as in links.COURSE
    hint: str  # rich text; `page:` links to the notes that explain it
    make: Callable[[np.random.Generator], Question] = field(repr=False)
    figure: str = ""

    def question(self, seed: int | None = None) -> Question:
        """A fresh question; a choice's options are shuffled (`make` may list the right one anywhere)."""
        return self.ask(np.random.default_rng(seed))

    def ask(self, rng: np.random.Generator) -> Question:
        """`question`, drawing from `rng` (`tests/golden.py` records the draws, which the egui port replays)."""
        q = self.make(rng)
        if not q.is_choice:
            return q
        order = rng.permutation(len(q.choices))
        return replace(
            q,
            choices=tuple(q.choices[i] for i in order),
            answer=int(np.flatnonzero(order == q.answer)[0]),
            why=tuple(q.why[i] for i in order) if q.why else (),
        )


@dataclass(frozen=True)
class Verdict:
    right: bool
    message: str  # rich text
    details: str = ""  # rich text: a spec's requirements, each met or not; why a wrong choice is wrong


def parse_number(text: str) -> float | None:
    """A typed number: a comma for the decimal point, a Unicode minus and ×10^ are taken too. None if not one."""
    s = text.strip().replace("−", "-").replace(",", ".").replace(" ", "")
    s = s.replace("×10^", "e").replace("x10^", "e").replace("*10^", "e")
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def is_close(value: float, answer: float, tolerance: float) -> bool:
    return abs(value - answer) <= tolerance * abs(answer)


def check(question: Question, response: Any) -> Verdict:
    """Mark `response`: the typed text for a number, the choice's index for a choice, the page's settings for a
    spec."""
    if question.goal is not None:
        found = question.goal(response)
        missed = sum(not r.met for r in found)
        rows = "".join(
            f"<tr><td>{'✓' if r.met else '✗'}&nbsp;</td><td>{r.wanted}</td><td>&nbsp;&nbsp;now {r.now}</td></tr>"
            for r in found
        )
        message = "It meets the spec." if not missed else f"Not yet: {missed} of {len(found)} not met."
        return Verdict(not missed, message, f"<table>{rows}</table>")
    if question.is_choice:
        picked = int(response)
        right = picked == question.answer
        if right:
            return Verdict(True, "Right.")
        why = question.why[picked] if question.why else ""
        return Verdict(False, "Not that one.", f"<p>{why}</p>" if why else "")
    value = parse_number(str(response))
    if value is None:
        return Verdict(False, "That isn't a number.")
    if is_close(value, question.answer, question.tolerance):
        return Verdict(True, f"Right: {number(question.answer)} {question.unit}".strip() + ".")
    message = "Not quite."
    if value != 0 and question.answer != 0:
        ratio = abs(value / question.answer)
        for factor, slip in SLIPS:
            if any(abs(ratio * f - 1.0) < SLIP_BAND for f in (factor, 1.0 / factor)):
                message = f"Not quite: you're out by {slip}"
                break
        else:
            if value * question.answer < 0 and is_close(-value, question.answer, question.tolerance):
                message = "Not quite: check the sign."
    return Verdict(False, message)


def _with_unit(value: float, unit: str, digits: int = 3) -> str:
    return f"{number(value, digits)} {unit}".strip()


def at_most(what: str, value: float, limit: float, unit: str = "") -> Requirement:
    """`what` (now `value`) no more than `limit`, both in `unit`."""
    return Requirement(f"{what} ≤ {_with_unit(limit, unit)}", _with_unit(value, unit), value <= limit)


def at_least(what: str, value: float, limit: float, unit: str = "") -> Requirement:
    return Requirement(f"{what} ≥ {_with_unit(limit, unit)}", _with_unit(value, unit), value >= limit)


def kept(what: str, value: float, given: float, unit: str = "") -> Requirement:
    """A number the spec gives, left as it is (within `KEEP`)."""
    return Requirement(
        f"{what} kept at {_with_unit(given, unit, 4)}",
        _with_unit(value, unit, 4),
        is_close(value, given, KEEP),
        given=True,
    )


def number(value: float, digits: int = 3) -> str:
    """`value` to `digits` significant figures, as a question prints it (no exponent between 10⁻³ and 10⁶)."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    exponent = math.floor(math.log10(abs(value)))
    if -3 <= exponent < 6:
        decimals = max(digits - 1 - exponent, 0)
        return f"{rounded(value, digits):.{decimals}f}"
    mantissa = f"{value / 10**exponent:.{digits - 1}f}"
    return f"{mantissa}×10<sup>{exponent}</sup>"


def rounded(value: float, digits: int = 3) -> float:
    """`value` as `number` prints it, so an answer worked from the printed numbers matches what the reader has."""
    if value == 0 or not math.isfinite(value):
        return value
    return float(round(float(value), digits - 1 - math.floor(math.log10(abs(value)))))  # a plain float


def pick(rng: np.random.Generator, values) -> float:
    """One of `values`, at random (a plain float, not a NumPy scalar)."""
    return float(values[int(rng.integers(len(values)))])
