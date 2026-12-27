"""Practice problems: marking, and every problem's own answer over many seeds (the egui app's Practice window is
`native/app/tests/practice.rs`)."""

import math
import re

import pytest

from vib_tutorial.core.practice import Placement, Prediction, Question, check, number, parse_number, rounded
from vib_tutorial.course import links
from vib_tutorial.course.links import COURSE


def problems(name: str) -> tuple:
    """Page `name`'s practice problems, from its course module."""
    return getattr(links.page_module(name), "PROBLEMS", ())


def pages() -> tuple[str, ...]:
    """The pages that have problems, in the course's order."""
    return tuple(name for _, group in COURSE for name, _, _ in group if problems(name))


SEEDS = range(50)
ALL = [p for page in pages() for p in problems(page)]


# ------------------------------------------------------------------ marking
def test_parse_number():
    assert parse_number(" 2.5 ") == 2.5
    assert parse_number("2,5") == 2.5
    assert parse_number("−3") == -3.0
    assert parse_number("1.2×10^-3") == pytest.approx(1.2e-3)
    assert parse_number("4e2") == 400.0
    assert parse_number("abc") is None and parse_number("inf") is None


def test_check_a_number_and_its_slips():
    q = Question("f?", 3.183, "", unit="Hz")
    assert check(q, "3.18").right and check(q, "3.2").right  # within 2 %
    assert not check(q, "3.3").right
    assert "2π" in check(q, str(3.183 * 2 * math.pi)).message  # rad/s for Hz
    assert "1000" in check(q, "3183").message
    assert "factor of 2" in check(q, str(3.183 / 2)).message
    assert "sign" in check(q, "-3.18").message
    assert check(q, "x").message == "That isn't a number."


def test_number_prints_as_rounded_keeps():
    for value in (0.012345, 3.14159, 62.66, 1234.5, 2.5e-5, 4.2e7):
        assert float(re.sub(r"×10<sup>(-?\d+)</sup>", r"e\1", number(value))) == rounded(value)


# ------------------------------------------------------------------ the problems
def test_the_pages_with_problems_are_listed():
    found = problems
    course = [name for _, group in COURSE for name, _, _ in group]
    assert list(pages()) == [name for name in course if found(name)] and "sim_page" in pages()
    keys = [(p.page, p.key) for p in ALL]
    assert len(keys) == len(set(keys))
    assert all(p.page in pages() for p in ALL)


def _state(page: str, setup: dict):
    """What the page's `practice_state` would give once set up as `setup` says: its trial (or, where its trials
    aren't a class, its setup class) with those fields."""

    if page == "sim_page":
        from vib_tutorial.course.sim_trials import SimTrial

        return SimTrial("", "", **setup)
    from vib_tutorial.course.links import page_module

    module = page_module(page)
    setup_class = getattr(module, "PRACTICE_SETUP", None)  # where the trials aren't a class to set up
    return setup_class(**setup) if setup_class else type(module.TRIALS[0])("", "", **setup)


@pytest.mark.parametrize("problem", ALL, ids=lambda p: f"{p.page}/{p.key}")
def test_every_question_marks_its_own_answer(problem):
    for seed in SEEDS:
        q = problem.question(seed)
        assert q.prompt and q.solution
        assert problem.question(seed) == q  # the seed sets the numbers
        if q.is_spec:
            assert q.setup is not None and q.design is not None and not q.is_choice
            # The design meets the spec and the start doesn't (the page's own round trip is checked below).
            assert check(q, _state(problem.page, q.design)).right
            start = check(q, _state(problem.page, q.setup))
            assert not start.right and "✗" in start.details
        elif q.is_choice:
            assert 0 <= q.answer < len(q.choices) and len(set(q.choices)) == len(q.choices)
            assert check(q, q.answer).right
            assert not any(check(q, i).right for i in range(len(q.choices)) if i != q.answer)
            # A reason for each wrong choice, said when it's picked (#316 B14).
            assert q.why, "a choice says why each wrong one is wrong (Question.why)"
            assert q.why[q.answer] == "" and all(q.why[i] for i in range(len(q.choices)) if i != q.answer)
            assert all(q.why[i] in check(q, i).details for i in range(len(q.choices)) if i != q.answer)
        else:
            assert math.isfinite(q.answer) and q.answer > 0
            assert check(q, repr(q.answer)).right and check(q, number(q.answer)).right
            assert not check(q, repr(q.answer * (1 + 2 * q.tolerance))).right
        assert not q.predict or (q.is_choice and q.setup is not None)


def test_check_a_spec():
    from vib_tutorial.core.practice import Requirement, at_least, at_most, kept

    q = Question("Tune it.", 0, "", goal=lambda x: (at_most("x", x, 2.0, "mm"), kept("y", 5.0, 5.01, "kg")))
    assert q.is_spec and not q.is_choice
    v = check(q, 1.5)
    assert v.right and v.message == "It meets the spec." and v.details.count("✓") == 2
    v = check(q, 2.5)
    assert not v.right and "1 of 2" in v.message and "x ≤ 2.00 mm" in v.details and "now 2.50 mm" in v.details
    assert not kept("y", 5.0, 5.1).met and at_least("z", 3.0, 2.0).met
    assert isinstance(at_most("x", 1, 2), Requirement)


def test_a_wrong_choice_says_why_and_the_reasons_shuffle_with_the_choices():
    q = Question("Which?", 1, "", choices=("a", "b", "c"), why=("not a", "", "not c"))
    v = check(q, 2)
    assert not v.right and v.message == "Not that one." and "not c" in v.details
    assert check(q, 1).right and check(Question("Which?", 0, "", choices=("a", "b")), 1).details == ""
    with pytest.raises(ValueError):
        Question("Which?", 0, "", choices=("a", "b"), why=("",))
    from vib_tutorial.core.practice import Problem

    shuffled = Problem("k", "t", "sdof_page", "", lambda rng: q)
    for seed in range(10):
        s = shuffled.question(seed)
        assert s.why[s.choices.index("a")] == "not a" and s.why[s.answer] == ""


def test_every_problems_figure_is_drawn():
    from vib_tutorial.course import figures

    with_figure = [p for p in ALL if p.figure]
    assert len(with_figure) >= 4
    for p in with_figure:
        assert figures.build(p.figure) is not None, (p.page, p.key, p.figure)


def test_choices_are_shuffled():
    for problem in ALL:
        if problem.question(0).is_choice:
            assert len({problem.question(seed).answer for seed in SEEDS}) > 1, problem.key


def test_the_short_cuts_the_solutions_offer_pass():
    """The log decrement's δ/2π and the half-power Δf/2f_n, worked from the printed numbers, are marked right."""
    sdof = links.page_module("sdof_page")
    by_key = {p.key: p for p in sdof.PROBLEMS}
    for seed in SEEDS:
        q = by_key["log-decrement"].question(seed)
        x0, xn = (float(v) for v in re.findall(r"([\d.]+) mm", q.prompt))
        n = int(re.search(r"peak (\d+) cycles", q.prompt).group(1)) if "cycles" in q.prompt else 1
        assert check(q, str(math.log(x0 / xn) / n / (2 * math.pi))).right

        q = by_key["half-power"].question(seed)
        lo, hi = (float(v) for v in re.findall(r"([\d.]+) Hz", q.prompt))
        assert check(q, str((hi - lo) / (hi + lo))).right


def test_the_isolation_numbers_follow_the_rule_of_thumb():
    """15.76/√δ (δ in mm), as the solutions write it, is marked right."""
    isolation = links.page_module("isolation_page")
    problem = next(p for p in isolation.PROBLEMS if p.key == "mount-frequency")
    for seed in SEEDS:
        q = problem.question(seed)
        sag = float(re.search(r"sags ([\d.]+) mm", q.prompt).group(1))
        assert check(q, str(15.76 / math.sqrt(sag))).right


def test_hints_link_to_sections_that_exist():
    from test_links import notes

    html = notes()
    for problem in ALL:
        found = re.findall(r'href="page:([a-z_]+)#([^"]+)"', problem.hint)
        assert found, problem.key
        for page, anchor in found:
            assert f'<a name="{anchor}">' in html[page], f"{problem.key} links to {page}#{anchor}"


# ------------------------------------------------------------------ the trials' predictions
def _trial_predictions():
    """Every trial's Prediction in the course, once each."""
    from vib_tutorial.course import links, sim_trials

    found = {}
    for attr in links.order():
        trials = sim_trials.TRIALS if attr == "sim_page" else getattr(links.page_module(attr), "TRIALS", ())
        for t in trials:
            p = getattr(t, "predict", None)
            if isinstance(p, Prediction):  # a Placement is guessed on a plot, not chosen
                found[p.prompt] = p
    return list(found.values())


def test_every_page_meets_the_practice_floors():
    """Every page has at least 6 problems and 2 trials that ask for a prediction (#689 item 18)."""
    from vib_tutorial.course import links, sim_trials

    short = {}
    for attr in links.order():
        trials = sim_trials.TRIALS if attr == "sim_page" else getattr(links.page_module(attr), "TRIALS", ())
        guesses = sum(isinstance(getattr(t, "predict", None), Prediction | Placement) for t in trials)
        if len(problems(attr)) < 6 or guesses < 2:
            short[attr] = (len(problems(attr)), guesses)
    assert not short, f"(problems, predictions) below 6 and 2: {short}"


def test_the_right_prediction_isnt_where_the_buttons_give_it_away():
    """The trials' choices are shuffled as they show (#409 C-7: the right one was written last in 98 of 157), the
    same each time, and an ordered scale only reversed or not."""
    predictions = _trial_predictions()
    assert len(predictions) >= 139  # 2026-12-06: the Frame builder's trials cut to 8 (three predictions went)
    shown = [p.shown_order() for p in predictions]
    for p, order in zip(predictions, shown):
        assert sorted(order) == list(range(len(p.choices))) and order == p.shown_order()  # the same each time
        if p.ordered:
            assert order in (tuple(range(len(order))), tuple(reversed(range(len(order))))), p.prompt
    at = [order.index(p.answer) for p, order in zip(predictions, shown)]
    last = sum(a == len(o) - 1 for a, o in zip(at, shown)) / len(at)
    first = sum(a == 0 for a in at) / len(at)
    assert last < 0.4 and first < 0.4 and 1 - last - first > 0.25, (first, last)
    assert sum(p.ordered for p in predictions) >= 20  # the scales are marked


def test_every_wrong_prediction_says_why():
    """A trial's Prediction gives a reason for each wrong choice, shown when it's picked (#409 I-7), as a Practice
    choice does; the right one's is empty."""
    from vib_tutorial.course import links, sim_trials

    missing = []
    for _, members in links.COURSE:
        for attr, _, _ in members:
            trials = sim_trials.TRIALS if attr == "sim_page" else getattr(links.page_module(attr), "TRIALS", ())
            for t in trials:
                p = getattr(t, "predict", None)
                if p is None or isinstance(p, Placement):  # a Placement has its own low and high reasons
                    continue
                if p.why:
                    assert len(p.why) == len(p.choices) and not p.why[p.answer], t.name
                    assert all(w for k, w in enumerate(p.why) if k != p.answer), t.name
                else:
                    missing.append(f"{attr}: {t.name}")
    assert not missing, missing
    with pytest.raises(ValueError):
        Prediction("?", ("a", "b"), 0, why=("right", "wrong"))  # the right one has no reason
    with pytest.raises(ValueError):
        Prediction("?", ("a", "b"), 0, why=("",))


def test_a_placement_is_judged_by_where_the_guess_lands():
    """A Placement (#409 I-6) is right within its tolerance, and a guess too low or too high gets its reason."""
    p = Placement(
        "How far?", plot="x_plot", answer=0.025, span=(0.0, 0.05), low="LOW", high="HIGH", scale=1e3, unit="mm"
    )
    assert p.start() == 0.025 and p.shown(0.0123) == "12.3 mm"
    right, said = p.judge(0.027)
    assert right and "27.0 mm" in said and "25.0 mm" in said
    assert p.judge(0.01) == (False, p.judge(0.01)[1]) and "LOW" in p.judge(0.01)[1]
    assert "HIGH" in p.judge(0.04)[1]
    assert Placement("?", "p", 1.0, (0.1, 10.0), "l", "h", log=True).start() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        Placement("?", "p", 2.0, (0.0, 1.0), "l", "h")  # the answer off the span
    with pytest.raises(ValueError):
        Placement("?", "p", 0.5, (0.0, 1.0), "", "h")  # a reason missing


def test_the_placements_answers_are_the_pages_numbers():
    """Each trial asked as a Placement has the answer its page works out (and its notes quote)."""
    forcing, isolation, pendulum, sdof = (
        links.page_module(f"{name}_page") for name in ("forcing", "isolation", "pendulum", "sdof")
    )

    def placement(trials, start: str) -> Placement:
        p = next(t.predict for t in trials if isinstance(t.predict, Placement) and t.predict.prompt.startswith(start))
        assert isinstance(p, Placement)
        return p

    assert placement(sdof.TRIALS, "1 N on").answer == pytest.approx((1.0 / 400.0) / (2 * 0.05))
    zeta = 0.05
    step = 2.5e-3 * (1 + math.exp(-zeta * math.pi / math.sqrt(1 - zeta**2)))
    assert placement(forcing.TRIALS, "1 N pushed").answer == pytest.approx(step, rel=2e-3)
    from vib_tutorial.core.pendulum import Pendulum, period

    quarter = period(Pendulum(length=0.25), math.radians(10))  # its swings' periods, as they land
    assert placement(pendulum.TRIALS, "The same bob").answer == pytest.approx(quarter, abs=5e-4)
    r = 25.0 / (math.sqrt(9.81 / 0.3e-3) / (2 * math.pi))  # 1500 rpm on mounts sagging 0.3 mm
    t = math.sqrt(1 + (2 * zeta * r) ** 2) / math.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2)
    assert placement(isolation.TRIALS, "The same machine").answer == pytest.approx(t, rel=0.01)
