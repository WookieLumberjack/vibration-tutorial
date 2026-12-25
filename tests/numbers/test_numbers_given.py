"""The numbers the notes quote as given, not worked out: a typical range from practice, a rule of thumb, a code's
requirement. Nothing recomputes them, so each is tied here with what it is and the little that can be checked: that
a range is in order, that it brackets what the page itself uses, that it sits where the theory says it must. A new
one belongs here only if nothing can work it out; anything a page computes is tied in its own module (see
`tests/test_tutorial_numbers.py`, which fails on a number in the notes no `quoted` call ties)."""

import inspect

from notes_quoting import quoted


def test_typical_damping_ratios():
    """The usual ζ of structures (typical values from practice, as every vibration text lists them): Background's
    0.5 % to 5 %, and Single oscillator's guide, 0.5–1 % welded steel, 2–5 % bolted or a building, 5–10 % rubber
    mounts, 20–40 % a car's suspension. In order, every one underdamped, and the page's own ζ (5 %) among them."""
    from vib_tutorial.core.sdof import Oscillator

    assert quoted("background", "0.5 %") < quoted("background", "5 %")
    guide = [
        quoted("sdof", "0.5"),
        quoted("sdof", "1 %"),
        quoted("sdof", "5 %"),
        quoted("sdof", "10 %"),
        quoted("sdof", "40 %"),
    ]
    assert guide == sorted(guide) and guide[-1] < 100
    assert guide[0] <= 100 * Oscillator().zeta <= guide[-1]


def test_cms_keeps_modes_past_the_band():
    """Substructuring's rule of thumb (common practice): keep fixed-interface modes up to 1.5–2 times
    the highest frequency of interest. Past 1, so the kept modes reach beyond the band."""
    assert 1 < quoted("cms_notes", "1.5") < 2


def test_a_good_coherence():
    """Modal test's rule of thumb: a coherence above about 0.9 near the resonances is a good measurement
    (Bendat and Piersol). A coherence is between 0 and 1, and one average always gives 1."""
    assert 0 < quoted("modal_test", "0.9") < 1


def test_a_plain_bearings_whirl_ratio():
    """Rotor stability: the oil's mean speed ratio λ is ½ in short-bearing theory and about 0.42 to 0.48 in real
    plain bearings (measured, as the bearing texts give it): just under the theory's ½."""
    assert quoted("stability", "0.42") < quoted("stability", "0.48") < quoted("stability", "0.5")


def test_the_seismic_codes_figures():
    """Shock and earthquakes, as EN 1998-1 and practice give them: a behavior factor q of about 1.5 for a frame not
    detailed for ductility (and 4 to 6 for a well-detailed one); records that scatter some 10 % about the spectrum;
    base-isolation bearings damped 10 to 30 %, which brackets the page's own bearings; modes enough for 90 % of the
    mass."""
    from vib_tutorial.core.seismic import on_bearings

    assert 1 < quoted("shock", "1.5") < 4
    low, high = quoted("shock", "10 %"), quoted("shock", "30 %")
    zeta = inspect.signature(on_bearings).parameters["zeta"].default
    assert low / 100 <= zeta <= high / 100
    assert quoted("shock", "90 %") < 100
