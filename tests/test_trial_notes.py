"""A trial's result waits until the reader has watched (#950 B8, C-8): `<then>` in its note splits what the trial
sets up from what it shows, and the app holds the second part back (`trials.rs`), the served notes fold it under
*What happens*. A trial with a prediction is asked first, so its note may stay whole."""

from vib_tutorial.course import links

# Things to try that set the reader a task and give no result away: nothing to hold back
TASKS = {
    ("rotor_page", "Balance it by hand"),
    ("rotor_page", "Two planes"),
    ("rotor_measurements_page", "A slow run"),
    ("rotor_measurements_page", "A narrow tracking filter"),
    ("rotor_measurements_page", "Vertical and horizontal probes"),
    ("rotor_measurements_page", "The pedestal moves too"),
    ("rotor_measurements_page", "Runout"),
}
# The Simulation page's trials are rewritten in its rebuild (#950 B8)
UNMARKED_PAGES = {"sim_page"}


def pages() -> list[str]:
    return [attr for _, group in links.COURSE for attr, *_ in group]


def test_a_trial_without_a_prediction_holds_its_result_back():
    unmarked = [
        (attr, t.name)
        for attr in pages()
        if attr not in UNMARKED_PAGES
        for t in links.trials_of(attr)
        if t.predict is None and "<then>" not in t.note and (attr, t.name) not in TASKS
    ]
    assert unmarked == [], "mark where each one's result starts with <then>"


def test_then_splits_a_note_once_with_words_either_side():
    for attr in pages():
        for t in links.trials_of(attr):
            if "<then>" in t.note:
                assert t.note.count("<then>") == 1, (attr, t.name)
                setup, result = t.note.split("<then>")
                assert setup.strip() and result.strip(), (attr, t.name)
            if (attr, t.name) in TASKS:
                assert "<then>" not in t.note and t.predict is None, (attr, t.name)
