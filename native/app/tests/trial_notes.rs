//! A trial's result held back until the reader has watched (#950 B8, C-8): `<then>` splits its note, and
//! `TrialBox::watch` lets the second part go on a pause, after `RESULT_AFTER_S` of running (or of looking, on a page
//! with no run), or on *What happens*; a prediction just answered shows the note whole.

use vib_app::trials::{Ask, RESULT_AFTER_S, Run, TrialBox, split};

fn box_of(notes: &[&str], asks: Vec<Option<Ask>>) -> TrialBox {
    let names = (0..notes.len()).map(|i| format!("t{i}")).collect();
    TrialBox::new(names, notes.iter().map(|n| n.to_string()).collect(), asks)
}

fn shown(b: &TrialBox) -> String {
    b.note().to_string()
}

#[test]
fn a_note_splits_at_then() {
    assert_eq!(split("Set up. <then>It rings."), ("Set up.", "It rings."));
    assert_eq!(split("Whole."), ("Whole.", ""));
}

#[test]
fn a_picked_trials_result_waits_for_the_run_then_shows() {
    let mut b = box_of(&["Set up. <then>It rings."], vec![None]);
    assert!(matches!(b.pick(0), Some(Run::Trial(0))));
    assert_eq!((shown(&b).as_str(), b.held()), ("Set up.", "It rings."));
    // not running: the clock waits
    assert_eq!(b.watch(true, false, 0.0), None);
    assert_eq!(b.held(), "It rings.");
    // running: it goes after RESULT_AFTER_S, the shell told how long to wait
    let wait = b.watch(true, true, 1.0).expect("a wait");
    assert!((wait - RESULT_AFTER_S).abs() < 1e-9);
    b.watch(true, true, 1.0 + RESULT_AFTER_S - 0.5);
    assert_eq!(b.held(), "It rings.");
    b.watch(true, true, 1.0 + RESULT_AFTER_S);
    assert_eq!((shown(&b).as_str(), b.held()), ("Set up. It rings.", ""));
}

#[test]
fn pausing_the_run_shows_the_result() {
    let mut b = box_of(&["Set up. <then>It rings."], vec![None]);
    b.pick(0);
    b.watch(true, true, 0.0);
    b.watch(true, true, 0.5);
    b.watch(true, false, 0.6);
    assert_eq!(shown(&b), "Set up. It rings.");
}

#[test]
fn with_no_run_the_result_shows_after_a_look() {
    let mut b = box_of(&["Set up. <then>It bends."], vec![None]);
    b.pick(0);
    b.watch(false, false, 10.0);
    assert_eq!(b.held(), "It bends.");
    b.watch(false, false, 10.0 + RESULT_AFTER_S);
    assert_eq!(shown(&b), "Set up. It bends.");
}

#[test]
fn what_happens_shows_it_at_once_and_a_note_without_then_shows_whole() {
    let mut b = box_of(&["Set up. <then>It rings.", "Whole."], vec![None, None]);
    b.pick(0);
    b.reveal();
    assert_eq!(shown(&b), "Set up. It rings.");
    b.pick(1);
    assert_eq!((shown(&b).as_str(), b.held()), ("Whole.", ""));
}

#[test]
fn an_answered_prediction_shows_the_note_whole() {
    let ask = Ask::Choices {
        prompt: "Which?".into(),
        choices: vec!["a".into(), "b".into()],
        answer: 0,
        why: vec![String::new(), "No.".into()],
        order: vec![0, 1],
    };
    let mut b = box_of(&["Set up. <then>It rings."], vec![Some(ask)]);
    b.played = true;
    assert!(b.pick(0).is_none(), "asked first");
    b.answer(1);
    assert_eq!((shown(&b).as_str(), b.held()), ("Set up. It rings.", ""));
    // Just run it gave no answer: held, as any pick
    let mut b2 = box_of(&["Set up. <then>It rings."], vec![b.asks[0].clone()]);
    b2.played = true;
    b2.pick(0);
    b2.skip();
    assert_eq!(b2.held(), "It rings.");
}
