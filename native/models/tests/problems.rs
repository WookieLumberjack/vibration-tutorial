//! The Single oscillator's practice problems against the Python's (`tests/golden/sdof_problems.json`, made by
//! `tests/golden.py`): from the draws each seed made, every question's texts exactly, its numbers, its setup and
//! design as the trials the page loads, and how `check` marks each choice, a number right and out by each usual
//! slip, and a spec's setup and design.

use std::collections::{BTreeSet, VecDeque};
use std::path::PathBuf;

use serde_json::{Value, json};
use vib_models::live_mass::DriveKind;
use vib_models::practice::{Drawn, Question, Replay, Response, Verdict, check};
use vib_models::sdof::SdofTrial;
use vib_models::sdof_problems::PROBLEMS;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "sdof_problems.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn close(found: f64, want: &Value, what: &str) {
    let want = want.as_f64().unwrap_or_else(|| panic!("{what}: {want}"));
    assert!(
        (found - want).abs() <= 1e-6 * want.abs().max(1e-300),
        "{what}: {found} against the Python's {want}"
    );
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

fn draws(v: &Value) -> Replay {
    let draws = v
        .as_array()
        .unwrap()
        .iter()
        .map(|d| match d[0].as_str().unwrap() {
            "below" => Drawn::Below(d[1].as_u64().unwrap() as usize, d[2].as_u64().unwrap() as usize),
            "permutation" => Drawn::Permutation(
                d[2].as_array()
                    .unwrap()
                    .iter()
                    .map(|k| k.as_u64().unwrap() as usize)
                    .collect(),
            ),
            other => panic!("a draw not ported: {other}"),
        })
        .collect::<VecDeque<_>>();
    Replay { draws }
}

/// A trial as `core/plain.py` writes it, less its name, note and prediction.
fn plain(t: &SdofTrial) -> Value {
    json!({
        "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping,
        "model": format!("{:?}", t.model).to_uppercase(), "friction_mm": t.friction_mm, "relax": t.relax,
        "ghost": t.ghost, "x0_mm": t.x0_mm, "drive": t.drive,
        "kind": match t.kind { DriveKind::Force => 0, DriveKind::Unbalance => 1 },
        "amplitude": t.amplitude, "freq_hz": t.freq_hz, "tune": t.tune, "sweep": t.sweep,
        "sweep_from": t.sweep_from, "sweep_to": t.sweep_to, "sweep_points": t.sweep_points,
        "damping_only": t.damping_only, "tab": t.tab,
    })
}

fn same_trial(found: Option<&SdofTrial>, want: &Value, what: &str) {
    let Some(t) = found else {
        assert!(want.is_null(), "{what}: none, the Python has one");
        return;
    };
    for (k, v) in plain(t).as_object().unwrap() {
        match v {
            Value::Number(n) if !want[k].is_boolean() => close(n.as_f64().unwrap(), &want[k], &format!("{what}.{k}")),
            _ => assert_eq!(v, &want[k], "{what}.{k}"),
        }
    }
}

fn same_verdict(found: &Verdict, want: &Value, what: &str) {
    assert_eq!(found.right, want["right"].as_bool().unwrap(), "{what}: right");
    assert_eq!(found.message, want["message"].as_str().unwrap(), "{what}: message");
    assert_eq!(found.details, want["details"].as_str().unwrap(), "{what}: details");
}

fn same_question(q: &Question<SdofTrial>, want: &Value, what: &str) {
    assert_eq!(q.prompt, want["prompt"].as_str().unwrap(), "{what}: prompt");
    assert_eq!(q.solution, want["solution"].as_str().unwrap(), "{what}: solution");
    assert_eq!(q.unit, want["unit"].as_str().unwrap(), "{what}: unit");
    assert_eq!(q.choices, strings(&want["choices"]), "{what}: choices");
    assert_eq!(q.why, strings(&want["why"]), "{what}: why");
    assert_eq!(q.predict, want["predict"].as_bool().unwrap(), "{what}: predict");
    if q.answer == 0.0 {
        assert_eq!(want["answer"].as_f64(), Some(0.0), "{what}: answer");
    } else {
        close(q.answer, &want["answer"], &format!("{what}: answer"));
    }
    close(q.tolerance, &want["tolerance"], &format!("{what}: tolerance"));
    same_trial(q.setup.as_ref(), &want["setup"], &format!("{what}: setup"));
    same_trial(q.design.as_ref(), &want["design"], &format!("{what}: design"));
}

#[test]
fn every_problem_asks_and_marks_as_the_pythons_does() {
    let cases = fixture()["cases"].as_object().unwrap().clone();
    let keys: BTreeSet<&str> = PROBLEMS.iter().map(|p| p.key).collect();
    assert_eq!(
        keys,
        cases.keys().map(String::as_str).collect(),
        "the problems are the Python's"
    );
    for problem in &PROBLEMS {
        for (seed, want) in cases[problem.key]["outputs"].as_array().unwrap().iter().enumerate() {
            let what = format!("{} (seed {seed})", problem.key);
            let mut replay = draws(&want["draws"]);
            let q = problem.ask(&mut replay);
            assert!(replay.draws.is_empty(), "{what}: drew less than the Python");
            same_question(&q, want, &what);
            if q.is_spec() {
                for which in ["setup", "design"] {
                    let state = if which == "setup" { &q.setup } else { &q.design };
                    let found = check(&q, Response::State(state.as_ref().unwrap()));
                    same_verdict(&found, &want["goal"][which], &format!("{what}: goal on its {which}"));
                }
            } else {
                for pair in want["checks"].as_array().unwrap() {
                    let response = match &pair[0] {
                        Value::String(s) => Response::Text(s),
                        n => Response::Choice(n.as_u64().unwrap() as usize),
                    };
                    let found = check(&q, response);
                    same_verdict(&found, &pair[1], &format!("{what}: marking {}", pair[0]));
                }
            }
        }
    }
}

#[test]
fn every_problem_holds_over_50_seeds_of_the_apps_own_draws() {
    // As `tests/test_practice.py`: a number's answer finite and not zero, a choice's every wrong one with its why,
    // and a spec's setup failing it and its design meeting it.
    for problem in &PROBLEMS {
        for seed in 0..50 {
            let what = format!("{} (seed {seed})", problem.key);
            let q = problem.ask(&mut vib_models::practice::Rng::new(seed));
            if q.is_spec() {
                assert!(
                    !check(&q, Response::State(q.setup.as_ref().unwrap())).right,
                    "{what}: the setup meets it"
                );
                assert!(
                    check(&q, Response::State(q.design.as_ref().unwrap())).right,
                    "{what}: the design fails it"
                );
            } else if q.is_choice() {
                let right = q.answer as usize;
                assert!(
                    q.why.iter().enumerate().all(|(i, w)| (i == right) == w.is_empty()),
                    "{what}: why"
                );
                assert!(check(&q, Response::Choice(right)).right, "{what}");
            } else {
                assert!(q.answer.is_finite() && q.answer != 0.0, "{what}: {}", q.answer);
                assert!(check(&q, Response::Text(&format!("{}", q.answer))).right, "{what}");
            }
        }
    }
}
