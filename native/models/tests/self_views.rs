//! Self-excited vibration's panels against the Python's (`tests/golden/self_views.json`; `tests/golden.py`'s
//! `self_views` says what it holds): the texts on six states, and scripted live runs with points landed as the page
//! lands them, at each the three tabs' views and the readout.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_self::{Body, CAPACITY, LiveSelf, REST, col};
use vib_models::plot::Curve;
use vib_models::self_trials::{Lander, SelfState, TAB_AMPLITUDE};
use vib_models::self_views::{
    PHASE_PERIODS, amplitude_view, info, last_cycle, onset_view, phase_view, readout, speed_label, strip_label,
};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-6; // a point measured on a run of thousands of steps

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "self_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let v: Value = serde_json::from_str(&text).unwrap();
    v["cases"].clone()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => vec![],
        _ => vec![number(v)],
    }
}

fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    assert_eq!(got.len(), want.len(), "{what}: length ({got:?} against {want:?})");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let same = (g.is_nan() && w.is_nan()) || (g - w).abs() <= rtol * scale;
        assert!(same, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn every(v: &[f64], n: usize) -> Vec<f64> {
    v.iter().step_by(n).copied().collect()
}

fn curve(what: &str, got: Option<&Curve>, want: &Value, n: usize, rtol: f64) {
    match (got, want) {
        (None, Value::Null) => {}
        (Some(c), w) if !w.is_null() => {
            close(&format!("{what} x"), &every(&c.x, n), &w["x"], rtol);
            close(&format!("{what} y"), &every(&c.y, n), &w["y"], rtol);
        }
        (got, want) => panic!("{what}: {got:?}, the Python's {want}"),
    }
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn curves(what: &str, got: &[Curve], want: &Value, n: usize, rtol: f64) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: how many");
    for (i, (c, w)) in got.iter().zip(want).enumerate() {
        curve(&format!("{what} {i}"), Some(c), w, n, rtol);
    }
}

fn states() -> Vec<(&'static str, SelfState)> {
    let d = SelfState::default;
    vec![
        ("belt", d()),
        (
            "slow belt",
            SelfState {
                speed: Some(0.02),
                static_mu: 0.5,
                kinetic: 0.2,
                ..d()
            },
        ),
        (
            "gallop",
            SelfState {
                body: Body::Gallop,
                side: 0.2,
                mass: Some(8.0),
                ..d()
            },
        ),
        ("viv", SelfState { body: Body::Viv, ..d() }),
        (
            "light viv",
            SelfState {
                body: Body::Viv,
                mass: Some(4.0),
                stiffness: Some(235.42),
                damping: Some(0.3747),
                diameter: 0.08,
                ..d()
            },
        ),
        (
            "wing",
            SelfState {
                body: Body::Wing,
                x_cg: 0.1,
                ..d()
            },
        ),
    ]
}

#[test]
fn the_texts() {
    let g = &fixture()["texts"]["outputs"];
    for (name, s) in states() {
        let w = &g[name];
        text(&format!("{name}: info"), &info(&s), &w[0]);
        text(&format!("{name}: strip label"), strip_label(&s), &w[1]);
        text(&format!("{name}: speed label"), speed_label(&s), &w[2]);
    }
}

enum Op {
    Run(f64),
    Tap(f64),
    State(fn(&mut SelfState)),
    Look(&'static str),
}

fn run(name: &str, mut state: SelfState, script: &[Op]) {
    let g = fixture();
    let want = g[name]["outputs"].as_array().unwrap();
    let mut looks = want.iter();
    let mut live = LiveSelf::new(state.params(), CAPACITY);
    let mut lander = Lander::default();
    for op in script {
        match op {
            Op::Run(s) => {
                for _ in 0..(s / 0.1).round() as usize {
                    live.advance(0.1);
                    lander.measure(&live);
                }
            }
            Op::Tap(x) => {
                let rest = live.params.rest();
                live.hold(rest + x);
                live.let_go();
                lander.tapped(&live);
            }
            Op::State(f) => {
                f(&mut state);
                live.set_params(state.params());
            }
            Op::Look(op) => {
                let w = looks.next().unwrap_or_else(|| panic!("{name}: no look {op}"));
                assert_eq!(w["op"].as_str().unwrap(), *op, "{name}: the script");
                let what = |s: &str| format!("{name}, {op}: {s}");
                close(&what("t"), &[live.t], &w["t"], FIGURES);
                let l = &lander.landed.points;
                let ov = onset_view(&state, &l.onsets, None);
                let o = &w["onset"];
                curve(&what("zeta"), Some(&ov.zeta), &o["zeta"], 1, RUN);
                curve(
                    &what("zeta earlier"),
                    Some(&ov.zeta_earlier),
                    &o["zeta_earlier"],
                    1,
                    RUN,
                );
                curve(&what("freq"), Some(&ov.freq), &o["freq"], 1, RUN);
                curve(
                    &what("freq earlier"),
                    Some(&ov.freq_earlier),
                    &o["freq_earlier"],
                    1,
                    RUN,
                );
                curves(&what("zeta theory"), &ov.zeta_theory, &o["zeta_theory"], 7, FIGURES);
                curves(&what("freq theory"), &ov.freq_theory, &o["freq_theory"], 7, FIGURES);
                close(&what("speed now"), &[ov.speed_now], &o["speed_now"], FIGURES);
                close(&what("x span"), &[ov.x_span.0, ov.x_span.1], &o["x_span"], RUN);
                close(
                    &what("zeta span"),
                    &[ov.zeta_span.0, ov.zeta_span.1],
                    &o["zeta_span"],
                    RUN,
                );
                close(
                    &what("freq span"),
                    &[ov.freq_span.0, ov.freq_span.1],
                    &o["freq_span"],
                    RUN,
                );
                text(&what("onset note"), &ov.note, &o["note"]);
                let av = amplitude_view(&state, &l.amplitudes, None);
                let a = &w["amplitude"];
                curve(&what("amplitude"), Some(&av.amplitude), &a["amplitude"], 1, RUN);
                curve(
                    &what("amplitude earlier"),
                    Some(&av.amplitude_earlier),
                    &a["amplitude_earlier"],
                    1,
                    RUN,
                );
                curve(&what("ratio"), Some(&av.ratio), &a["ratio"], 1, RUN);
                curve(
                    &what("ratio earlier"),
                    Some(&av.ratio_earlier),
                    &a["ratio_earlier"],
                    1,
                    RUN,
                );
                curves(&what("stable"), &av.stable, &a["stable"], 7, FIGURES);
                curves(&what("unstable"), &av.unstable, &a["unstable"], 7, FIGURES);
                close(&what("onset"), &[av.onset], &a["onset"], FIGURES);
                curve(&what("strouhal"), av.strouhal.as_ref(), &a["strouhal"], 1, FIGURES);
                close(&what("x now"), &[av.speed_now], &a["speed_now"], FIGURES);
                close(&what("x span"), &[av.x_span.0, av.x_span.1], &a["x_span"], RUN);
                close(&what("y span"), &[av.y_span.0, av.y_span.1], &a["y_span"], RUN);
                close(
                    &what("ratio span"),
                    &[av.ratio_span.0, av.ratio_span.1],
                    &a["ratio_span"],
                    RUN,
                );
                text(&what("amplitude note"), &av.note, &a["note"]);
                let p = live.params;
                let rows: Vec<&[f64; 15]> = live.record.rows.iter().skip(live.since_change()).collect();
                let ts: Vec<f64> = live.record.t.iter().skip(live.since_change()).copied().collect();
                let from = live.t - PHASE_PERIODS / p.natural_hz();
                let kept: Vec<(f64, &[f64; 15])> = ts.into_iter().zip(rows).filter(|(t, _)| *t >= from).collect();
                let column = |c: &str| kept.iter().map(|(_, r)| r[col(c)]).collect::<Vec<f64>>();
                let x: Vec<f64> = column("x").iter().map(|x| x - p.rest()).collect();
                let v = column("v");
                let cycle = last_cycle(&v, &column("fed"), &column("dissipated"));
                let ph = &w["phase"];
                match cycle {
                    Some((fed, lost)) => close(&what("cycle"), &[fed, lost], &ph["cycle"], RUN),
                    None => assert!(ph["cycle"].is_null(), "{}", what("cycle")),
                }
                let pv = phase_view(&state, x, v, cycle);
                assert_eq!(
                    pv.path.x.len() as u64,
                    ph["points"].as_u64().unwrap(),
                    "{}",
                    what("path")
                );
                curve(&what("path"), Some(&pv.path), &ph["path"], 10, RUN);
                curve(&what("belt"), pv.belt.as_ref(), &ph["belt"], 1, RUN);
                text(&what("phase note"), &pv.note, &ph["note"]);
                let recent = live
                    .record
                    .t
                    .iter()
                    .zip(&live.record.rows)
                    .filter(|(t, _)| **t >= live.t - 4.0)
                    .fold(0.0f64, |m, (_, r)| m.max((r[col("x")] - p.rest()).abs()));
                let moving = recent > REST * p.scale();
                assert_eq!(moving, w["moving"].as_bool().unwrap(), "{}", what("moving"));
                let got = readout(
                    &state,
                    live.t,
                    live.held.is_some(),
                    moving,
                    live.stuck,
                    lander.fresh(&live),
                );
                text(&what("readout"), &got, &w["readout"]);
            }
        }
    }
    assert!(looks.next().is_none(), "{name}: every look checked");
}

#[test]
fn the_belt_into_stick_slip_faster_and_heavier() {
    run(
        "belt",
        SelfState::default(),
        &[
            Op::Tap(0.00002),
            Op::Run(25.0),
            Op::Look("stick-slip"),
            Op::State(|s| s.speed = Some(0.3)),
            Op::Run(12.0),
            Op::Look("faster"),
            Op::State(|s| s.theory = true),
            Op::Look("theory"),
            Op::State(|s| {
                s.mass = Some(2.0);
                s.speed = Some(0.1);
            }),
            Op::Tap(0.00002),
            Op::Run(6.0),
            Op::Look("heavier"),
        ],
    );
}

#[test]
fn the_section_below_and_above_its_onset() {
    run(
        "gallop",
        SelfState {
            body: Body::Gallop,
            speed: Some(3.0),
            ..SelfState::default()
        },
        &[
            Op::Tap(0.004),
            Op::Run(8.0),
            Op::Look("below onset"),
            Op::State(|s| {
                s.speed = Some(6.0);
                s.theory = true;
                s.tab = TAB_AMPLITUDE;
            }),
            Op::Tap(0.004),
            Op::Run(160.0),
            Op::Look("galloping"),
        ],
    );
}

#[test]
fn the_cylinder_locked_in_then_past_it() {
    run(
        "viv",
        SelfState {
            body: Body::Viv,
            tab: TAB_AMPLITUDE,
            ..SelfState::default()
        },
        &[
            Op::Run(30.0),
            Op::Look("locked in"),
            Op::State(|s| {
                s.speed = Some(0.45);
                s.theory = true;
            }),
            Op::Run(30.0),
            Op::Look("faster"),
        ],
    );
}

#[test]
fn the_wing_below_and_past_flutter() {
    run(
        "wing",
        SelfState {
            body: Body::Wing,
            speed: Some(18.0),
            ..SelfState::default()
        },
        &[
            Op::Tap(0.003),
            Op::Run(4.0),
            Op::Look("18 m/s"),
            Op::State(|s| {
                s.speed = Some(25.0);
                s.theory = true;
            }),
            Op::Tap(0.003),
            Op::Run(15.0),
            Op::Look("25 m/s"),
        ],
    );
}
