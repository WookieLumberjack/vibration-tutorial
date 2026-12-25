//! Duffing & Mathieu's panels against the Python's (`tests/golden/duffing_views.json`; `tests/golden.py`'s
//! `duffing_views` says what it holds): the info line, harmonic balance's curves, the response, phase and chart views
//! and the readout along scripted live runs, the steady states and Floquet's chart.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::duffing::Sweep;
use vib_models::duffing_trials::{DuffingState, span};
use vib_models::duffing_views::{
    Response, chart, chart_view, info, phase_view, readout, response, response_view, section, steady_states,
};
use vib_models::live_duffing::{
    CAPACITY, Dwell, LiveDuffing, Mode, ORDERS, PumpPoint, backbone, harmonics, key, pump_point, steady,
};
use vib_models::plot::Curve;

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // a live run's thousands of exact steps
const MEASURED: f64 = 1e-6; // what's measured from a run: its cycles' sums, a fit

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "duffing_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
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

/// Each value within `rtol` of the largest finite one of `want`, NaN where it's NaN.
fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    let rtol = rtol.max(FIGURES);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if w.is_finite() {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        } else {
            assert!(g.is_nan() && w.is_nan() || g == w, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn every(v: &[f64], n: usize) -> Vec<f64> {
    v.iter().step_by(n).copied().collect()
}

fn curve(what: &str, c: &Curve, want: &Value, n: usize, rtol: f64) {
    assert_eq!(c.x.len() as f64, number(&want["n"]), "{what}: points");
    close(&format!("{what}.x"), &every(&c.x, n), &want["x"], rtol);
    close(&format!("{what}.y"), &every(&c.y, n), &want["y"], rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn check_response(what: &str, r: &Response, want: &Value, rtol: f64) {
    curve(&format!("{what}.stable"), &r.stable, &want["stable"], 7, rtol);
    curve(&format!("{what}.unstable"), &r.unstable, &want["unstable"], 7, rtol);
    curve(&format!("{what}.linear"), &r.linear, &want["linear"], 7, rtol);
    curve(&format!("{what}.backbone"), &r.backbone, &want["backbone"], 7, rtol);
    curve(&format!("{what}.jumps"), &r.jumps, &want["jumps"], 1, rtol);
    close(&format!("{what}.y_top"), &[r.y_top], &want["y_top"], rtol);
    let folds: Vec<f64> = r
        .curve
        .folds
        .iter()
        .flat_map(|f| [f.freq_hz, f.amplitude, f.lands_at])
        .collect();
    close(&format!("{what}.folds"), &folds, &want["folds"], rtol);
}

fn states() -> Vec<(&'static str, DuffingState)> {
    let d = DuffingState::default;
    vec![
        ("default", d()),
        (
            "softening",
            DuffingState {
                damping: 0.8,
                cubic: -2e4,
                force: 1.25,
                ..d()
            },
        ),
        (
            "free",
            DuffingState {
                mode: Mode::Free,
                ..d()
            },
        ),
        (
            "pump",
            DuffingState {
                mode: Mode::Pump,
                freq_hz: 6.366,
                ..d()
            },
        ),
        (
            "no spring",
            DuffingState {
                stiffness: 0.0,
                damping: 0.314,
                cubic: 39.5,
                force: 296.0,
                freq_hz: 1.0,
                ..d()
            },
        ),
        (
            "weak pump",
            DuffingState {
                mode: Mode::Pump,
                pump: 0.005,
                freq_hz: 6.366,
                ..d()
            },
        ),
    ]
}

fn state(name: &str) -> DuffingState {
    states().into_iter().find(|(n, _)| *n == name).unwrap().1
}

#[test]
fn info_and_harmonic_balance_match() {
    let want = fixture();
    for (name, s) in states() {
        text(&format!("info {name}"), &info(&s), &want["info"][name]);
    }
    let pump = state("pump");
    let linear_pump = DuffingState {
        cubic: 0.0,
        ..pump.clone()
    };
    for (name, osc, x, pumped) in [
        ("default", state("default").oscillator(), (2.0, 6.0), false),
        ("softening", state("softening").oscillator(), (1.5, 4.5), false),
        ("pump", pump.oscillator(), (5.0, 8.0), true),
        ("linear pump", linear_pump.oscillator(), (5.0, 8.0), true),
    ] {
        check_response(
            &format!("response {name}"),
            &response(&osc, x, pumped),
            &want["response"][name],
            1e-8,
        );
    }
    let s = &want["steady_states"];
    let (a, stable) = steady_states(&state("default"), 4.0);
    close("steady drive", &a, &s["drive"][0], 1e-8);
    assert_eq!(
        stable,
        s["drive"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect::<Vec<_>>()
    );
    let (a, stable) = steady_states(&state("pump"), 6.6);
    close("steady pump", &a, &s["pump"][0], 1e-8);
    assert_eq!(
        stable,
        s["pump"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn floquets_chart_matches() {
    let want = &fixture()["chart"];
    for z in [0.025, 0.1] {
        let c = chart(z);
        let w = &want[z.to_string().as_str()];
        // the Python's growth is (ratios, depths), raveled a ratio at a time
        close(
            &format!("chart {z}: growth"),
            &every(&c.growth.concat(), 17),
            &w["growth"],
            1e-8,
        );
        close(
            &format!("chart {z}: rect"),
            &[c.rect.0, c.rect.1, c.rect.2, c.rect.3],
            &w["rect"],
            FIGURES,
        );
        curve(&format!("chart {z}: tongue"), &c.tongue, &w["tongue"], 1, FIGURES);
    }
}

/// The Python's `points[-1] != p`: a dataclass's fields compared, its NaN rate the same object.
fn same(a: &PumpPoint, b: &PumpPoint) -> bool {
    a.ratio == b.ratio
        && a.depth == b.depth
        && a.grows == b.grows
        && (a.rate == b.rate || a.rate.is_nan() && b.rate.is_nan())
}

enum Op {
    Run(f64),
    Sweep(Sweep),
    Pluck(f64),
    Hold(f64),
    Mass(f64),
    Look(&'static str),
}

fn run(mut state: DuffingState, script: &[Op], want: &Value) {
    let mut live = LiveDuffing::new(state.params(), state.excitation(), CAPACITY);
    let mut dwell = Dwell::default();
    let mut points: Vec<PumpPoint> = vec![];
    let mut looks = want.as_array().unwrap().iter();
    for op in script {
        match op {
            Op::Run(seconds) => {
                for _ in 0..(seconds / 0.5).round() as usize {
                    live.advance(0.5);
                    if let Some(s) = steady(&live) {
                        dwell.land(s);
                    }
                    if let Some(p) = pump_point(&live)
                        && points.last().is_none_or(|q| !same(q, &p))
                    {
                        points.push(p);
                    }
                }
            }
            Op::Sweep(mode) => {
                let (lo, hi) = span(&state, None);
                live.sweep(*mode, lo, hi, 30.0);
            }
            Op::Pluck(x) => {
                live.hold(*x);
                live.let_go();
            }
            Op::Hold(x) => live.hold(*x),
            Op::Mass(m) => {
                state.mass = *m;
                live.set_params(state.params());
            }
            Op::Look(name) => {
                let w = looks.next().expect("a look the Python took");
                assert_eq!(w["op"].as_str().unwrap(), *name);
                close(&format!("{name}: t"), &[live.t()], &w["t"], FIGURES);
                let k = key(&live);
                let (current, earlier) = (dwell.current(&k), dwell.earlier(&k));
                let bone = backbone(&live);
                let rv = response_view(&state, &current, &earlier, &live.cycles, bone.as_ref(), live.freq_hz());
                let r = &w["response"];
                curve(&format!("{name}: points"), &rv.points, &r["points"], 1, MEASURED);
                curve(&format!("{name}: earlier"), &rv.earlier, &r["earlier"], 1, MEASURED);
                curve(&format!("{name}: up"), &rv.up, &r["up"], 7, MEASURED);
                curve(&format!("{name}: down"), &rv.down, &r["down"], 7, MEASURED);
                curve(&format!("{name}: bone"), &rv.bone, &r["bone"], 1, RUN);
                curve(&format!("{name}: now"), &rv.now, &r["now"], 1, MEASURED);
                match (&rv.theory, &r["theory"]) {
                    (None, Value::Null) => {}
                    (Some(t), wt) => check_response(&format!("{name}: theory"), t, wt, 1e-8),
                    (None, wt) => panic!("{name}: no theory, the Python's {wt}"),
                }
                close(
                    &format!("{name}: x_span"),
                    &[rv.x_span.0, rv.x_span.1],
                    &r["x_span"],
                    FIGURES,
                );
                close(
                    &format!("{name}: y_span"),
                    &[rv.y_span.0, rv.y_span.1],
                    &r["y_span"],
                    MEASURED,
                );
                text(&format!("{name}: y_label"), rv.y_label, &r["y_label"]);
                let legend: Vec<&str> = r["legend"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect();
                assert_eq!(rv.legend, legend, "{name}: legend");
                text(&format!("{name}: response note"), &rv.note, &r["note"]);
                let from = live.record.len().saturating_sub(400);
                let x = live.record.column(0, from);
                let v = live.record.column(1, from);
                let harm = harmonics(&live, &ORDERS);
                let sec = section(&live.cycles, live.changed_at);
                let pv = phase_view(&x, &v, &sec, harm.as_ref());
                let p = &w["phase"];
                curve(&format!("{name}: path"), &pv.path, &p["path"], 13, RUN);
                curve(&format!("{name}: section"), &pv.section, &p["section"], 1, MEASURED);
                text(&format!("{name}: phase note"), &pv.note, &p["note"]);
                let cv = chart_view(&state, &points, live.freq_hz());
                let c = &w["chart"];
                curve(&format!("{name}: grew"), &cv.grew, &c["grew"], 1, FIGURES);
                curve(&format!("{name}: stayed"), &cv.stayed, &c["stayed"], 1, FIGURES);
                curve(&format!("{name}: chart now"), &cv.now, &c["now"], 1, FIGURES);
                text(&format!("{name}: chart note"), &cv.note, &c["note"]);
                let last = current.last();
                let ro = readout(
                    &state,
                    live.t(),
                    live.freq_hz(),
                    live.sweeping(),
                    &live.cycles,
                    last,
                    live.escaped(),
                    live.held.is_some(),
                );
                text(&format!("{name}: readout"), &ro, &w["readout"]);
            }
        }
    }
    assert!(looks.next().is_none(), "every look taken");
}

#[test]
fn the_panels_follow_the_runs() {
    let want = fixture();
    let runs = &want["runs"];
    let theory = DuffingState {
        freq_hz: 4.0,
        theory: true,
        ..DuffingState::default()
    };
    run(
        theory,
        &[
            Op::Run(25.0),
            Op::Look("4 Hz"),
            Op::Mass(0.9),
            Op::Run(5.0),
            Op::Look("lighter"),
        ],
        &runs["held"],
    );
    run(
        DuffingState {
            theory: true,
            ..DuffingState::default()
        },
        &[
            Op::Sweep(Sweep::UpDown),
            Op::Run(40.0),
            Op::Look("up"),
            Op::Run(20.0),
            Op::Look("down"),
        ],
        &runs["swept"],
    );
    run(
        DuffingState {
            theory: true,
            ..state("free")
        },
        &[Op::Pluck(0.05), Op::Run(4.0), Op::Look("plucked")],
        &runs["free"],
    );
    run(
        DuffingState {
            theory: true,
            ..state("pump")
        },
        &[Op::Run(30.0), Op::Look("pumped")],
        &runs["pump"],
    );
    run(
        DuffingState {
            mode: Mode::Pump,
            cubic: 0.0,
            pump: 0.5,
            freq_hz: 6.37,
            ..DuffingState::default()
        },
        &[Op::Run(14.0), Op::Look("runaway")],
        &runs["runaway"],
    );
    run(
        DuffingState {
            mode: Mode::Free,
            cubic: -4e4,
            ..DuffingState::default()
        },
        &[Op::Pluck(0.102), Op::Run(2.0), Op::Look("over")],
        &runs["hilltop"],
    );
    run(
        DuffingState::default(),
        &[Op::Look("rest"), Op::Hold(0.01), Op::Look("held")],
        &runs["held hand"],
    );
    run(state("weak pump"), &[Op::Run(1.0), Op::Look("weak")], &runs["weak"]);
}
