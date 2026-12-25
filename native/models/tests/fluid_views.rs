//! The Fluid–structure page's panels against the Python's (`tests/golden/fluid_views.json`; `tests/golden.py`'s
//! `fluid_views` says what it holds): the texts on seven states, and scripted live runs with points landed as the
//! page lands them, at each the three tabs' views and the readout.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::added_mass::AIR;
use vib_models::fluid_trials::{FluidState, Lander};
use vib_models::fluid_views::{added_view, damper_span, damper_view, info, readout, slosh_view, strip_label};
use vib_models::live_fluid::{CAPACITY, Hold, Kind, LiveFluid, Mode, key};
use vib_models::plot::Curve;

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-6; // a point measured on a run of thousands of exact steps

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "fluid_views.json",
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

fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    assert_eq!(got.len(), want.len(), "{what}: length ({got:?} against {want:?})");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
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

fn states() -> Vec<(&'static str, FluidState)> {
    let d = FluidState::default;
    vec![
        ("default", d()),
        ("air", FluidState { fluid: AIR, ..d() }),
        (
            "pipe",
            FluidState {
                walled: true,
                ratio: 1.05,
                ..d()
            },
        ),
        (
            "other fluid",
            FluidState {
                fluid: 850.0,
                walled: true,
                ratio: 1.5,
                ..d()
            },
        ),
        (
            "held",
            FluidState {
                body: Kind::TankHeld,
                ..d()
            },
        ),
        (
            "empty",
            FluidState {
                body: Kind::TankHeld,
                depth: 0.0,
                ..d()
            },
        ),
        (
            "on",
            FluidState {
                body: Kind::TankOn,
                mode: Mode::Drive,
                ..d()
            },
        ),
    ]
}

#[test]
fn the_texts() {
    let g = fixture();
    for (name, s) in states() {
        text(&format!("{name}: info"), &info(&s), &g["info"][name]);
        text(
            &format!("{name}: strip label"),
            strip_label(&s),
            &g["strip_label"][name],
        );
    }
    let on = &states()[6].1;
    let spans = [
        damper_span(on, &[]),
        damper_span(
            &FluidState {
                freq_hz: 0.2,
                ..on.clone()
            },
            &[],
        ),
        damper_span(
            &FluidState {
                freq_hz: 0.9,
                ..on.clone()
            },
            &[],
        ),
    ];
    let got: Vec<f64> = spans.iter().flat_map(|(a, b)| [*a, *b]).collect();
    close("span", &got, &g["span"], FIGURES);
}

enum Op {
    Run(f64),
    Pluck(f64),
    Tap(f64),
    Hold(f64),
    State(fn(&mut FluidState)),
    Look(&'static str),
}

fn run(name: &str, mut state: FluidState, script: &[Op]) {
    let g = fixture();
    let want = g["runs"][name].as_array().unwrap();
    let mut looks = want.iter();
    let mut live = LiveFluid::new(state.params(), state.excitation(), CAPACITY);
    let mut lander = Lander::new(0.5);
    for op in script {
        match op {
            Op::Run(s) => {
                for _ in 0..(s / 0.25).round() as usize {
                    live.advance(0.25);
                    lander.measure(&live);
                }
            }
            Op::Pluck(x) => {
                live.hold(Hold::Body, *x);
                live.let_go();
            }
            Op::Tap(x) => {
                live.hold(Hold::Surface, *x);
                live.let_go();
            }
            Op::Hold(x) => live.hold(Hold::Body, *x),
            Op::State(f) => {
                f(&mut state);
                live.set_params(state.params());
                live.set_excitation(state.excitation());
            }
            Op::Look(op) => {
                let w = looks.next().unwrap_or_else(|| panic!("{name}: no look {op}"));
                assert_eq!(w["op"].as_str().unwrap(), *op, "{name}: the script");
                let what = |s: &str| format!("{name}, {op}: {s}");
                close(&what("t"), &[live.t], &w["t"], FIGURES);
                let l = &lander.landed;
                let av = added_view(&state, &l.added);
                let a = &w["added"];
                curve(&what("coefficient"), Some(&av.coefficient), &a["coefficient"], 1, RUN);
                curve(&what("ratio"), Some(&av.ratio), &a["ratio"], 1, RUN);
                curve(&what("ratio other"), Some(&av.ratio_other), &a["ratio_other"], 1, RUN);
                curve(&what("fritz"), av.fritz.as_ref(), &a["fritz"], 9, FIGURES);
                curve(&what("open line"), av.open_line.as_ref(), &a["open_line"], 1, FIGURES);
                curve(
                    &what("ratio curve"),
                    av.ratio_curve.as_ref(),
                    &a["ratio_curve"],
                    9,
                    FIGURES,
                );
                close(
                    &what("now"),
                    &[av.gap_now, av.density_now],
                    &Value::from(vec![a["gap_now"].clone(), a["density_now"].clone()]),
                    FIGURES,
                );
                text(&what("added note"), &av.note, &a["note"]);
                let sv = slosh_view(&state, &l.slosh);
                let s = &w["slosh"];
                curve(&what("slosh points"), Some(&sv.points), &s["points"], 1, RUN);
                curve(&what("slosh other"), Some(&sv.other), &s["other"], 1, RUN);
                curve(&what("exact"), sv.exact.as_ref(), &s["exact"], 9, FIGURES);
                curve(&what("shallow"), sv.shallow.as_ref(), &s["shallow"], 9, FIGURES);
                curve(&what("deep"), sv.deep.as_ref(), &s["deep"], 1, FIGURES);
                close(&what("depth now"), &[sv.depth_now], &s["depth_now"], FIGURES);
                text(&what("slosh note"), &sv.note, &s["note"]);
                let dv = damper_view(&state, &l.dwell, &key(&live));
                let d = &w["damper"];
                curve(&what("dwell points"), Some(&dv.points), &d["points"], 1, RUN);
                curve(&what("dwell earlier"), Some(&dv.earlier), &d["earlier"], 1, RUN);
                curve(&what("with tank"), dv.with_tank.as_ref(), &d["with_tank"], 13, FIGURES);
                curve(&what("bare"), dv.bare.as_ref(), &d["bare"], 13, FIGURES);
                curve(&what("hartog"), dv.hartog.as_ref(), &d["hartog"], 1, FIGURES);
                close(&what("freq now"), &[dv.freq_now], &d["freq_now"], FIGURES);
                close(&what("x span"), &[dv.x_span.0, dv.x_span.1], &d["x_span"], FIGURES);
                let legend: Vec<&str> = d["legend"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect();
                assert_eq!(dv.legend, legend, "{}", what("legend"));
                text(&what("damper note"), &dv.note, &d["note"]);
                let (k, p) = live.stored();
                let got = readout(&state, live.t, live.held.is_some(), k + p > 1e-12, lander.fresh(&live));
                text(&what("readout"), &got, &w["readout"]);
            }
        }
    }
    assert!(looks.next().is_none(), "{name}: every look checked");
}

#[test]
fn the_cylinder_plucked_in_water_a_pipe_and_air() {
    let theory = FluidState {
        theory: true,
        ..FluidState::default()
    };
    run(
        "cylinder",
        theory,
        &[
            Op::Look("rest"),
            Op::Pluck(0.02),
            Op::Run(3.0),
            Op::Look("in water"),
            Op::State(|s| {
                s.walled = true;
                s.ratio = 1.5;
            }),
            Op::Run(4.0),
            Op::Look("in a pipe"),
            Op::State(|s| {
                s.walled = false;
                s.fluid = AIR;
                s.density = 500.0;
            }),
            Op::Run(3.0),
            Op::Look("light, in air"),
            Op::Hold(0.01),
            Op::Look("held"),
        ],
    );
}

#[test]
fn the_held_tank_tapped_drained_and_shortened() {
    run(
        "tank held",
        FluidState {
            body: Kind::TankHeld,
            theory: true,
            ..FluidState::default()
        },
        &[
            Op::Look("rest"),
            Op::Tap(0.02),
            Op::Run(12.0),
            Op::Look("sloshing"),
            Op::State(|s| s.depth = 0.1),
            Op::Run(2.0),
            Op::Look("draining"),
            Op::Tap(0.01),
            Op::Run(30.0),
            Op::Look("shallow"),
            Op::State(|s| s.length = 1.0),
            Op::Tap(0.01),
            Op::Run(12.0),
            Op::Look("shorter"),
            Op::State(|s| s.depth = 0.0),
            Op::Look("empty"),
        ],
    );
}

#[test]
fn the_tank_on_its_structure_dwelling() {
    run(
        "tank on",
        FluidState {
            body: Kind::TankOn,
            mode: Mode::Drive,
            theory: true,
            ..FluidState::default()
        },
        &[
            Op::Look("rest"),
            Op::Run(240.0),
            Op::Look("0.5 Hz"),
            Op::State(|s| s.freq_hz = 0.45),
            Op::Run(2.0),
            Op::Look("settling"),
            Op::Run(238.0),
            Op::Look("0.45 Hz"),
            Op::State(|s| s.structure_mass = 25.0),
            Op::Run(2.0),
            Op::Look("heavier"),
            Op::State(|s| s.mode = Mode::Free),
            Op::Pluck(0.05),
            Op::Run(2.0),
            Op::Look("free"),
        ],
    );
}
