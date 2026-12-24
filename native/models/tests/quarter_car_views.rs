//! The Quarter-car page's panels against the Python's (`tests/golden/quarter_car_views.json`; `tests/golden.py`'s
//! `quarter_car_views` says what it holds): the car drawn, the free body, the trace, the readout, the PSDs, Trade-off
//! and Half car tabs, at rest, driving, changed as it drives and as the half car.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::free_body::Arrow;
use vib_models::live_car::{LiveCar, MAX_STEPS};
use vib_models::plot::Curve;
use vib_models::quarter_car_trials::{BODY, CarState, TRAVEL, TYRE, car, configure, live, road};
use vib_models::quarter_car_views::{
    CarPicture, car_picture, free_body, half_view, peak, psd_view, readout, sweep, trace, trade_view,
};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RTOL: f64 = 1e-8;

fn fixture(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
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

/// Each value within `rtol` of the largest of `want` (NaN where the Python's is NaN).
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
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(
        got,
        want.as_str().unwrap_or_else(|| panic!("{what}: not a text")),
        "{what}"
    );
}

fn every(v: &[f64], step: usize) -> Vec<f64> {
    v.iter().step_by(step).copied().collect()
}

fn curve(what: &str, c: &Curve, want: &Value, step: usize, rtol: f64) {
    close(&format!("{what} x"), &every(&c.x, step), &want[0], rtol);
    close(&format!("{what} y"), &every(&c.y, step), &want[1], rtol);
}

fn picture(what: &str, p: &CarPicture, want: &Value) {
    curve(&format!("{what}: road"), &p.road, &want["road"], 1, RTOL);
    curve(&format!("{what}: tyres"), &p.tyres, &want["tyres"], 1, RTOL);
    curve(&format!("{what}: springs"), &p.springs, &want["springs"], 1, RTOL);
    curve(&format!("{what}: dampers"), &p.dampers, &want["dampers"], 1, RTOL);
    close(&format!("{what}: wheels"), &p.wheels.concat(), &want["wheels"], RTOL);
    curve(&format!("{what}: body"), &p.body, &want["body"], 1, RTOL);
    curve(&format!("{what}: rest"), &p.rest, &want["rest"], 1, 0.0);
    for (i, (name, x, y)) in p.spots.iter().enumerate() {
        text(&format!("{what}: spot {i}"), name, &want["spots"][i][0]);
        close(
            &format!("{what}: spot {name}"),
            &[*x, *y],
            &[want["spots"][i][1].clone(), want["spots"][i][2].clone()].into(),
            RTOL,
        );
    }
    for (i, (name, v)) in p.values.iter().enumerate() {
        text(&format!("{what}: value {i}"), name, &want["values"][i][0]);
        text(&format!("{what}: value {name}"), v, &want["values"][i][1]);
    }
    close(
        &format!("{what}: x range"),
        &[p.x_range.0, p.x_range.1],
        &want["x_range"],
        0.0,
    );
}

fn arrow(what: &str, a: &Arrow, want: &Value) {
    text(&format!("{what}: name"), &a.name, &want[0]);
    close(&format!("{what} {}: value", a.name), &[a.value], &want[1], RTOL);
    text(&format!("{what} {}: label", a.name), &a.label, &want[2]);
    let at: Vec<f64> = a.at.map(|(x, y)| vec![x, y]).unwrap_or_default();
    close(&format!("{what} {}: at", a.name), &at, &want[3], 0.0);
    let way: Vec<f64> = a.direction.map(|(x, y)| vec![x, y]).unwrap_or_default();
    close(&format!("{what} {}: direction", a.name), &way, &want[4], 0.0);
}

fn body(what: &str, run: &LiveCar, want: &Value) {
    let fb = free_body(run, None);
    let arrows = want["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    for (a, w) in fb.arrows.iter().zip(arrows) {
        arrow(what, a, w);
    }
    arrow(what, &fb.net, &want["net"]);
    close(&format!("{what}: scale"), &[fb.scale], &want["scale"], RTOL);
    match &fb.outline {
        None => assert!(want["outline"].is_null(), "{what}: an outline"),
        Some(o) => {
            close(
                &format!("{what}: boxes"),
                &o.boxes.concat(),
                &want["outline"]["boxes"],
                0.0,
            );
            let pins: Vec<f64> = o.pins.iter().flat_map(|(x, y)| [*x, *y]).collect();
            close(&format!("{what}: pins"), &pins, &want["outline"]["pins"], 0.0);
        }
    }
}

fn traced(what: &str, run: &LiveCar, want: &Value) {
    let t = trace(run);
    assert_eq!(t.road.x.len() as f64, number(&want["n"]), "{what}: trace length");
    close(
        &format!("{what}: trace road"),
        &every(&t.road.y, 23),
        &want["road"],
        RTOL,
    );
    close(
        &format!("{what}: trace wheel"),
        &every(&t.wheel.y, 23),
        &want["wheel"],
        RTOL,
    );
    close(
        &format!("{what}: trace body"),
        &every(&t.body.y, 23),
        &want["body"],
        RTOL,
    );
    close(
        &format!("{what}: trace rear"),
        &every(&t.rear.y, 23),
        &want["rear"],
        RTOL,
    );
    close(&format!("{what}: span"), &[t.span.0, t.span.1], &want["span"], 1e-12);
    close(&format!("{what}: top"), &[t.top], &want["top"], RTOL);
    close(&format!("{what}: marks"), &t.marks, &want["marks"], 1e-12);
}

fn psd(what: &str, run: &LiveCar, channel: usize, theory: bool, want: &Value) {
    let v = psd_view(run, channel, theory).unwrap();
    curve(&format!("{what}: built"), &v.built, &want["built"], 5, 1e-6);
    curve(&format!("{what}: theory"), &v.theory, &want["theory"], 29, 1e-9);
    close(&format!("{what}: modes"), &v.modes, &want["modes"], 1e-10);
    text(&format!("{what}: title"), &v.title, &want["title"]);
    text(&format!("{what}: unit"), &v.unit, &want["unit"]);
    text(&format!("{what}: note"), &v.note, &want["note"]);
}

fn trade(what: &str, s: &CarState, run: &LiveCar, want: &Value) {
    let swept = sweep(&car(s), &road(s)).unwrap();
    let v = trade_view(s, run, &swept).unwrap();
    for (i, c) in v.curves.iter().enumerate() {
        curve(&format!("{what}: curve {i}"), c, &want["curves"][i], 5, 1e-10);
    }
    for (i, l) in v.labels.iter().enumerate() {
        text(&format!("{what}: label {i}"), l, &want["labels"][i]);
    }
    curve(&format!("{what}: now"), &v.now, &want["now"], 1, 1e-10);
    curve(&format!("{what}: drive"), &v.drive, &want["drive"], 1, RTOL);
    text(&format!("{what}: note"), &v.note, &want["note"]);
}

fn half(what: &str, s: &CarState, run: &LiveCar, want: &Value) {
    let v = half_view(s, run).unwrap();
    close(
        &format!("{what}: bounce"),
        &every(&v.bounce.y, 37),
        &want["bounce"],
        1e-12,
    );
    close(&format!("{what}: pitch"), &every(&v.pitch.y, 37), &want["pitch"], 1e-12);
    close(&format!("{what}: modes"), &v.modes, &want["modes"], 1e-10);
    close(&format!("{what}: ends"), &[v.ends.0, v.ends.1], &want["ends"], 1e-12);
    text(&format!("{what}: note"), &v.note, &want["note"]);
}

#[test]
fn the_panels_match_the_python() {
    let g = fixture("quarter_car_views.json");
    let s = CarState::default();
    let mut run = live(&s).unwrap();
    let w = &g["rest"];
    picture("rest", &car_picture(&run, 1.0, None), &w["picture"]);
    close("rest: peak", &[peak(&run, None)], &w["peak"], RTOL);
    body("rest", &run, &w["free_body"]);
    traced("rest", &run, &w["trace"]);
    text("rest: readout", &readout(&run), &w["readout"]);
    psd("rest", &run, BODY, true, &w["psd"]);

    for _ in 0..12 {
        run.advance(1.0, MAX_STEPS);
    }
    let w = &g["drive"];
    close("drive: peak", &[peak(&run, None)], &w["peak"], RTOL);
    picture("drive", &car_picture(&run, 2.0, None), &w["picture"]);
    let back = run.t - 0.5;
    picture("drive back", &car_picture(&run, 2.0, Some(back)), &w["back"]);
    close("drive: peak back", &[peak(&run, Some(back))], &w["peak_back"], RTOL);
    body("drive", &run, &w["free_body"]);
    traced("drive", &run, &w["trace"]);
    text("drive: readout", &readout(&run), &w["readout"]);
    for c in 0..3 {
        psd(&format!("drive psd {c}"), &run, c, c != TRAVEL, &w["psd"][c]);
    }
    trade("drive", &s, &run, &w["trade"]);

    let softer = CarState { damper: 830.0, ..s };
    configure(&mut run, &softer).unwrap();
    run.advance(1.0, MAX_STEPS);
    let w = &g["softer"];
    text("softer: readout", &readout(&run), &w["readout"]);
    body("softer", &run, &w["free_body"]);
    traced("softer", &run, &w["trace"]);

    let halved = CarState { half: true, ..softer };
    configure(&mut run, &halved).unwrap();
    for _ in 0..3 {
        run.advance(1.0, MAX_STEPS);
    }
    let w = &g["half"];
    picture("half", &car_picture(&run, 2.0, None), &w["picture"]);
    body("half", &run, &w["free_body"]);
    traced("half", &run, &w["trace"]);
    text("half: readout", &readout(&run), &w["readout"]);
    half("half", &halved, &run, &w["half"]);
    psd("half psd", &run, TYRE, true, &w["psd"]);
    trade("half", &halved, &run, &w["trade"]);

    let pitched = CarState {
        index: 0.8,
        ..CarState::default()
    };
    half("index", &pitched, &live(&pitched).unwrap(), &g["index"]);
}
