//! Fatigue's state and panels against the Python's (`tests/golden/fatigue_views.json`; `tests/golden.py`'s
//! `fatigue_views` says what it holds): the bracket drawn now and back, the free body, the trace, the readout, the
//! Rainflow, Ranges and Damage tabs, at rest, running, and changed as it runs; the lives as printed and Dirlik's.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::fatigue_trials::{FatigueState, configure, dirlik_hours, live};
use vib_models::fatigue_views::{
    Joined, chain_drawing, damage_view, free_body, life, modes, picture_at, rainflow_view, ranges_view, readout, trace,
};
use vib_models::live_fatigue::LiveFatigue;
use vib_models::live_random::MAX_STEPS;
use vib_models::plot::Curve;
use vib_models::random_views::ChainDrawing;

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // a run of thousands of exact steps, against NumPy's matrix exponential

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

/// Each value within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    let rtol = rtol.max(FIGURES);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn line(what: &str, c: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}: x"), &c.x, &want[0], rtol);
    close(&format!("{what}: y"), &c.y, &want[1], rtol);
}

fn every(v: &[f64], n: usize) -> Vec<f64> {
    v.iter().step_by(n).copied().collect()
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn drawing(what: &str, d: &ChainDrawing, want: &Value) {
    close(&format!("{what}: x"), &d.x, &want["x"], RUN);
    close(
        &format!("{what}: the rest"),
        &[d.ground, d.peak, d.force, d.force_scale],
        &Value::Array(vec![
            want["ground"].clone(),
            want["peak"].clone(),
            want["force"].clone(),
            want["scale"].clone(),
        ]),
        RUN,
    );
    assert_eq!(
        d.target.map_or(-1.0, |t| t as f64),
        number(&want["target"]),
        "{what}: target"
    );
}

fn joined(c: &[Joined]) -> Vec<f64> {
    c.iter().flat_map(|(a, b, x, y)| [*a, *b, *x, *y]).collect()
}

fn panels(what: &str, run: &LiveFatigue, want: &Value) {
    close(&format!("{what}: t"), &[run.t()], &want["t"], 0.0);
    close(&format!("{what}: modes"), &modes(run), &want["modes"], 0.0);
    drawing(&format!("{what}: drawing"), &chain_drawing(run), &want["drawing"]);
    let fb = free_body(run, None);
    let arrows = want["free_body"]["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len());
    for (a, w) in fb.arrows.iter().zip(arrows) {
        assert_eq!(
            (a.name.as_str(), a.symbol.as_str(), a.role.as_str()),
            (w[0].as_str().unwrap(), w[1].as_str().unwrap(), w[3].as_str().unwrap())
        );
        close(&format!("{what}: {}", a.name), &[a.value], &w[2], RUN);
    }
    close(&format!("{what}: net"), &[fb.net.value], &want["free_body"]["net"], RUN);
    close(&format!("{what}: scale"), &[fb.scale], &want["free_body"]["scale"], RUN);
    let tv = trace(run);
    let tw = &want["trace"];
    assert_eq!(tv.stress.x.len() as f64, number(&tw["size"]), "{what}: trace's size");
    close(
        &format!("{what}: trace's t"),
        &every(&tv.stress.x, 11),
        &tw["stress"][0],
        0.0,
    );
    close(
        &format!("{what}: trace's stress"),
        &every(&tv.stress.y, 11),
        &tw["stress"][1],
        RUN,
    );
    close(
        &format!("{what}: trace's σ, span"),
        &[tv.sigma, tv.span.0, tv.span.1],
        &Value::Array(vec![tw["sigma"].clone(), tw["span"][0].clone(), tw["span"][1].clone()]),
        1e-8,
    );
    close(&format!("{what}: marks"), &tv.marks, &tw["marks"], 0.0);
    text(&format!("{what}: readout"), &readout(run), &want["readout"]);
    let rv = rainflow_view(run);
    let rw = &want["rainflow"];
    line(&format!("{what}: reversals"), &rv.reversals, &rw["reversals"], RUN);
    line(&format!("{what}: open"), &rv.open, &rw["open"], RUN);
    close(&format!("{what}: full"), &joined(&rv.full), &rw["full"], RUN);
    close(&format!("{what}: half"), &joined(&rv.half), &rw["half"], RUN);
    close(
        &format!("{what}: rainflow's span"),
        &[rv.span.0, rv.span.1],
        &rw["span"],
        0.0,
    );
    text(&format!("{what}: rainflow's note"), &rv.note, &rw["note"]);
    let gv = ranges_view(run);
    let gw = &want["ranges"];
    for (name, c) in [
        ("counted", &gv.counted),
        ("rayleigh", &gv.rayleigh),
        ("dirlik", &gv.dirlik),
        ("counted_damage", &gv.counted_damage),
        ("rayleigh_damage", &gv.rayleigh_damage),
        ("dirlik_damage", &gv.dirlik_damage),
    ] {
        if name.starts_with("counted") {
            // a step curve: the densities' last 0 is the Rust's, as `random_views`' are
            assert_eq!(c.y.last(), Some(&0.0), "{what}: {name}'s last 0");
            close(&format!("{what}: {name}: x"), &c.x, &gw[name][0], 1e-8);
            close(&format!("{what}: {name}: y"), &c.y[..c.y.len() - 1], &gw[name][1], 1e-8);
            continue;
        }
        line(&format!("{what}: {name}"), c, &gw[name], 1e-8);
    }
    text(&format!("{what}: ranges' note"), &gv.note, &gw["note"]);
    let dv = damage_view(run);
    let dw = &want["damage"];
    for (name, c) in [
        ("sn", &dv.sn),
        ("reference", &dv.reference),
        ("dirlik", &dv.dirlik),
        ("narrow", &dv.narrow),
    ] {
        line(&format!("{what}: {name}"), c, &dw[name], 1e-8);
    }
    assert_eq!(
        dv.spectrum.x.len() as f64,
        number(&dw["spectrum_size"]),
        "{what}: spectrum's size"
    );
    close(
        &format!("{what}: spectrum's x"),
        &every(&dv.spectrum.x, 7),
        &dw["spectrum"][0],
        0.0,
    );
    close(
        &format!("{what}: spectrum's y"),
        &every(&dv.spectrum.y, 7),
        &dw["spectrum"][1],
        RUN,
    );
    close(
        &format!("{what}: counted's t"),
        &every(&dv.counted.x, 3),
        &dw["counted"][0],
        0.0,
    );
    close(
        &format!("{what}: counted's damage"),
        &every(&dv.counted.y, 3),
        &dw["counted"][1],
        RUN,
    );
    text(&format!("{what}: damage's note"), &dv.note, &dw["note"]);
}

#[test]
fn the_panels_are_the_pythons() {
    let g = fixture("fatigue_views.json");
    let s = FatigueState::default();
    let mut run = live(&s).unwrap();
    panels("rest", &run, &g["rest"]);
    for _ in 0..4 {
        run.advance(1.0, MAX_STEPS);
    }
    panels("run", &run, &g["run"]);
    drawing("back", &picture_at(&run, run.t() - 0.3), &g["back"]);
    let s2 = FatigueState {
        payload: 2.0,
        b: 5.0,
        ..s.clone()
    };
    configure(&mut run, &s2).unwrap();
    run.advance(1.0, MAX_STEPS);
    panels("changed", &run, &g["changed"]);
    let lives: Vec<String> = [0.0, 1e-9, 1e-6, 1e-4, 1e-2, 1.0].iter().map(|r| life(*r)).collect();
    let want: Vec<&str> = g["lives"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(lives, want, "the lives as printed");
    let hours: Vec<f64> = [s.clone(), s2, FatigueState { zeta: 5.0, ..s }]
        .iter()
        .map(|x| dirlik_hours(x).unwrap())
        .collect();
    close("Dirlik's hours", &hours, &g["dirlik_hours"], 1e-8);
}
