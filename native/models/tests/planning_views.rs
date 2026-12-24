//! Test planning's state, plan and panels against the Python's (`tests/golden/planning_views.json`;
//! `tests/golden.py`'s `planning_views` says what it holds): the opening on the uniform chain and each trial on its
//! own, resolved, planned and run from rest, every panel; the first trial's sensors toggled by hand and then
//! `configure`d to another operating point, every panel again.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::FreeBody;
use vib_models::live_planning::LivePlanning;
use vib_models::planning_trials::{Plan, PlanningState, configure, live, plan, resolve, toggled};
use vib_models::planning_views as v;
use vib_models::plot::Curve;
use vib_models::table::Cell;
use vib_models::test_planning::Method;

/// The fixture keeps ten figures; the run's response carries the steps' round-off past them.
const RUN: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "planning_views.json",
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

fn indices(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: {g}, the Python's {w}");
            continue;
        }
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn curve(what: &str, got: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}.x"), &got.x, &flat(&want["x"]), rtol);
    close(&format!("{what}.y"), &got.y, &flat(&want["y"]), rtol);
}

fn thinned(what: &str, got: &Curve, want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.x.len() as u64, want["n"].as_u64().unwrap(), "{what}: length");
    let pick = |v: &[f64]| -> Vec<f64> { v.iter().step_by(every).copied().collect() };
    close(&format!("{what}.x"), &pick(&got.x), &flat(&want["x"]), rtol);
    close(&format!("{what}.y"), &pick(&got.y), &flat(&want["y"]), rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

/// A state from its plain form (`core/plain.py`'s, as the export writes a trial).
fn state(v: &Value) -> PlanningState {
    let list = |k: &str| -> Vec<f64> { v[k].as_array().unwrap().iter().map(number).collect() };
    PlanningState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        targets: v["targets"].as_u64().unwrap() as usize,
        sensors: v["sensors"].as_u64().unwrap() as usize,
        method: Method::from_key(v["method"].as_str().unwrap()).unwrap(),
        hand: indices(&v["hand"]),
        force: v["force"].as_i64().unwrap(),
        hz: if v["hz"].is_null() {
            None
        } else {
            Some(number(&v["hz"]))
        },
        reference: v["reference"].as_i64().unwrap(),
        speed: number(&v["speed"]),
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

fn check_free_body(what: &str, fb: &FreeBody, w: &Value) {
    let arrows = w["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    for (a, wa) in fb
        .arrows
        .iter()
        .chain(std::iter::once(&fb.net))
        .zip(arrows.iter().chain(std::iter::once(&w["net"])))
    {
        assert_eq!(a.name, wa["name"].as_str().unwrap(), "{what}: arrow");
        close(&format!("{what}: {}", a.name), &[a.value], &[number(&wa["value"])], RUN);
        assert_eq!(a.role, wa["role"].as_str().unwrap(), "{what}: {}'s role", a.name);
        assert_eq!(a.symbol, wa["symbol"].as_str().unwrap(), "{what}: {}'s symbol", a.name);
        assert_eq!(a.label, wa["label"].as_str().unwrap(), "{what}: {}'s label", a.name);
    }
    close(&format!("{what}: scale"), &[fb.scale], &[number(&w["scale"])], RUN);
}

fn check_table(what: &str, got: &v::Table, w: &Value) {
    assert_eq!(got.head, strings(&w["head"]), "{what}: head");
    let rows = w["rows"].as_array().unwrap();
    assert_eq!(got.rows.len(), rows.len(), "{what}: rows");
    for (r, wr) in got.rows.iter().zip(rows) {
        let cells = wr.as_array().unwrap();
        assert_eq!(r.len(), cells.len(), "{what}: cells");
        for (c, wc) in r.iter().zip(cells) {
            let want = Cell {
                text: wc["text"].as_str().unwrap().into(),
                role: wc["role"].as_str().map(Into::into),
                bold: wc["bold"].as_bool().unwrap(),
                tip: wc["tip"].as_str().unwrap().into(),
            };
            assert_eq!(c, &want, "{what}: a cell");
        }
    }
}

fn check_panels(what: &str, run: &LivePlanning, p: &Plan, w: &Value) {
    let n = run.n();
    text(&format!("{what}: info"), &v::info(p), &w["info"]);
    for (key, at) in [("chain", None), ("chain_at", Some(1.0))] {
        let c = v::chain_picture(run, at);
        let wc = &w[key];
        close(&format!("{what}: {key}'s x"), &c.x, &flat(&wc["x"]), RUN);
        close(
            &format!("{what}: {key}'s force"),
            &[c.force, c.force_scale, c.peak],
            &[number(&wc["force"]), number(&wc["force_scale"]), number(&wc["peak"])],
            RUN,
        );
        assert_eq!(
            (c.driven, c.sensors.clone(), c.reference),
            (
                wc["driven"].as_u64().unwrap() as usize,
                indices(&wc["sensors"]),
                wc["reference"].as_u64().unwrap() as usize
            ),
            "{what}: {key}"
        );
    }
    let bodies = w["free_body"].as_array().unwrap();
    assert_eq!(bodies.len(), n);
    for (i, wb) in bodies.iter().enumerate() {
        check_free_body(&format!("{what}: m{}'s forces", i + 1), &v::free_body(run, i, None), wb);
    }
    let tr = v::trace(run, 1);
    let wt = &w["trace"];
    thinned(&format!("{what}: the picked trace"), &tr.picked, &wt["picked"], 41, RUN);
    thinned(
        &format!("{what}: the reference's trace"),
        &tr.reference,
        &wt["reference"],
        41,
        RUN,
    );
    close(
        &format!("{what}: the trace"),
        &[tr.span.0, tr.span.1, tr.top],
        &[flat(&wt["span"]), vec![number(&wt["top"])]].concat(),
        RUN,
    );
    close(
        &format!("{what}: the trace's marks"),
        &tr.marks,
        &flat(&wt["marks"]),
        RUN,
    );
    let view = v::ods_view(run, p);
    let wo = &w["ods"];
    for (key, c) in [
        ("ods", &view.ods),
        ("quarter", &view.quarter),
        ("mode_shape", &view.mode_shape),
        ("measured", &view.measured),
    ] {
        curve(&format!("{what}: the ODS's {key}"), c, &wo[key], RUN);
    }
    close(&format!("{what}: the MACs"), &view.macs, &flat(&wo["macs"]), RUN);
    close(
        &format!("{what}: the ODS's error"),
        &[view.error],
        &[number(&wo["error"])],
        1e-6,
    );
    assert_eq!(
        (view.mode, view.driven, view.reference, view.periods),
        (
            wo["mode"].as_u64().unwrap() as usize,
            wo["driven"].as_u64().unwrap() as usize,
            wo["reference"].as_u64().unwrap() as usize,
            wo["periods"].as_u64().unwrap() as usize
        ),
        "{what}: the ODS"
    );
    text(&format!("{what}: readout"), &v::readout(run, &view), &w["readout"]);
    let pl = v::placement_view(p).unwrap();
    let wp = &w["placement"];
    let modes = wp["modes"].as_array().unwrap();
    assert_eq!(pl.modes.len(), modes.len(), "{what}: the target modes");
    for (m, wm) in pl.modes.iter().zip(modes) {
        assert_eq!(m.name, wm["name"].as_str().unwrap(), "{what}: a mode's name");
        assert_eq!(m.role, wm["role"].as_str().unwrap(), "{what}: a mode's role");
        curve(&format!("{what}: {}", m.name), &m.curve, &wm["curve"], 1e-8);
        curve(
            &format!("{what}: {} at the sensors", m.name),
            &m.sensors,
            &wm["sensors"],
            1e-8,
        );
    }
    assert_eq!(pl.sensors, indices(&wp["sensors"]), "{what}: the sensors");
    assert_eq!(pl.n as u64, wp["n"].as_u64().unwrap());
    text(&format!("{what}: the summary"), &pl.summary, &wp["summary"]);
    check_table(&format!("{what}: the steps"), &pl.steps, &wp["steps"]);
    text(&format!("{what}: the steps' note"), &pl.steps_note, &wp["steps_note"]);
    check_table(&format!("{what}: the comparison"), &pl.compare, &wp["compare"]);
    text(
        &format!("{what}: the comparison's note"),
        &pl.compare_note,
        &wp["compare_note"],
    );
    check_table(&format!("{what}: the auto-MAC"), &pl.auto_mac, &wp["auto_mac"]);
    let spectrum = v::spectrum_curves(run, p);
    let ws = w["spectrum"].as_array().unwrap();
    assert_eq!(spectrum.len(), ws.len(), "{what}: the spectrum's curves");
    for (i, ((c, role), wc)) in spectrum.iter().zip(ws).enumerate() {
        thinned(&format!("{what}: the spectrum at m{}", i + 1), c, &wc[0], 37, 1e-8);
        assert_eq!(role, wc[1].as_str().unwrap(), "{what}: a spectrum's role");
    }
    curve(
        &format!("{what}: the spectrum's dots"),
        &v::spectrum_dots(run),
        &w["dots"],
        RUN,
    );
    let parts = v::parts_view(run).unwrap();
    curve(&format!("{what}: the parts"), &parts.parts, &w["parts"]["parts"], 1e-8);
    text(&format!("{what}: the parts' note"), &parts.note, &w["parts"]["note"]);
}

#[test]
fn every_panel_matches_the_python() {
    let data = fixture();
    let chain = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let trial = state(&case["trial"]);
        let name = if trial.name.is_empty() {
            "the opening".to_string()
        } else {
            trial.name.clone()
        };
        let system = trial.chain().unwrap_or_else(|| chain.clone());
        let s = resolve(&trial, &system).unwrap();
        assert_eq!(s, state(&case["resolved"]), "{name}: resolved");
        let p = plan(&s, &system).unwrap();
        let wp = &case["plan"];
        close(&format!("{name}: the modes"), &p.hz, &flat(&wp["hz"]), 1e-9);
        assert_eq!(p.sensors(), indices(&wp["sensors"]), "{name}: the sensors");
        assert_eq!(
            (p.raised, p.keep as u64),
            (wp["raised"].as_bool().unwrap(), wp["keep"].as_u64().unwrap()),
            "{name}"
        );
        let mut run = live(&s, &system, Some(&p)).unwrap();
        run.advance(6.0, usize::MAX);
        check_panels(&name, &run, &p, &case["panels"]);
    }
    let trial = state(&data["cases"][1]["trial"]);
    let system = trial.system();
    let s = resolve(&trial, &system).unwrap();
    let p = plan(&s, &system).unwrap();
    let mut run = live(&s, &system, Some(&p)).unwrap();
    run.advance(3.0, usize::MAX);
    let s = toggled(&s, &p, p.sensors()[0]);
    let p = plan(&s, &system).unwrap();
    let s = toggled(&s, &p, 0);
    let p = plan(&s, &system).unwrap();
    assert_eq!(s, state(&data["toggled"]["state"]), "toggled");
    configure(&mut run, &s, &p).unwrap();
    run.advance(1.5, usize::MAX);
    check_panels("toggled", &run, &p, &data["toggled"]["panels"]);
    let s = PlanningState {
        force: 3,
        hz: Some(1.842),
        reference: 0,
        ..s
    };
    assert_eq!(s, state(&data["configured"]["state"]), "configured");
    configure(&mut run, &s, &p).unwrap();
    run.advance(2.5, usize::MAX);
    check_panels("configured", &run, &p, &data["configured"]["panels"]);
}
