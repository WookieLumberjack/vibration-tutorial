//! Model updating's state and panels against the Python's (`tests/golden/updating_views.json`; `tests/golden.py`'s
//! `updating_views` says what it holds): the opening and each trial resolved on the uniform chain, its test measured
//! on the app's draws, run from rest, every panel; the Updating tab's trials pressed twice more; and a run
//! `configure`d to another model, mode and fit.

use crate::helpers::golden;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::FreeBody;
use vib_models::live_updating::LiveUpdating;
use vib_models::model_updating::{Kind, Source};
use vib_models::plot::Curve;
use vib_models::updating_trials::{TAB_UPDATING, UpdatingState, configure, live, mask, resolve};
use vib_models::updating_views as v;

/// The fixture keeps ten figures; the run's response carries the steps' round-off past them.
const RUN: f64 = 1e-7;
/// What a hammer test's fit or an update's step moves (J by finite differences of 1e-6).
const FIT: f64 = 1e-4;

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

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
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
fn state(v: &Value) -> UpdatingState {
    let list = |k: &str| -> Vec<f64> { v[k].as_array().unwrap().iter().map(number).collect() };
    UpdatingState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        source: match v["source"].as_str().unwrap() {
            "HAMMER" => Source::Hammer,
            _ => Source::Exact,
        },
        sensors: v["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_i64().unwrap())
            .collect(),
        mass_factors: list("mass_factors"),
        spring_factors: list("spring_factors"),
        damper_factors: list("damper_factors"),
        changes: v["changes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c[0].as_str().unwrap().into(), c[1].as_i64().unwrap(), number(&c[2])))
            .collect(),
        scale_springs: number(&v["scale_springs"]),
        scale_dampers: number(&v["scale_dampers"]),
        mode: v["mode"].as_u64().unwrap() as usize,
        kinds: v["kinds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| match k.as_str().unwrap() {
                "MASS" => Kind::Mass,
                "SPRING" => Kind::Spring,
                _ => Kind::Damper,
            })
            .collect(),
        shapes: v["shapes"].as_bool().unwrap(),
        damping: v["damping"].as_bool().unwrap(),
        regularization: number(&v["regularization"]),
        speed: number(&v["speed"]),
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

fn check_free_body(what: &str, fb: &FreeBody, w: &Value, rtol: f64) {
    let arrows = w["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    for (a, wa) in fb
        .arrows
        .iter()
        .chain(std::iter::once(&fb.net))
        .zip(arrows.iter().chain(std::iter::once(&w["net"])))
    {
        assert_eq!(a.name, wa["name"].as_str().unwrap(), "{what}: arrow");
        close(
            &format!("{what}: {}", a.name),
            &[a.value],
            &[number(&wa["value"])],
            rtol,
        );
        assert_eq!(a.role, wa["role"].as_str().unwrap(), "{what}: {}'s role", a.name);
        assert_eq!(a.symbol, wa["symbol"].as_str().unwrap(), "{what}: {}'s symbol", a.name);
        if rtol <= RUN {
            assert_eq!(a.label, wa["label"].as_str().unwrap(), "{what}: {}'s label", a.name);
        }
    }
    close(&format!("{what}: scale"), &[fb.scale], &[number(&w["scale"])], rtol);
}

fn check_mac(what: &str, got: &v::MacMatrix, w: &Value, rtol: f64) {
    close(
        &format!("{what}: values"),
        &got.values.concat(),
        &flat(&w["values"]),
        rtol,
    );
    assert_eq!(got.rows, strings(&w["rows"]), "{what}: rows");
    assert_eq!(got.columns, strings(&w["columns"]), "{what}: columns");
    let boxes: Vec<(usize, usize)> = w["boxes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b[0].as_u64().unwrap() as usize, b[1].as_u64().unwrap() as usize))
        .collect();
    assert_eq!(got.boxes, boxes, "{what}: boxes");
}

/// The same text, or the same but for its numbers, each to 1 % (or 1e-6 at least): a converged error of
/// +0.00024 % printed as +0.000239 % on Windows, its round-off a digit over the rounding (#950 A6).
fn same_text(got: &str, want: &str) -> bool {
    fn split(s: &str) -> (String, Vec<f64>) {
        let (mut words, mut numbers, mut digits) = (String::new(), Vec::new(), String::new());
        for c in s.chars().chain(std::iter::once(' ')) {
            if c.is_ascii_digit() || (c == '.' && !digits.is_empty()) {
                digits.push(c);
            } else {
                if !digits.is_empty() {
                    numbers.push(digits.parse().unwrap_or(f64::NAN));
                    words.push('#');
                    digits.clear();
                }
                words.push(c);
            }
        }
        (words, numbers)
    }
    if got == want {
        return true;
    }
    let ((gw, gn), (ww, wn)) = (split(got), split(want));
    gw == ww
        && gn.len() == wn.len()
        && gn
            .iter()
            .zip(&wn)
            .all(|(g, w)| (g - w).abs() <= (0.01 * w.abs()).max(1e-6))
}

fn check_rows(what: &str, got: &[Vec<v::Cell>], w: &Value) {
    let rows = w.as_array().unwrap();
    assert_eq!(got.len(), rows.len(), "{what}: rows");
    for (r, wr) in got.iter().zip(rows) {
        let cells = wr.as_array().unwrap();
        assert_eq!(r.len(), cells.len(), "{what}: cells");
        for ((t, role, tip), c) in r.iter().zip(cells) {
            assert!(
                same_text(t, c[0].as_str().unwrap()),
                "{what}: a cell: {t} against {}",
                c[0]
            );
            assert_eq!(role.as_deref(), c[1].as_str(), "{what}: a cell's role");
            assert_eq!(tip, c[2].as_str().unwrap(), "{what}: a cell's tip");
        }
    }
}

/// Every panel; `tol` the run's (`RUN`, or `FIT` where a hammer's fit or an update moved the model).
fn check_panels(what: &str, run: &mut LiveUpdating, w: &Value, tol: f64, texts: bool) {
    let n = run.n();
    if texts {
        text(&format!("{what}: info"), &v::info(run).unwrap(), &w["info"]);
    }
    for (key, at) in [("chains", None), ("chains_at", Some(1.0))] {
        let c = v::chain_views(run, at);
        let wc = &w[key];
        close(
            &format!("{what}: {key}' structure"),
            &c.structure.x,
            &flat(&wc["structure"]["x"]),
            tol,
        );
        close(
            &format!("{what}: {key}' model"),
            &c.model.x,
            &flat(&wc["model"]["x"]),
            tol,
        );
        close(
            &format!("{what}: {key}' force"),
            &[c.structure.force, c.model.force_scale],
            &[number(&wc["structure"]["force"]), number(&wc["model"]["force_scale"])],
            RUN,
        );
        close(&format!("{what}: {key}' peak"), &[c.peak], &[number(&wc["peak"])], tol);
        let sensors: Vec<usize> = wc["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(c.sensors, sensors, "{what}: {key}' sensors");
    }
    let bodies = w["free_body"].as_array().unwrap();
    assert_eq!(bodies.len(), n);
    for (i, wb) in bodies.iter().enumerate() {
        check_free_body(
            &format!("{what}: m{}'s forces", i + 1),
            &v::free_body(run, i, None).unwrap(),
            wb,
            tol,
        );
    }
    let tr = v::trace(run, 1);
    let wt = &w["trace"];
    thinned(
        &format!("{what}: the structure's trace"),
        &tr.structure,
        &wt["structure"],
        41,
        tol,
    );
    thinned(&format!("{what}: the model's trace"), &tr.model, &wt["model"], 41, tol);
    close(
        &format!("{what}: the trace"),
        &[tr.span.0, tr.span.1, tr.top],
        &[flat(&wt["span"]), vec![number(&wt["top"])]].concat(),
        tol,
    );
    close(
        &format!("{what}: the trace's marks"),
        &tr.marks,
        &flat(&wt["marks"]),
        RUN,
    );
    if texts {
        text(&format!("{what}: readout"), &v::readout(run), &w["readout"]);
    }
    let c = v::correlation_view(run).unwrap();
    let wc = &w["correlation"];
    check_mac(&format!("{what}: MAC"), &c.mac, &wc["mac"], tol);
    if texts {
        check_rows(&format!("{what}: the pairs"), &c.rows, &wc["rows"]);
        text(&format!("{what}: the pairs' note"), &c.note, &wc["note"]);
    }
    // x and y kept as one array, held to the mode numbers' scale (`tests/golden.py`)
    close(
        &format!("{what}: the errors"),
        &[c.errors.x.clone(), c.errors.y.clone()].concat(),
        &flat(&wc["errors"]),
        tol,
    );
    assert_eq!(c.roles, strings(&wc["roles"]), "{what}: the errors' roles");
    let s = v::sensors_view(run).unwrap();
    let ws = &w["sensors"];
    check_mac(&format!("{what}: auto-MAC"), &s.auto, &ws["auto"], tol);
    curve(&format!("{what}: COMAC"), &s.comac, &ws["comac"], tol);
    assert_eq!(s.roles, strings(&ws["roles"]), "{what}: COMAC's roles");
    if texts {
        text(&format!("{what}: the auto-MAC's note"), &s.auto_note, &ws["auto_note"]);
        text(&format!("{what}: COMAC's note"), &s.comac_note, &ws["comac_note"]);
    }
    let u = v::updating_view(run).unwrap();
    let wu = &w["updating"];
    let lines = wu["factors"].as_array().unwrap();
    assert_eq!(u.factors.len(), lines.len(), "{what}: the factors");
    for (l, wl) in u.factors.iter().zip(lines) {
        assert_eq!(l.name, wl["name"].as_str().unwrap(), "{what}: a factor");
        assert_eq!(l.role, wl["role"].as_str().unwrap(), "{what}: a factor's role");
        assert_eq!(l.kind, wl["kind"].as_str().unwrap(), "{what}: a factor's kind");
        curve(&format!("{what}: {}", l.name), &l.curve, &wl["curve"], tol);
    }
    curve(&format!("{what}: the cost"), &u.cost, &wu["cost"], tol);
    curve(
        &format!("{what}: the singular values"),
        &u.singular,
        &wu["singular"],
        tol,
    );
    check_mac(
        &format!("{what}: the sensitivities"),
        &u.sensitivity,
        &wu["sensitivity"],
        tol,
    );
    close(
        &format!("{what}: the signed sensitivities"),
        &u.sensitivity_text.concat(),
        &flat(&wu["sensitivity_text"]),
        tol,
    );
    if texts {
        text(&format!("{what}: the updating's note"), &u.note, &wu["note"]);
    }
}

#[test]
fn every_panel_matches_the_python() {
    let data = golden("updating_views.json");
    let chain = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let trial = state(&case["trial"]);
        let name = if trial.name.is_empty() {
            "the opening".to_string()
        } else {
            trial.name.clone()
        };
        let s = resolve(&trial, &chain);
        assert_eq!(s, state(&case["resolved"]), "{name}: resolved");
        let e = s.errors(4);
        let we = &case["errors"];
        close(
            &format!("{name}: errors"),
            &[e.mass.clone(), e.stiffness.clone(), e.damping.clone()].concat(),
            &[flat(&we["mass"]), flat(&we["stiffness"]), flat(&we["damping"])].concat(),
            1e-12,
        );
        let want_mask: Vec<bool> = case["mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect();
        assert_eq!(mask(&s, 4), want_mask, "{name}: mask");
        let mut run = live(&s, None).unwrap();
        run.advance(6.0, usize::MAX).unwrap();
        let tol = if s.source == Source::Hammer { FIT } else { RUN };
        check_panels(&name, &mut run, &case["panels"], tol, true);
        if s.tab == TAB_UPDATING {
            run.update_step().unwrap();
            run.update_step().unwrap();
            run.advance(2.0, usize::MAX).unwrap();
            check_panels(&format!("{name}, updated"), &mut run, &case["updated"], FIT, true);
        }
    }
    let s = resolve(
        &UpdatingState {
            changes: vec![("k".into(), 2, 1.3)],
            ..UpdatingState::default()
        },
        &chain,
    );
    let mut run = live(&s, None).unwrap();
    run.advance(3.0, usize::MAX).unwrap();
    let other = state(&data["configured"]["state"]);
    configure(&mut run, &other).unwrap();
    run.update_step().unwrap();
    run.advance(4.0, usize::MAX).unwrap();
    check_panels("configured", &mut run, &data["configured"]["panels"], FIT, true);
}
