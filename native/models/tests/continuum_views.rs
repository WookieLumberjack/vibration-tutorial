//! Continuous systems' views against the Python's (`tests/golden/continuum_views.json`; `tests/golden.py` says
//! what it holds): each state coerced, its texts, the error and density views, and the run it makes, its bodies and
//! the dispersion view with and without the theory.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::continuum::End;
use vib_models::continuum_views::{
    self as view, ContinuumState, Curve, DensityView, DispersionView, ErrorView, Marks, Masses, Medium, Start,
};
use vib_models::live_continuum::pace;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "continuum_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        Value::Bool(b) => f64::from(*b),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

fn close(found: &[f64], want: &Value, floor: f64, what: &str) {
    let want = flat(want);
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .fold(0.0f64, |m, w| if w.is_finite() { m.max(w.abs()) } else { m });
    let tol = (RTOL * scale).max(floor);
    for (i, (f, w)) in found.iter().zip(&want).enumerate() {
        let same = (f.is_nan() && w.is_nan()) || (f - w).abs() <= tol;
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn end(name: &str) -> End {
    match name {
        "FIXED" => End::Fixed,
        "CLAMPED" => End::Clamped,
        "PINNED" => End::Pinned,
        "FREE" => End::Free,
        other => panic!("end {other}"),
    }
}

fn end_name(e: End) -> &'static str {
    match e {
        End::Fixed => "FIXED",
        End::Clamped => "CLAMPED",
        End::Pinned => "PINNED",
        End::Free => "FREE",
    }
}

pub fn state(v: &Value) -> ContinuumState {
    let f = |k: &str| number(&v[k]);
    let b = |k: &str| v[k].as_bool().unwrap();
    ContinuumState {
        medium: match v["medium"].as_str().unwrap() {
            "STRING" => Medium::String,
            "BAR" => Medium::Bar,
            "BEAM" => Medium::Beam,
            "RECT" => Medium::Rect,
            "CIRCLE" => Medium::Circle,
            other => panic!("medium {other}"),
        },
        length: f("length"),
        left: end(v["left"].as_str().unwrap()),
        right: end(v["right"].as_str().unwrap()),
        matched: b("matched"),
        tension: f("tension"),
        line_density: f("line_density"),
        modulus: f("modulus"),
        density: f("density"),
        width: f("width"),
        depth: f("depth"),
        side: f("side"),
        thickness: f("thickness"),
        thick: b("thick"),
        elements: v["elements"].as_u64().unwrap() as usize,
        masses: match v["masses"].as_str().unwrap() {
            "LUMPED" => Masses::Lumped,
            "CONSISTENT" => Masses::Consistent,
            "MIXED" => Masses::Mixed,
            "TWO" => Masses::Two,
            other => panic!("masses {other}"),
        },
        cell_ratio: f("cell_ratio"),
        joint: b("joint"),
        joint_at: f("joint_at"),
        joint_ratio: f("joint_ratio"),
        damping: f("damping"),
        start: match v["start"].as_str().unwrap() {
            "REST" => Start::Rest,
            "PLUCK" => Start::Pluck,
            "TAP" => Start::Tap,
            other => panic!("start {other}"),
        },
        start_at: f("start_at"),
        shake: b("shake"),
        amplitude: f("amplitude"),
        freq_hz: f("freq_hz"),
        drive_x: f("drive_x"),
        drive_y: f("drive_y"),
        mode: v["mode"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        theory: b("theory"),
    }
}

fn same_curve(c: &Curve, want: &Value, what: &str) {
    close(&c.x, &want["x"], 1e-12, &format!("{what}: x"));
    close(&c.y, &want["y"], 1e-12, &format!("{what}: y"));
    assert_eq!(c.role, want["role"].as_str().unwrap(), "{what}: role");
    assert_eq!(c.name, want["name"].as_str().unwrap(), "{what}: name");
    assert_eq!(c.dashed, want["dashed"].as_bool().unwrap(), "{what}: dashed");
}

fn same_curves(found: &[Curve], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many");
    for (i, (c, w)) in found.iter().zip(want).enumerate() {
        same_curve(c, w, &format!("{what} {i}"));
    }
}

fn same_marks(found: &[Marks], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many");
    for (m, w) in found.iter().zip(want) {
        close(&m.x, &w["x"], 0.0, what);
        close(&m.y, &w["y"], 0.0, what);
        assert_eq!(m.role, w["role"].as_str().unwrap(), "{what}: role");
        assert_eq!(
            (m.hollow, m.faded),
            (w["hollow"].as_bool().unwrap(), w["faded"].as_bool().unwrap()),
            "{what}"
        );
    }
}

fn same_error(e: &ErrorView, want: &Value, what: &str) {
    same_curves(&e.curves, &want["curves"], &format!("{what}: curves"));
    same_curves(&e.convergence, &want["convergence"], &format!("{what}: convergence"));
    assert_eq!(e.chosen as u64, want["chosen"].as_u64().unwrap(), "{what}: chosen");
    assert_eq!(e.modes as u64, want["modes"].as_u64().unwrap(), "{what}: modes");
    assert_eq!(
        e.elements as u64,
        want["elements"].as_u64().unwrap(),
        "{what}: elements"
    );
    assert_eq!(e.note, want["note"].as_str().unwrap(), "{what}: note");
}

fn same_density(d: &DensityView, want: &Value, what: &str) {
    same_curve(&d.continuum, &want["continuum"], &format!("{what}: continuum"));
    match &d.mesh {
        Some(m) => same_curve(m, &want["mesh"], &format!("{what}: mesh")),
        None => assert!(want["mesh"].is_null(), "{what}: no mesh"),
    }
    same_curve(&d.asymptote, &want["asymptote"], &format!("{what}: asymptote"));
    close(&[d.top], &want["top"], 0.0, &format!("{what}: top"));
    assert_eq!(d.note, want["note"].as_str().unwrap(), "{what}: note");
}

fn same_dispersion(d: &DispersionView, want: &Value, what: &str) {
    same_curves(&d.curves, &want["curves"], &format!("{what}: curves"));
    same_marks(&d.points, &want["points"], &format!("{what}: points"));
    close(
        &[d.freq_hz, d.x_range.0, d.x_range.1, d.y_range.0, d.y_range.1],
        &Value::Array(vec![
            want["freq_hz"].clone(),
            want["x_range"][0].clone(),
            want["x_range"][1].clone(),
            want["y_range"][0].clone(),
            want["y_range"][1].clone(),
        ]),
        0.0,
        &format!("{what}: ranges"),
    );
    assert_eq!(d.shaking, want["shaking"].as_bool().unwrap(), "{what}: shaking");
    match d.cut_off {
        Some(c) => close(&[c], &want["cut_off"], 0.0, &format!("{what}: cut-off")),
        None => assert!(want["cut_off"].is_null(), "{what}: no cut-off"),
    }
    assert_eq!(d.note, want["note"].as_str().unwrap(), "{what}: note");
}

fn every(x: &[f64], step: usize) -> Vec<f64> {
    x.iter().step_by(step).copied().collect()
}

fn floor(x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| if v.abs() < 1e-15 { 0.0 } else { *v }).collect()
}

#[test]
fn the_views_match_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        let st = state(&case["inputs"]["state"]);
        let o = &case["outputs"];
        let c = view::coerced(&st);
        let wc = &o["coerced"];
        assert_eq!(
            (
                end_name(c.left),
                end_name(c.right),
                c.matched,
                c.joint,
                c.thick,
                c.masses.name()
            ),
            (
                wc["left"].as_str().unwrap(),
                wc["right"].as_str().unwrap(),
                wc["matched"].as_bool().unwrap(),
                wc["joint"].as_bool().unwrap(),
                wc["thick"].as_bool().unwrap(),
                state(wc).masses.name(),
            ),
            "{name}: coerced"
        );
        assert_eq!(view::info(&st), o["info"].as_str().unwrap(), "{name}: info");
        assert_eq!(
            view::mesh_text(&st),
            o["mesh_text"].as_str().unwrap(),
            "{name}: mesh text"
        );
        close(
            &[view::first_hz(&st), view::start_size(&st), view::tap_speed(&st)],
            &Value::Array(vec![
                o["first_hz"].clone(),
                o["start_size"].clone(),
                o["tap_speed"].clone(),
            ]),
            0.0,
            &format!("{name}: numbers"),
        );
        if let Some(top) = o.get("mesh_top_hz") {
            close(&[view::mesh_top_hz(&st)], top, 0.0, &format!("{name}: mesh top"));
        }
        same_error(&view::error_view(&st), &o["error"], &format!("{name}: error"));
        same_density(&view::density_view(&st), &o["density"], &format!("{name}: density"));
        let mut run = view::live(&st);
        let frame = pace(&run.setup) / 60.0;
        let mut ran = 0;
        while ran < 30 || (st.shake && !st.plate() && ran < 900 && !run.all_landed()) {
            run.advance(frame);
            ran += 1;
        }
        assert_eq!(ran as u64, o["frames"].as_u64().unwrap(), "{name}: frames");
        if st.plate() {
            let pv = view::plate_view(&run);
            let w = &o["plate"];
            close(&pv.x, &w["x"], 0.0, &format!("{name}: plate x"));
            close(&pv.y, &w["y"], 0.0, &format!("{name}: plate y"));
            let u: Vec<f64> = pv.u.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
            close(&floor(&every(&u, 29)), &w["u"], 1e-15, &format!("{name}: plate u"));
            close(
                &[pv.peak, pv.a, pv.b],
                &Value::Array(vec![w["peak"].clone(), w["a"].clone(), w["b"].clone()]),
                1e-15,
                name,
            );
            assert_eq!(pv.circular, w["circular"].as_bool().unwrap(), "{name}: circular");
            match pv.drive {
                Some((x, y)) => close(&[x, y], &w["drive"], 0.0, &format!("{name}: drive")),
                None => assert!(w["drive"].is_null(), "{name}: no drive"),
            }
            match pv.held {
                Some((x, y)) => close(&[x, y], &w["held"], 0.0, &format!("{name}: held")),
                None => assert!(w["held"].is_null(), "{name}: not held"),
            }
        } else {
            let bv = view::body_view(&run);
            let w = &o["body"];
            close(&every(&bv.x, 40), &w["x"], 0.0, &format!("{name}: x"));
            close(&floor(&every(&bv.u, 40)), &w["u"], 1e-15, &format!("{name}: u"));
            close(&bv.nodes, &w["nodes"], 0.0, &format!("{name}: nodes"));
            close(&floor(&bv.w), &w["w"], 1e-15, &format!("{name}: w"));
            close(&every(&bv.curve_x, 40), &w["curve_x"], 0.0, &format!("{name}: curve x"));
            close(
                &floor(&every(&bv.curve, 40)),
                &w["curve"],
                1e-15,
                &format!("{name}: curve"),
            );
            let heavy: Vec<f64> = bv.heavy.iter().map(|h| f64::from(*h)).collect();
            close(&heavy, &w["heavy"], 0.0, &format!("{name}: heavy"));
            close(&floor(&[bv.peak]), &w["peak"], 1e-15, &format!("{name}: peak"));
            assert_eq!(bv.axial, w["axial"].as_bool().unwrap(), "{name}: axial");
            assert_eq!(bv.matched, w["matched"].as_bool().unwrap(), "{name}: matched");
            assert_eq!(
                (end_name(bv.left), end_name(bv.right)),
                (w["left"].as_str().unwrap(), w["right"].as_str().unwrap())
            );
            match bv.joint {
                Some(j) => close(&[j], &w["joint"], 0.0, &format!("{name}: joint")),
                None => assert!(w["joint"].is_null(), "{name}: no joint"),
            }
            match bv.held {
                Some(h) => close(&[h], &w["held"], 0.0, &format!("{name}: held")),
                None => assert!(w["held"].is_null(), "{name}: not held"),
            }
            if let Some(sections) = o.get("sections") {
                let (rest, now) = view::sections(&bv, 50.0);
                close(&[rest, now].concat(), sections, 1e-15, &format!("{name}: sections"));
            }
        }
        same_dispersion(
            &view::dispersion_view(&st, &run, false),
            &o["dispersion"],
            &format!("{name}: dispersion"),
        );
        same_dispersion(
            &view::dispersion_view(&st, &run, true),
            &o["dispersion_theory"],
            &format!("{name}: dispersion, theory"),
        );
        seen += 1;
    }
    assert_eq!(seen, 16);
}
