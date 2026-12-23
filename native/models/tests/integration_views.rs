//! Numerical integration's views against the Python's (`tests/golden/integration_views.json`; `tests/golden.py`
//! says what it holds): each state's info, step text and limits; `measure` on made-up steps; and live runs as the
//! page makes them, every panel at each checkpoint. Texts exactly; numbers to RTOL of the largest in their array, or
//! FLOOR where that's looser (round-off).

use std::path::PathBuf;

use serde_json::Value;
use vib_models::integration::Scheme;
use vib_models::integration_views::{self as view, Dots, IntegrationTrial, Measured, SpectralRecorder};
use vib_models::live_integration::{Drive, LiveIntegration, period};

const RTOL: f64 = 1e-6;
const FLOOR: f64 = 1e-9; // round-off: an undamped scheme's damping in %, a fit at the last figures

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "integration_views.json",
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
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

fn close(found: &[f64], want: &Value, what: &str) {
    let want = flat(want);
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()));
    let tol = (RTOL * scale).max(FLOOR);
    for (i, (f, w)) in found.iter().zip(&want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= tol
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn text(found: &str, want: &Value, what: &str) {
    assert_eq!(
        found,
        want.as_str().unwrap_or_else(|| panic!("{what}: {want}")),
        "{what}"
    );
}

fn opt(found: Option<f64>, want: &Value, what: &str) {
    match found {
        None => assert!(want.is_null(), "{what}: none, the Python's {want}"),
        Some(v) => close(&[v], want, what),
    }
}

fn scheme(v: &Value) -> Scheme {
    Scheme::from_key(v.as_str().unwrap()).unwrap()
}

fn state(v: &Value) -> IntegrationTrial {
    let f = |k: &str| number(&v[k]);
    IntegrationTrial {
        per_period: f("per_period"),
        mass: f("mass"),
        stiffness: f("stiffness"),
        damping: f("damping"),
        stiff_hz: f("stiff_hz"),
        x0: f("x0"),
        force: f("force"),
        freq_hz: f("freq_hz"),
        scheme_a: scheme(&v["scheme_a"]),
        scheme_b: scheme(&v["scheme_b"]),
        alpha: f("alpha"),
        tab: v["tab"].as_u64().unwrap() as usize,
        theory: v["theory"].as_bool().unwrap(),
    }
}

fn measured(m: Option<Measured>, want: &Value, what: &str) {
    match m {
        None => assert!(want.is_null(), "{what}: none, the Python's {want}"),
        Some(m) => {
            assert!(!want.is_null(), "{what}: {m:?}, the Python's none");
            close(&[m.radius], &want["radius"], &format!("{what}: ρ"));
            close(&[m.period_error], &want["period_error"], &format!("{what}: period"));
            close(&[m.damping], &want["damping"], &format!("{what}: damping"));
        }
    }
}

#[test]
fn the_states_match_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("state: ") {
            continue;
        }
        seen += 1;
        let (st, out) = (state(&case["inputs"]["state"]), &case["outputs"]);
        let m = st.model();
        close(&[st.step()], &out["step"], &format!("{name}: step"));
        close(&[view::zeta(&m)], &out["zeta"], &format!("{name}: ζ"));
        text(&view::info(&m), &out["info"], &format!("{name}: info"));
        text(
            &view::step_text(&m, st.step()),
            &out["step_text"],
            &format!("{name}: step text"),
        );
        text(
            &view::limit_text(&st.schemes()),
            &out["limit_text"],
            &format!("{name}: limits"),
        );
    }
    assert_eq!(seen, 17);
}

#[test]
fn a_measurement_matches_the_python() {
    let fx = fixture();
    let case = &fx["cases"]["measure"];
    for (name, inp) in case["inputs"].as_object().unwrap() {
        let m = view::measure(
            &flat(&inp["x"]),
            number(&inp["omega_h"]),
            number(&inp["z"]),
            inp["blown"].as_bool().unwrap(),
        );
        measured(m, &case["outputs"][name], name);
    }
}

fn dots(found: &Dots, want: &Value, what: &str) {
    text(&found.name, &want["name"], &format!("{what}: name"));
    text(&found.role, &want["role"], &format!("{what}: role"));
    close(&found.t, &want["t"], &format!("{what}: t"));
    close(&found.y, &want["y"], &format!("{what}: y"));
    opt(found.blew_at, &want["blew_at"], &format!("{what}: blew at"));
}

fn checkpoint(live: &LiveIntegration, recorder: &SpectralRecorder, want: &Value, what: &str) {
    let w = |k: &str| format!("{what}: {k}");
    close(&[live.t], &want["t"], &w("t"));
    let body = view::body_view(live);
    close(&body.truth, &want["body"]["true"], &w("the true masses"));
    assert_eq!(body.held, want["body"]["held"].as_bool().unwrap(), "{}", w("held"));
    for (b, wb) in body.bodies.iter().zip(want["body"]["bodies"].as_array().unwrap()) {
        text(&b.name, &wb["name"], &w("body name"));
        text(&b.role, &wb["role"], &w("body role"));
        match &b.x {
            None => assert!(wb["x"].is_null(), "{}", w("body blown up")),
            Some(x) => close(x, &wb["x"], &w("body x")),
        }
        opt(b.blew_at, &wb["blew_at"], &w("body blew at"));
    }
    let tv = view::time_view(live);
    let wt = &want["time"];
    let every = wt["every"].as_u64().unwrap() as usize;
    assert_eq!(tv.t.len() as u64, wt["size"].as_u64().unwrap(), "{}", w("trace size"));
    let sub = |v: &[f64]| v.iter().copied().step_by(every).collect::<Vec<_>>();
    close(&sub(&tv.t), &wt["t"], &w("trace t"));
    close(&sub(&tv.x), &wt["x"], &w("trace x"));
    for (d, wd) in tv.dots.iter().zip(wt["dots"].as_array().unwrap()) {
        dots(d, wd, &w("dots"));
    }
    close(&tv.edits, &wt["edits"], &w("edits"));
    close(&[tv.span.0, tv.span.1], &wt["span"], &w("span"));
    close(&[tv.y_range.0, tv.y_range.1], &wt["y_range"], &w("y range"));
    let ev = view::error_view(live);
    for (d, wd) in ev.curves.iter().zip(want["error"]["curves"].as_array().unwrap()) {
        dots(d, wd, &w("errors"));
    }
    close(&[ev.span.0, ev.span.1], &want["error"]["span"], &w("error span"));
    for (r, wr) in view::scheme_rows(live).iter().zip(want["rows"].as_array().unwrap()) {
        text(&r.text, &wr["text"], &w("row"));
        text(&r.role, &wr["role"], &w("row role"));
    }
    text(view::measurable(live), &want["measurable"], &w("measurable"));
    let points = want["points"].as_array().unwrap();
    assert_eq!(recorder.points.len(), points.len(), "{}", w("points"));
    for (p, wp) in recorder.points.iter().zip(points) {
        assert_eq!(p.scheme, scheme(&wp["scheme"]), "{}", w("point's scheme"));
        close(&[p.ratio], &wp["ratio"], &w("point's ratio"));
        measured(Some(p.measured), &wp["measured"], &w("point"));
    }
    let views = want["spectral"].as_array().unwrap();
    for (j, ws) in views.iter().enumerate() {
        let (tab, theory) = (j / 2, j % 2 == 1);
        let sv = view::spectral_view(tab, live, recorder, theory);
        let ww = |k: &str| format!("{what}: tab {tab} theory {theory}: {k}");
        text(&sv.title, &ws["title"], &ww("title"));
        text(&sv.left, &ws["left"], &ww("left"));
        match &sv.units {
            None => assert!(ws["units"].is_null(), "{}", ww("units")),
            Some(u) => text(u, &ws["units"], &ww("units")),
        }
        text(&sv.note, &ws["note"], &ww("note"));
        close(&sv.steps, &ws["steps"], &ww("steps"));
        close(&[sv.y_range.0, sv.y_range.1], &ws["y_range"], &ww("y range"));
        opt(sv.unit_line, &ws["unit_line"], &ww("unit line"));
        let curves = ws["curves"].as_array().unwrap();
        assert_eq!(sv.curves.len(), curves.len(), "{}", ww("curves"));
        for (c, wc) in sv.curves.iter().zip(curves) {
            text(&c.name, &wc["name"], &ww("curve name"));
            text(&c.role, &wc["role"], &ww("curve role"));
            close(&c.x, &wc["x"], &ww("curve x"));
            close(&c.y, &wc["y"], &ww("curve y"));
        }
        let marks = ws["points"].as_array().unwrap();
        assert_eq!(sv.points.len(), marks.len(), "{}", ww("marks"));
        for (m, wm) in sv.points.iter().zip(marks) {
            text(&m.name, &wm["name"], &ww("marks name"));
            text(&m.role, &wm["role"], &ww("marks role"));
            assert_eq!(m.faded, wm["faded"].as_bool().unwrap(), "{}", ww("faded"));
            close(&m.x, &wm["x"], &ww("marks x"));
            close(&m.y, &wm["y"], &ww("marks y"));
        }
    }
}

#[test]
fn the_live_runs_match_the_python() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    let mut seen = 0;
    for (name, case) in cases {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let inp = &case["inputs"];
        let st = state(&cases[&format!("state: {}", inp["state"].as_str().unwrap())]["inputs"]["state"]);
        let mut live = view::live(&st);
        let mut recorder = SpectralRecorder::default();
        let mut checks = case["outputs"].as_array().unwrap().iter();
        for step in inp["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    live.advance(1.0 / 60.0);
                    recorder.take(&live);
                }
                checkpoint(
                    &live,
                    &recorder,
                    checks.next().unwrap(),
                    &format!("{name} at {}", live.t),
                );
                continue;
            }
            let s = step.as_array().unwrap();
            match s[0].as_str().unwrap() {
                "per_period" => live.set_step(period(&live.model) / number(&s[1])),
                "model" => {
                    let mut m = live.model;
                    for (k, v) in s[1].as_object().unwrap() {
                        match k.as_str() {
                            "mass" => m.mass = number(v),
                            "stiff_hz" => m.stiff_hz = number(v),
                            other => panic!("no field {other}"),
                        }
                    }
                    live.set_model(m);
                }
                "schemes" => live.set_schemes([scheme(&s[1]), scheme(&s[2])]),
                "alpha" => live.set_alpha(number(&s[1])),
                "drive" => live.set_drive(Drive {
                    force: number(&s[1]),
                    freq_hz: number(&s[2]),
                }),
                "hold" => live.hold(number(&s[1])),
                "let_go" => live.let_go(),
                "clear" => recorder.clear(),
                other => panic!("{name}: no step {other}"),
            }
        }
    }
    assert_eq!(seen, 7);
}
