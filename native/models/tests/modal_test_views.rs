//! The Virtual modal test's views against the Python's (`tests/golden/modal_test_views.json`; `tests/golden.py`
//! says what it holds): the opening state and each trial resolved on its chain and run from rest, the Python's NumPy
//! draws replayed (`Replay`), every panel read early and again once the averages are in; LSCF's poles picked by hand
//! on the opening state's.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::identification::{Method, Stability};
use vib_models::live_modal_test::{Draws, Exciter, LiveModalTest, MAX_STEPS};
use vib_models::measurement::{Estimator, Window};
use vib_models::modal_test_trials::{ModalTestState, live};
use vib_models::modal_test_views as v;
use vib_models::plot::Curve;

/// The fixture's own (`tests/golden.py`'s RTOL): the identified modes come through LSCF's least squares.
const RTOL: f64 = 1e-6;
/// The fixture keeps 10 significant figures.
const STORED: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "modal_test_views.json",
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

/// Each of `got` within `rtol` of the largest of `want`, NaN where it's NaN.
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

fn complex(what: &str, got: &[Vec<c64>], want: &Value, rtol: f64) {
    let re: Vec<f64> = got.iter().flatten().map(|z| z.re).collect();
    let im: Vec<f64> = got.iter().flatten().map(|z| z.im).collect();
    let (wr, wi) = (flat(&want[0]), flat(&want[1]));
    // on the shapes' own scale: a nearly real mode's imaginary parts are round-off
    let both: Vec<f64> = re.iter().chain(&im).copied().collect();
    let want_both: Vec<f64> = wr.iter().chain(&wi).copied().collect();
    close(what, &both, &want_both, rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn state(v: &Value) -> ModalTestState {
    let list = |k: &str| -> Vec<f64> { v[k].as_array().unwrap().iter().map(number).collect() };
    ModalTestState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        exciter: Exciter::from_name(v["exciter"].as_str().unwrap()).unwrap(),
        at: v["at"].as_i64().unwrap(),
        sensors: v["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_i64().unwrap())
            .collect(),
        tip: number(&v["tip"]),
        blow: number(&v["blow"]),
        block: v["block"].as_u64().unwrap() as usize,
        averages: v["averages"].as_u64().unwrap() as usize,
        window: v["window"].as_str().and_then(Window::from_name),
        exp_end: number(&v["exp_end"]),
        estimator: Estimator::from_name(v["estimator"].as_str().unwrap()).unwrap(),
        force_noise: number(&v["force_noise"]),
        response_noise: number(&v["response_noise"]),
        shown: v["shown"].as_i64().unwrap(),
        method: Method::from_name(v["method"].as_str().unwrap()).unwrap(),
        order: v["order"].as_u64().unwrap() as usize,
        correct: v["correct"].as_bool().unwrap(),
        real: v["real"].as_bool().unwrap(),
        shape: v["shape"].as_u64().unwrap() as usize,
        friction: number(&v["friction"]),
        speed: number(&v["speed"]),
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

/// The Python's draws (`tests/golden.py`'s `_KeyedReplay`), as `tests/live_modal_test.rs` replays them.
struct Replay {
    k: u64,
}

fn normals(k: &mut u64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|_| {
            *k += 1;
            2f64.sqrt() * (1.3 * *k as f64 + 0.4).sin()
        })
        .collect()
}

impl Draws for Replay {
    fn start(&mut self, _seed: u64) {
        self.k = 0;
    }

    fn shaker(&mut self) -> f64 {
        normals(&mut self.k, 1)[0]
    }

    fn noise(
        &mut self,
        _seed: u64,
        block: usize,
        rejected: usize,
        len: usize,
        cols: usize,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut k = 1000 + 7919 * block as u64 + 104729 * rejected as u64;
        let nf = normals(&mut k, len);
        let flat = normals(&mut k, len * cols);
        (nf, flat.chunks(cols.max(1)).take(len).map(|r| r.to_vec()).collect())
    }
}

fn check_modes(what: &str, got: &v::ModesView, want: &Value) {
    let rows: Vec<Vec<(String, Option<String>)>> = want["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|c| (c[0].as_str().unwrap().into(), c[1].as_str().map(String::from)))
                .collect()
        })
        .collect();
    assert_eq!(got.rows, rows, "{what}: the table");
    close(&format!("{what}: MACs"), &got.macs.concat(), &flat(&want["macs"]), RTOL);
    let strings = |v: &Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(got.found, strings(&want["found"]), "{what}: found");
    assert_eq!(got.exact, strings(&want["exact"]), "{what}: exact");
    close(&format!("{what}: fit"), &got.fit.concat(), &flat(&want["fit"]), RTOL);
    close(
        &format!("{what}: fit's lines"),
        &got.fit_freqs,
        &flat(&want["fit_freqs"]),
        STORED,
    );
    close(
        &format!("{what}: exact Hz"),
        &got.exact_hz,
        &flat(&want["exact_hz"]),
        STORED,
    );
    assert_eq!(got.count as u64, want["count"].as_u64().unwrap(), "{what}: count");
    text(&format!("{what}: note"), &got.note, &want["note"]);
    complex(&format!("{what}: shapes"), &got.shapes, &want["shapes"], RTOL);
    complex(
        &format!("{what}: exact shapes"),
        &got.exact_shapes,
        &want["exact_shapes"],
        RTOL,
    );
    match (&got.stabilization, want["stabilization"].is_null()) {
        (None, true) => {}
        (Some(stab), false) => {
            let w = &want["stabilization"];
            // LSCF's new poles left out: its spurious ones, which move with the machine's BLAS (`tests/golden.py`)
            let points: Vec<_> = stab.points.iter().filter(|(s, _, _)| *s != Stability::New).collect();
            let wp = w["points"].as_array().unwrap();
            assert_eq!(points.len(), wp.len(), "{what}: statuses");
            for ((status, c, ids), p) in points.iter().zip(wp) {
                let name = match status {
                    Stability::New => "NEW",
                    Stability::Frequency => "FREQUENCY",
                    Stability::Stable => "STABLE",
                };
                assert_eq!(name, p[0].as_str().unwrap(), "{what}: status");
                let want_ids: Vec<(usize, usize)> = p[2]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|i| (i[0].as_u64().unwrap() as usize, i[1].as_u64().unwrap() as usize))
                    .collect();
                assert_eq!(ids, &want_ids, "{what}: {name}'s poles");
                curve(&format!("{what}: {name}"), c, &p[1], RTOL);
            }
            curve(&format!("{what}: used"), &stab.used, &w["used"], RTOL);
            curve(&format!("{what}: indicator"), &stab.indicator, &w["indicator"], RTOL);
            close(
                &format!("{what}: band"),
                &[stab.band.0, stab.band.1],
                &flat(&w["band"]),
                STORED,
            );
            assert_eq!(stab.top as u64, w["top"].as_u64().unwrap(), "{what}: top");
        }
        _ => panic!("{what}: a stabilization diagram here and not in the Python's"),
    }
}

fn check_panels(
    what: &str,
    run: &mut LiveModalTest,
    s: &ModalTestState,
    want: &Value,
    picked: Option<&[(usize, f64)]>,
) {
    let modes = v::modes_view(run, s, picked);
    if picked.is_some() {
        check_modes(&format!("{what}, picked"), &modes, want);
        return;
    }
    text(&format!("{what}: info"), &v::info(run), &want["info"]);
    for (key, view) in [
        ("chain", v::chain_view(run, None, 0.0)),
        ("chain_at", v::chain_view(run, Some(1.0), 0.0)),
        ("chain_held", v::chain_view(run, None, 0.5)),
    ] {
        let w = &want[key];
        close(&format!("{what}: {key}'s x"), &view.x, &flat(&w["x"]), STORED);
        close(
            &format!("{what}: {key}'s peak"),
            &[view.peak],
            &[number(&w["peak"])],
            STORED,
        );
        close(
            &format!("{what}: {key}'s force"),
            &[view.force],
            &[number(&w["force"])],
            STORED,
        );
        assert_eq!(
            view.target as u64,
            w["target"].as_u64().unwrap(),
            "{what}: {key}'s target"
        );
        close(
            &format!("{what}: {key}'s scale"),
            &[view.force_scale],
            &[number(&w["force_scale"])],
            STORED,
        );
        let sensors: Vec<usize> = w["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(view.sensors, sensors, "{what}: {key}'s sensors");
    }
    let fb = v::free_body(run, None);
    let w = &want["free_body"];
    let arrows = w["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    for (a, wa) in fb
        .arrows
        .iter()
        .chain(std::iter::once(&fb.net))
        .zip(arrows.iter().chain(std::iter::once(&w["net"])))
    {
        assert_eq!(a.name, wa["name"].as_str().unwrap(), "{what}: arrow");
        // a friction's what's left of m a: its round-off a share of m a's
        let tol = if a.name == "friction" { 1e-6 } else { STORED };
        close(&format!("{what}: {}", a.name), &[a.value], &[number(&wa["value"])], tol);
        assert_eq!(a.role, wa["role"].as_str().unwrap(), "{what}: {}'s role", a.name);
        assert_eq!(a.symbol, wa["symbol"].as_str().unwrap(), "{what}: {}'s symbol", a.name);
    }
    close(
        &format!("{what}: arrows' scale"),
        &[fb.scale],
        &[number(&w["scale"])],
        1e-6,
    );
    let st = v::strip(run, s);
    let w = &want["strip"];
    curve(&format!("{what}: strip's force"), &st.force, &w["force"], STORED);
    curve(
        &format!("{what}: strip's response"),
        &st.response,
        &w["response"],
        STORED,
    );
    close(
        &format!("{what}: strip's span"),
        &[st.span.0, st.span.1],
        &flat(&w["span"]),
        STORED,
    );
    close(&format!("{what}: strip's marks"), &st.marks, &flat(&w["marks"]), STORED);
    text(&format!("{what}: strip's label"), &st.label, &w["label"]);
    close(
        &format!("{what}: strip's tops"),
        &[st.force_top, st.response_top],
        &[number(&w["force_top"]), number(&w["response_top"])],
        STORED,
    );
    let b = v::block_view(run, s);
    let w = &want["block"];
    curve(&format!("{what}: block's force"), &b.force, &w["force"], 1e-7);
    curve(&format!("{what}: block's response"), &b.response, &w["response"], 1e-7);
    curve(&format!("{what}: block's window"), &b.window, &w["window"], 1e-7);
    close(
        &format!("{what}: block's span"),
        &[b.span.0, b.span.1],
        &flat(&w["span"]),
        STORED,
    );
    close(&format!("{what}: filled"), &[b.filled], &[number(&w["filled"])], STORED);
    text(&format!("{what}: block's note"), &b.note, &w["note"]);
    let f = v::frf_view(run, s, Some(&modes));
    let w = &want["frf"];
    curve(&format!("{what}: estimate"), &f.estimate, &w["estimate"], 1e-7);
    curve(&format!("{what}: exact"), &f.exact, &w["exact"], STORED);
    curve(&format!("{what}: phase"), &f.phase, &w["phase"], 1e-6);
    curve(
        &format!("{what}: exact phase"),
        &f.exact_phase,
        &w["exact_phase"],
        STORED,
    );
    curve(&format!("{what}: coherence"), &f.coherence, &w["coherence"], 1e-7);
    curve(&format!("{what}: fit"), &f.fit, &w["fit"], RTOL);
    close(
        &format!("{what}: band"),
        &[f.band.0, f.band.1],
        &flat(&w["band"]),
        STORED,
    );
    close(&format!("{what}: modes"), &f.modes, &flat(&w["modes"]), STORED);
    text(&format!("{what}: FRF's label"), &f.label, &w["label"]);
    text(&format!("{what}: FRF's note"), &f.note, &w["note"]);
    check_modes(what, &modes, &want["modes"]);
    let shapes = want["shapes"].as_array().unwrap();
    assert_eq!(
        shapes.len(),
        modes.count + 1,
        "{what}: a shape a mode, and past the last"
    );
    for (k, w) in shapes.iter().enumerate() {
        let view = v::shape_view(&modes, k + 1);
        for (key, c) in [("found", &view.found), ("exact", &view.exact), ("line", &view.line)] {
            let got: Vec<f64> = c.x.iter().chain(&c.y).copied().collect();
            close(&format!("{what}: shape {}'s {key}", k + 1), &got, &flat(&w[key]), RTOL);
        }
        text(&format!("{what}: shape {}'s title", k + 1), &view.title, &w["title"]);
    }
    text(&format!("{what}: readout"), &v::readout(run), &want["readout"]);
}

#[test]
fn every_panel_matches_the_python() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 9, "the opening state and the eight trials");
    for (name, case) in cases {
        let s = state(&case["inputs"]["state"]);
        let frame = number(&case["inputs"]["frame"]);
        let mut run = live(&s, 1).unwrap();
        run.set_draws(Box::new(Replay { k: 0 }));
        for _ in 0..(3.0 / frame).round() as usize {
            run.advance(frame, MAX_STEPS).unwrap();
        }
        let out = &case["outputs"];
        check_panels(&format!("{name}, early"), &mut run, &s, &out["early"], None);
        let mut chunks = 0;
        while !run.done() {
            run.advance(1.0, MAX_STEPS).unwrap();
            chunks += 1;
        }
        assert_eq!(chunks, out["chunks"].as_u64().unwrap(), "{name}: the run's length");
        close(&format!("{name}: t"), &[run.t], &[number(&out["t"])], STORED);
        check_panels(&format!("{name}, late"), &mut run, &s, &out["late"], None);
        if let Some(p) = out.get("picked") {
            let picked: Vec<(usize, f64)> = p["picked"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x[0].as_u64().unwrap() as usize, number(&x[1])))
                .collect();
            check_panels(name, &mut run, &s, p, Some(&picked));
        }
    }
}
