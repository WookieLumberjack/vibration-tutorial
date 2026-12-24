//! Operational modal analysis's views against the Python's (`tests/golden/oma_views.json`; `tests/golden.py` says
//! what it holds): the opening state and each trial resolved on its chain and run from rest on the app's own draws
//! (the Python replays them, `_AppRng`), every panel after the first chunk, once two blocks are in and once the
//! record is in; peaks and SSI's poles picked by hand on the opening state's.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::identification::Stability;
use vib_models::live_oma::{LiveOma, MAX_STEPS};
use vib_models::oma::Colour;
use vib_models::oma_trials::{OmaState, SEED, live};
use vib_models::oma_views as v;
use vib_models::plot::Curve;

/// What comes through an SVD, a least squares or a fit: faer's round-off against LAPACK's.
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
        "oma_views.json",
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

/// A curve the fixture keeps thinned (`tests/golden.py`'s `_every`).
fn thinned(what: &str, got: &Curve, want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.x.len() as u64, want["n"].as_u64().unwrap(), "{what}: length");
    let pick = |v: &[f64]| -> Vec<f64> { v.iter().step_by(every).copied().collect() };
    close(&format!("{what}.x"), &pick(&got.x), &flat(&want["x"]), rtol);
    close(&format!("{what}.y"), &pick(&got.y), &flat(&want["y"]), rtol);
    let last: Vec<f64> = match (got.x.last(), got.y.last()) {
        (Some(x), Some(y)) => vec![*x, *y],
        _ => vec![],
    };
    close(&format!("{what}'s last"), &last, &flat(&want["last"]), rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn state(v: &Value) -> OmaState {
    let list = |k: &str| -> Vec<f64> { v[k].as_array().unwrap().iter().map(number).collect() };
    let colour = match v["colour"].as_str().unwrap() {
        "WHITE" => Colour::White,
        "LOW_PASS" => Colour::LowPass,
        other => panic!("a colour: {other}"),
    };
    OmaState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        forces: v["forces"].as_u64().unwrap() as usize,
        colour,
        corner: number(&v["corner"]),
        machine_hz: number(&v["machine_hz"]),
        machine_force: number(&v["machine_force"]),
        sensors: v["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_i64().unwrap())
            .collect(),
        duration: number(&v["duration"]),
        block: v["block"].as_u64().unwrap() as usize,
        noise: number(&v["noise"]),
        mode: v["mode"].as_u64().unwrap() as usize,
        speed: number(&v["speed"]),
        tab: v["tab"].as_u64().unwrap() as usize,
        machine: v["machine"].as_str().unwrap().into(),
    }
}

fn check_chain(what: &str, view: &vib_models::modal_test_views::ChainDrawing, w: &Value) {
    close(&format!("{what}'s x"), &view.x, &flat(&w["x"]), STORED);
    close(&format!("{what}'s peak"), &[view.peak], &[number(&w["peak"])], STORED);
    close(
        &format!("{what}'s force"),
        &[view.force],
        &[number(&w["force"])],
        STORED,
    );
    assert_eq!(view.target as u64, w["target"].as_u64().unwrap(), "{what}'s target");
    close(
        &format!("{what}'s scale"),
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
    assert_eq!(view.sensors, sensors, "{what}'s sensors");
}

/// (x, y, label) marks.
fn marks(what: &str, got: &[(f64, f64, String)], want: &Value, rtol: f64) {
    let w = want.as_array().unwrap();
    assert_eq!(got.len(), w.len(), "{what}: count");
    for ((x, y, label), m) in got.iter().zip(w) {
        close(what, &[*x, *y], &[number(&m[0]), number(&m[1])], rtol);
        assert_eq!(label, m[2].as_str().unwrap(), "{what}: label");
    }
}

fn check_stabilization(what: &str, stab: &vib_models::modal_test_views::StabilizationView, w: &Value) {
    // SSI's new poles left out: its spurious ones, which move with the machine's BLAS (`tests/golden.py`)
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

fn check_panels(what: &str, run: &mut LiveOma, want: &Value, peaks: Option<&[f64]>, picked: Option<&[(usize, f64)]>) {
    let a = v::analyze(run, peaks);
    let ssi = v::ssi_fit(run, picked);
    text(&format!("{what}: info"), &v::info(run), &want["info"]);
    let n = run.n();
    check_chain(&format!("{what}: chain"), &v::chain_view(run, 0, None), &want["chain"]);
    check_chain(
        &format!("{what}: last chain"),
        &v::chain_view(run, n - 1, None),
        &want["chain_last"],
    );
    check_chain(
        &format!("{what}: chain at 1 s"),
        &v::chain_view(run, 1, Some(1.0)),
        &want["chain_at"],
    );
    let bodies = want["free_body"].as_array().unwrap();
    assert_eq!(bodies.len(), n, "{what}: a free body a mass");
    for (i, w) in bodies.iter().enumerate() {
        let fb = v::free_body(run, i, None);
        let arrows = w["arrows"].as_array().unwrap();
        assert_eq!(fb.arrows.len(), arrows.len(), "{what}: m{}'s arrows", i + 1);
        for (a, wa) in fb
            .arrows
            .iter()
            .chain(std::iter::once(&fb.net))
            .zip(arrows.iter().chain(std::iter::once(&w["net"])))
        {
            assert_eq!(a.name, wa["name"].as_str().unwrap(), "{what}: arrow");
            close(
                &format!("{what}: m{}'s {}", i + 1, a.name),
                &[a.value],
                &[number(&wa["value"])],
                1e-8,
            );
            assert_eq!(a.role, wa["role"].as_str().unwrap(), "{what}: {}'s role", a.name);
            assert_eq!(a.symbol, wa["symbol"].as_str().unwrap(), "{what}: {}'s symbol", a.name);
            assert_eq!(a.label, wa["label"].as_str().unwrap(), "{what}: {}'s label", a.name);
        }
        close(
            &format!("{what}: m{}'s scale", i + 1),
            &[fb.scale],
            &[number(&w["scale"])],
            1e-8,
        );
    }
    let st = v::strip(run);
    let w = &want["strip"];
    let signals = w["signals"].as_array().unwrap();
    assert_eq!(st.signals.len(), signals.len(), "{what}: the strip's signals");
    for (k, ((c, role), ws)) in st.signals.iter().zip(signals).enumerate() {
        thinned(&format!("{what}: signal {k}"), c, &ws[0], 37, STORED);
        assert_eq!(role, ws[1].as_str().unwrap(), "{what}: signal {k}'s role");
    }
    close(
        &format!("{what}: strip's span"),
        &[st.span.0, st.span.1],
        &flat(&w["span"]),
        STORED,
    );
    close(&format!("{what}: strip's marks"), &st.marks, &flat(&w["marks"]), STORED);
    close(&format!("{what}: strip's top"), &[st.top], &[number(&w["top"])], STORED);
    close(
        &format!("{what}: record from"),
        &st.record_from.into_iter().collect::<Vec<_>>(),
        &flat(&w["record_from"]),
        STORED,
    );

    let sp = v::spectrum_view(run, &a);
    let w = &want["spectrum"];
    curve(&format!("{what}: s₁"), &sp.first, &w["first"], RTOL);
    let rest = w["rest"].as_array().unwrap();
    assert_eq!(sp.rest.len(), rest.len(), "{what}: s₂, s₃, …");
    for (k, (c, wc)) in sp.rest.iter().zip(rest).enumerate() {
        // the smaller singular values on s₁'s scale: theirs are round-off where the noise is
        let scale = flat(&w["first"]["y"]).iter().fold(0.0f64, |m, v| m.max(*v));
        let got: Vec<f64> = c.y.iter().map(|y| y / scale).collect();
        let want_y: Vec<f64> = flat(&wc["y"]).iter().map(|y| y / scale).collect();
        close(&format!("{what}: s{}.x", k + 2), &c.x, &flat(&wc["x"]), STORED);
        assert_eq!(got.len(), want_y.len(), "{what}: s{}", k + 2);
        for (i, (g, y)) in got.iter().zip(&want_y).enumerate() {
            assert!((g - y).abs() <= RTOL, "{what}: s{}[{i}]: {g}, the Python's {y}", k + 2);
        }
    }
    let bells = w["bells"].as_array().unwrap();
    assert_eq!(sp.bells.len(), bells.len(), "{what}: bells");
    for (k, ((c, role), wb)) in sp.bells.iter().zip(bells).enumerate() {
        curve(&format!("{what}: bell {k}"), c, &wb[0], RTOL);
        assert_eq!(role, wb[1].as_str().unwrap(), "{what}: bell {k}'s role");
    }
    marks(&format!("{what}: peaks"), &sp.peaks, &w["peaks"], RTOL);
    marks(&format!("{what}: harmonics"), &sp.harmonics, &w["harmonics"], RTOL);
    close(&format!("{what}: exact"), &sp.exact, &flat(&w["exact"]), STORED);
    close(
        &format!("{what}: band"),
        &[sp.band.0, sp.band.1],
        &flat(&w["band"]),
        STORED,
    );
    close(
        &format!("{what}: floor and top"),
        &[sp.floor, sp.top],
        &[number(&w["floor"]), number(&w["top"])],
        RTOL,
    );
    text(&format!("{what}: spectrum's note"), &sp.note, &w["note"]);

    let modes = v::modes_view(run, &a, ssi.as_ref());
    let w = &want["modes"];
    let rows: Vec<Vec<v::Cell>> = w["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c[0].as_str().unwrap().into(),
                        c[1].as_str().map(String::from),
                        c[2].as_str().unwrap().into(),
                    )
                })
                .collect()
        })
        .collect();
    assert_eq!(modes.rows, rows, "{what}: the table");
    text(&format!("{what}: modes' note"), &modes.note, &w["note"]);
    assert_eq!(modes.count as u64, w["count"].as_u64().unwrap(), "{what}: count");

    let efdd = want["efdd"].as_array().unwrap();
    assert_eq!(efdd.len(), modes.count + 1, "{what}: a fit a peak, and past the last");
    for (k, w) in efdd.iter().enumerate() {
        let e = v::efdd_view(&a, k + 1);
        let at = format!("{what}: EFDD {}", k + 1);
        curve(&format!("{at}'s near"), &e.near, &w["near"], RTOL);
        curve(&format!("{at}'s bell"), &e.bell, &w["bell"], RTOL);
        assert_eq!(e.role, w["role"].as_str().unwrap(), "{at}'s role");
        thinned(
            &format!("{at}'s correlation"),
            &e.correlation,
            &w["correlation"],
            7,
            RTOL,
        );
        curve(&format!("{at}'s extremes"), &e.extremes, &w["extremes"], RTOL);
        thinned(&format!("{at}'s envelope"), &e.envelope, &w["envelope"], 7, RTOL);
        close(&format!("{at}'s span"), &[e.span], &[number(&w["span"])], RTOL);
        text(&format!("{at}'s note"), &e.note, &w["note"]);
    }

    let s = v::ssi_view(run, &a, ssi.as_ref());
    let w = &want["ssi"];
    close(&format!("{what}: SSI's exact"), &s.exact, &flat(&w["exact"]), STORED);
    text(&format!("{what}: SSI's note"), &s.note, &w["note"]);
    match (&ssi, w["poles"].as_array()) {
        (None, None) => {}
        (Some(fit), Some(poles)) => {
            let want_poles: Vec<(usize, usize)> = poles
                .iter()
                .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
                .collect();
            assert_eq!(fit.poles, want_poles, "{what}: SSI's poles");
        }
        _ => panic!("{what}: an SSI fit here and not in the Python's"),
    }
    match (&s.diagram, w["diagram"].is_null()) {
        (None, true) => {}
        (Some(d), false) => check_stabilization(&format!("{what}: SSI"), d, &w["diagram"]),
        _ => panic!("{what}: a stabilization diagram here and not in the Python's"),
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
        let chunk = number(&case["inputs"]["chunk"]);
        let out = &case["outputs"];
        let mut run = live(&s, SEED).unwrap();
        run.advance(chunk, MAX_STEPS);
        check_panels(&format!("{name}, first"), &mut run, &out["first"], None, None);
        let mut chunks = 1;
        while run.spectra().is_none_or(|sp| sp.blocks < 2) {
            run.advance(chunk, MAX_STEPS);
            chunks += 1;
        }
        assert_eq!(chunks, out["early_chunks"].as_u64().unwrap(), "{name}: two blocks in");
        check_panels(&format!("{name}, early"), &mut run, &out["early"], None, None);
        while !run.done() {
            run.advance(chunk, MAX_STEPS);
            chunks += 1;
        }
        assert_eq!(chunks, out["chunks"].as_u64().unwrap(), "{name}: the run's length");
        close(&format!("{name}: t"), &[run.t], &[number(&out["t"])], STORED);
        check_panels(&format!("{name}, late"), &mut run, &out["late"], None, None);
        if let Some(p) = out.get("picked") {
            let peaks = flat(&p["peaks"]);
            let poles: Vec<(usize, f64)> = p["poles"]
                .as_array()
                .unwrap()
                .iter()
                .map(|q| (q[0].as_u64().unwrap() as usize, number(&q[1])))
                .collect();
            check_panels(&format!("{name}, picked"), &mut run, p, Some(&peaks), Some(&poles));
        }
    }
}

#[test]
fn a_trial_resolves_its_machine_on_the_chain() {
    use vib_models::chain::ChainSystem;
    use vib_models::modal::modal_analysis;
    use vib_models::oma_trials::resolve;
    let chain = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    let f: Vec<f64> = modal_analysis(&chain)
        .unwrap()
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .collect();
    for (machine, want) in [("between", (f[0] + f[1]) / 2.0), ("near", 1.02 * f[1])] {
        let s = OmaState {
            machine: machine.into(),
            sensors: vec![-1, 0, 4],
            block: 3000,
            forces: 9,
            ..OmaState::default()
        };
        let r = resolve(&s, &chain);
        assert!((r.machine_hz - want).abs() <= 5e-4, "{machine}: {}", r.machine_hz);
        assert!(r.machine.is_empty(), "worked out once");
        assert_eq!(r.sensors, vec![0, 3], "from the end, wrapped, sorted, once each");
        assert_eq!(r.block, 2048, "the nearest block");
        assert_eq!(r.forces, 4, "at most the last mass");
    }
}
