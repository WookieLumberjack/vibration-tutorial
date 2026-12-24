//! `live_acoustics` against the Python's (`tests/golden/live_acoustics.json`; `tests/golden.py`'s `live_acoustics`
//! says what it holds): four panels' mode counts; the opening panel shaken until a point lands, its slice and steady
//! phasors; the loss factor and then the thickness changed as it runs; sound until a point lands; a reset.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::live_acoustics::{Drive, Kind, LiveAcoustics, Panel, Point, first_mode, mode_count, pace};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // a run of exact steps and least-squares fits, against NumPy's

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_acoustics.json",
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
        _ => vec![number(v)],
    }
}

/// Each value within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol.max(FIGURES) * scale,
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn complex(what: &str, got: &[c64], want: &Value, rtol: f64) {
    let mut both: Vec<f64> = got.iter().map(|z| z.re).collect();
    both.extend(got.iter().map(|z| z.im));
    let mut want_both = flat(&want["re"]);
    want_both.extend(flat(&want["im"]));
    close(what, &both, &want_both, rtol);
}

fn every<T: Copy>(v: &[T], n: usize) -> Vec<T> {
    v.iter().step_by(n).copied().collect()
}

fn point(what: &str, p: &Point, want: &Value) {
    for (name, got) in [
        ("freq_hz", p.freq_hz),
        ("v2", p.v2),
        ("radiated", p.radiated),
        ("sigma", p.sigma),
        ("eta_rad", p.eta_rad),
        ("power_in", p.power_in),
        ("dissipated", p.dissipated),
        ("level", p.level()),
    ] {
        close(&format!("{what}: {name}"), &[got], &[number(&want[name])], RUN);
    }
    match &want["tl"] {
        Value::Null => assert!(p.tl.is_nan(), "{what}: no TL for a shaker"),
        tl => close(&format!("{what}: TL"), &[p.tl], &[number(tl)], RUN),
    }
}

fn until_landed(run: &mut LiveAcoustics, most: f64) -> f64 {
    while !run.landed && run.t < most {
        run.advance(0.002);
    }
    run.t
}

#[test]
fn the_panel_runs_as_the_pythons() {
    let g = fixture();
    let panels = [
        Panel::default(),
        Panel {
            a: 0.9,
            b: 0.7,
            thickness: 0.006,
            material: "Aluminum".into(),
            loss: 0.02,
        },
        Panel {
            a: 0.5,
            b: 0.5,
            thickness: 0.004,
            material: "Glass".into(),
            loss: 0.005,
        },
        Panel {
            a: 1.2,
            b: 0.3,
            thickness: 0.001,
            material: "Steel".into(),
            loss: 0.01,
        },
    ];
    for (p, w) in panels.iter().zip(g["panels"].as_array().unwrap()) {
        assert_eq!(mode_count(&p.plate()) as f64, number(&w["count"]), "{p:?}: modes");
        close("first mode", &[first_mode(p)], &[number(&w["first"])], 1e-12);
        close("pace", &[pace(p, &Drive::default())], &[number(&w["pace"])], 1e-12);
    }

    let mut run = LiveAcoustics::new(Panel::default(), Drive::default());
    let o = &g["opening"];
    assert_eq!(run.modes() as f64, number(&o["count"]));
    let m: Vec<f64> = run.m[..30].iter().map(|v| *v as f64).collect();
    let n: Vec<f64> = run.n[..30].iter().map(|v| *v as f64).collect();
    assert_eq!(m, flat(&o["m"]), "the modes' m");
    assert_eq!(n, flat(&o["n"]), "the modes' n");
    close("norm", &[run.norm], &[number(&o["norm"])], 1e-12);

    run.set_drive(Drive {
        freq_hz: 300.0,
        ..run.drive
    });
    close("settle", &[run.settle_time()], &[number(&g["settle"])], 1e-12);
    let s = &g["shaker"];
    let at = until_landed(&mut run, 3.0);
    close("shaker: landed at", &[at], &[number(&s["landed_at"])], 1e-12);
    point("shaker", run.recorder.points.last().unwrap(), &s["point"]);
    close("weights", &every(&run.probe_weights(), 17), &flat(&s["weights"]), 1e-12);
    let (xs, zs) = run.slice_axes(run.drive.freq_hz);
    close("slice's x", &xs, &flat(&s["axes"][0]), 1e-12);
    close("slice's z", &zs, &flat(&s["axes"][1]), 1e-12);
    let landed = run.landed_phasors.clone().unwrap();
    complex("slice", &every(&run.slice(Some(&landed)).concat(), 4), &s["slice"], RUN);
    complex("steady", &every(&run.steady_phasors(), 13), &s["steady"], 1e-10);
    complex("phasors", &every(&landed, 13), &s["phasors"], RUN);

    for _ in 0..20 {
        run.advance(0.002);
    }
    run.set_panel(Panel {
        loss: 0.03,
        ..run.panel.clone()
    });
    let l = &g["loss"];
    close("loss: t", &[run.t], &[number(&l["t"])], 1e-12);
    close("loss: shape", &every(&run.shape(), 37), &flat(&l["shape"]), RUN);
    assert!(!run.landed, "the measurement starts again");
    close("loss: edits", &run.edits, &flat(&l["edits"]), 1e-12);

    for _ in 0..10 {
        run.advance(0.002);
    }
    run.set_panel(Panel {
        thickness: 0.004,
        ..run.panel.clone()
    });
    let t = &g["thicker"];
    assert_eq!(run.modes() as f64, number(&t["count"]), "rebuilt");
    close("thicker: shape", &every(&run.shape(), 37), &flat(&t["shape"]), RUN);
    close("thicker: θ", &[run.theta(run.t)], &[number(&t["theta"])], 1e-12);
    close("thicker: edits", &run.edits, &flat(&t["edits"]), 1e-12);
    for _ in 0..10 {
        run.advance(0.002);
    }
    close("thicker: later", &every(&run.shape(), 37), &flat(&t["later"]), RUN);

    run.set_drive(Drive {
        kind: Kind::Sound,
        freq_hz: 800.0,
        angle: 30.0,
        ..run.drive
    });
    let w = &g["sound"];
    let at = until_landed(&mut run, 3.0);
    close("sound: landed at", &[at], &[number(&w["landed_at"])], 1e-12);
    point("sound", run.recorder.points.last().unwrap(), &w["point"]);
    close("mean shapes", &every(&run.mean_shapes(), 17), &flat(&w["mean"]), 1e-12);
    assert_eq!(run.recorder.points.len() as f64, number(&w["points"]));
    assert_eq!(run.recorder.current(&run.key()).len() as f64, number(&w["current"]));

    run.reset();
    assert_eq!(run.t, 0.0);
    assert_eq!(
        run.recorder.points.len() as f64,
        number(&g["reset"]["points"]),
        "the points kept"
    );
    assert!(!run.landed);
}
