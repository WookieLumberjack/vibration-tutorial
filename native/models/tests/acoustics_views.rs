//! Vibro-acoustics' state and panels against the Python's (`tests/golden/acoustics_views.json`; `tests/golden.py`'s
//! `acoustics_views` says what it holds): every panel at rest, landed under the shaker, moved on, and landed under
//! sound; the tabs' curves for a glass panel.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::acoustics_trials::{AcousticsState, configure, live, panel, sweep};
use vib_models::acoustics_views::{
    Envelope, curve_freqs, free_body, panel_drawing, radiation_curves, radiation_view, readout, sea_curves, sea_view,
    slice_drawing, trace, transmission_curves, transmission_view,
};
use vib_models::live_acoustics::{Kind, LiveAcoustics};
use vib_models::plot::Curve;

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // a run of exact steps and least-squares fits, against NumPy's

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "acoustics_views.json",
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

/// Each value within `rtol` of the largest of `want` (NaN where the Python's is).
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
        assert!(
            (g - w).abs() <= rtol.max(FIGURES) * scale,
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn line(what: &str, c: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}: x"), &c.x, &flat(&want[0]), rtol);
    close(&format!("{what}: y"), &c.y, &flat(&want[1]), rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn every(v: &[f64], n: usize) -> Vec<f64> {
    v.iter().step_by(n).copied().collect()
}

fn option(got: Option<f64>, want: &Value) -> Vec<f64> {
    assert_eq!(got.is_some(), !want.is_null(), "present or not");
    got.into_iter().collect()
}

fn panels(what: &str, run: &LiveAcoustics, env: &Envelope, field: Option<&[Vec<faer::c64>]>, hz: f64, w: &Value) {
    close(&format!("{what}: t"), &[run.t], &[number(&w["t"])], 1e-12);
    let pd = panel_drawing(run);
    close(
        &format!("{what}: panel"),
        &every(&pd.u, 29),
        &flat(&w["panel"]["u"]),
        RUN,
    );
    close(
        &format!("{what}: peak"),
        &[pd.peak],
        &[number(&w["panel"]["peak"])],
        RUN,
    );
    let shaker: Vec<f64> = pd.shaker.map(|(x, y)| vec![x, y]).unwrap_or_default();
    close(
        &format!("{what}: shaker"),
        &shaker,
        &flat(&w["panel"]["shaker"])
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect::<Vec<_>>(),
        1e-12,
    );
    text(&format!("{what}: kind"), pd.kind.text(), &w["panel"]["kind"]);
    let sd = slice_drawing(run, field, hz);
    let ws = &w["slice"];
    close(&format!("{what}: slice x"), &sd.x, &flat(&ws["x"]), 1e-12);
    close(&format!("{what}: slice z"), &sd.z, &flat(&ws["z"]), 1e-12);
    match &sd.p {
        Some(p) => close(
            &format!("{what}: slice p"),
            &every(&p.concat(), 7),
            &flat(&ws["p"]),
            RUN,
        ),
        None => assert!(ws["p"].is_null(), "{what}: no field yet"),
    }
    close(
        &format!("{what}: slice peak"),
        &[sd.peak, sd.section_peak],
        &[number(&ws["peak"]), number(&ws["section_peak"])],
        RUN,
    );
    line(&format!("{what}: section"), &sd.section, &ws["section"], RUN);
    close(
        &format!("{what}: incoming"),
        &option(sd.incoming, &ws["incoming"]),
        &flat(&ws["incoming"])
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect::<Vec<_>>(),
        1e-12,
    );
    text(&format!("{what}: caption"), &sd.caption, &ws["caption"]);
    let fb = free_body(run, None, None);
    let arrows = w["free_body"]["arrows"].as_array().unwrap();
    for (a, want) in fb.arrows.iter().zip(arrows) {
        assert_eq!(a.name, want[0].as_str().unwrap());
        close(&format!("{what}: {}", a.name), &[a.value], &[number(&want[1])], RUN);
    }
    close(
        &format!("{what}: net"),
        &[fb.net.value, fb.scale],
        &[number(&w["free_body"]["net"]), number(&w["free_body"]["scale"])],
        RUN,
    );
    let tv = trace(run, env);
    let wt = &w["trace"];
    line(&format!("{what}: trace"), &tv.amplitude, &wt["amplitude"], RUN);
    close(
        &format!("{what}: span"),
        &[tv.span.0, tv.span.1],
        &flat(&wt["span"]),
        1e-12,
    );
    close(&format!("{what}: marks"), &tv.marks, &flat(&wt["marks"]), 1e-12);
    close(
        &format!("{what}: settled"),
        &option(tv.settled_at, &wt["settled_at"]),
        &flat(&wt["settled_at"])
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect::<Vec<_>>(),
        1e-12,
    );
    text(&format!("{what}: readout"), &readout(run), &w["readout"]);
    let rv = radiation_view(run);
    line(&format!("{what}: σ now"), &rv.current, &w["radiation"]["current"], RUN);
    line(
        &format!("{what}: σ before"),
        &rv.earlier,
        &w["radiation"]["earlier"],
        RUN,
    );
    close(
        &format!("{what}: f_c"),
        &[rv.fc],
        &[number(&w["radiation"]["fc"])],
        1e-12,
    );
    text(&format!("{what}: radiation's note"), &rv.note, &w["radiation"]["note"]);
    let tr = transmission_view(run);
    line(
        &format!("{what}: TL now"),
        &tr.current,
        &w["transmission"]["current"],
        RUN,
    );
    line(
        &format!("{what}: TL before"),
        &tr.earlier,
        &w["transmission"]["earlier"],
        RUN,
    );
    close(
        &format!("{what}: coincidence"),
        &option(tr.coincidence, &w["transmission"]["coincidence"]),
        &flat(&w["transmission"]["coincidence"])
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect::<Vec<_>>(),
        1e-12,
    );
    text(
        &format!("{what}: transmission's note"),
        &tr.note,
        &w["transmission"]["note"],
    );
    let sv = sea_view(run);
    for (name, c) in [
        ("eta_current", &sv.eta_current),
        ("eta_earlier", &sv.eta_earlier),
        ("power_in", &sv.power_in),
        ("radiated", &sv.radiated),
    ] {
        line(&format!("{what}: {name}"), c, &w["sea"][name], RUN);
    }
    text(&format!("{what}: SEA's note"), &sv.note, &w["sea"]["note"]);
}

#[test]
fn the_panels_are_the_pythons() {
    let g = fixture();
    let s = AcousticsState::default();
    let mut run = live(&s);
    let mut env = Envelope::default();
    panels("rest", &run, &env, None, 0.0, &g["rest"]);
    while !run.landed && run.t < 3.0 {
        run.advance(0.002);
        env.sample(&run);
    }
    let field = run.slice(None);
    let hz = run.landed_hz;
    panels("landed", &run, &env, Some(&field), hz, &g["landed"]);
    let s2 = AcousticsState {
        freq: 630.0,
        ..s.clone()
    };
    configure(&mut run, &s2);
    run.advance(0.002);
    env.sample(&run);
    panels("moved", &run, &env, Some(&field), 500.0, &g["moved"]);
    let s3 = AcousticsState {
        kind: Kind::Sound,
        angle: 45.0,
        freq: 2000.0,
        thickness: 6.0,
        material: "Aluminum".into(),
        ..s2
    };
    configure(&mut run, &s3);
    while !run.landed && run.t < 6.0 {
        run.advance(0.002);
        env.sample(&run);
    }
    panels("sound", &run, &env, None, 0.0, &g["sound"]);

    let c = &g["curves"];
    let glass = panel(&AcousticsState {
        material: "Glass".into(),
        thickness: 8.0,
        loss: 0.02,
        ..s
    });
    close("f", &curve_freqs(), &flat(&c["f"]), 1e-12);
    let (maid, wave) = radiation_curves(&glass);
    close("Maidanik", &maid, &flat(&c["maidanik"]), 1e-12);
    close("the infinite plate", &wave, &flat(&c["wave"]), 1e-12);
    let (mass, oblique, field) = transmission_curves(&glass, 30.0);
    close("mass law", &mass, &flat(&c["mass"]), 1e-12);
    close("oblique", &oblique, &flat(&c["oblique"]), 1e-10);
    close("field", &field, &flat(&c["field"]), 1e-10);
    let (eta_rad, p_inf, w_sea) = sea_curves(&glass);
    close("η_rad", &eta_rad, &flat(&c["eta_rad"]), 1e-12);
    close("P∞", &[p_inf], &[number(&c["p_inf"])], 1e-12);
    close("SEA's sound", &w_sea, &flat(&c["w_sea"]), 1e-12);
    close("the sweep", &sweep(), &flat(&g["sweep"]), 1e-12);
}
