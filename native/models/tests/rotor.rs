//! Rotor stability's rotors against the Python's numbers (`tests/golden/rotor_model.json`; `tests/golden.py` says
//! what it holds): the matrices, the speed-dependent stiffness and damping (oil films too), gravity's load and
//! sag, the shaft's shape, the whirl modes, the Campbell diagram and the onset.

use std::path::PathBuf;

use faer::{Mat, c64};
use serde_json::Value;
use vib_models::fluid_bearing::JournalBearing;
use vib_models::rotor_modes::{campbell, stability_onset, stability_presets, whirl_modes};
use vib_models::rotor_system::{Bearing, RotorSystem, Seal, Stator};

const RTOL: f64 = 1e-6;

fn fixture(name: &str) -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        &format!("{name}.json"),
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

/// Every number in a nested list, flattened.
fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

fn mat(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0_f64, |m, w| m.max(w.abs()));
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = (f.is_nan() && w.is_nan()) || f == w || (f - w).abs() <= RTOL * scale;
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

/// Whirl ratios, in [-1, 1], to 1e-5 of 1: near 0 on anisotropic supports their own scale would be round-off's,
/// and a mode of a close pair there (the overhung rotor's journal modes at rest, 0.2 % apart, the eigenvectors'
/// condition 4e4) has its shape, so its whirl, to about 1e-6 from either solver.
fn whirl_close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!((f - w).abs() <= 1e-5, "{what}[{i}]: {f} against {w}");
    }
}

fn opt(v: &Value) -> Option<&Value> {
    if v.is_null() { None } else { Some(v) }
}

fn bearing(v: &Value) -> Bearing {
    let f = |k: &str| number(&v[k]);
    Bearing {
        kx: f("kx"),
        ky: f("ky"),
        cx: f("cx"),
        cy: f("cy"),
        mass: f("mass"),
        kxy: f("kxy"),
        swirl: f("swirl"),
        kyx: opt(&v["kyx"]).map(number),
        cxy: f("cxy"),
        cyx: f("cyx"),
        film: opt(&v["film"]).map(|j| JournalBearing {
            length: number(&j["length"]),
            diameter: number(&j["diameter"]),
            clearance: number(&j["clearance"]),
            viscosity: number(&j["viscosity"]),
            load: number(&j["load"]),
        }),
    }
}

/// The Python's `RotorSystem`, from its plain form.
fn system(v: &Value) -> RotorSystem {
    let f = |k: &str| number(&v[k]);
    RotorSystem {
        length: f("length"),
        diameter: f("diameter"),
        youngs: f("youngs"),
        position: f("position"),
        disc_mass: f("disc_mass"),
        ip: f("ip"),
        id: f("id"),
        bearing_a: bearing(&v["bearing_a"]),
        bearing_b: bearing(&v["bearing_b"]),
        unbalance: f("unbalance"),
        unbalance_angle: f("unbalance_angle"),
        internal_damping: f("internal_damping"),
        gravity: f("gravity"),
        asymmetry: f("asymmetry"),
        asymmetry_angle: f("asymmetry_angle"),
        nonlinear_films: v["nonlinear_films"].as_bool().unwrap(),
        stator: opt(&v["stator"]).map(|s| Stator {
            clearance: number(&s["clearance"]),
            stiffness: number(&s["stiffness"]),
            damping: number(&s["damping"]),
            friction: number(&s["friction"]),
            offset: number(&s["offset"]),
            offset_angle: number(&s["offset_angle"]),
        }),
        seal: opt(&v["seal"]).map(|s| Seal {
            k: number(&s["k"]),
            c: number(&s["c"]),
            kxy: number(&s["kxy"]),
            swirl: number(&s["swirl"]),
        }),
    }
}

fn rotors() -> Vec<(String, RotorSystem, Value, Value)> {
    let cases = fixture("rotor_model")["cases"].as_object().unwrap().clone();
    cases
        .into_iter()
        .filter(|(name, _)| name != "presets")
        .map(|(name, c)| {
            let s = system(&c["inputs"]["system"]);
            s.check().unwrap_or_else(|e| panic!("{name}: {e}"));
            (name, s, c["inputs"].clone(), c["outputs"].clone())
        })
        .collect()
}

#[test]
fn the_presets_are_the_pythons() {
    let want = fixture("rotor_model")["cases"]["presets"]["outputs"].clone();
    let cases = fixture("rotor_model")["cases"].clone();
    for (p, w) in stability_presets().iter().zip(want.as_array().unwrap()) {
        assert_eq!(p.name, w["name"].as_str().unwrap());
        assert_eq!(
            (p.top_rpm, p.target_rpm),
            (number(&w["top_rpm"]), number(&w["target_rpm"]))
        );
        let mut kept = system(&cases[p.name]["inputs"]["system"]);
        if let (Some(k), Some(s)) = (kept.stator.as_mut(), p.system.stator) {
            assert!(
                (k.offset_angle - s.offset_angle).abs() < 1e-9,
                "{}: kept to 10 digits",
                p.name
            );
            k.offset_angle = s.offset_angle;
        }
        assert_eq!(p.system, kept, "{}", p.name);
    }
}

#[test]
fn the_matrices_are_the_pythons() {
    for (name, s, inputs, out) in rotors() {
        let (m, c, g, k) = s.matrices();
        for (what, found) in [("M", &m), ("C", &c), ("G", &g), ("K", &k), ("H", &s.circulatory())] {
            close(&mat(found), &flat(&out[what]), &format!("{name}: {what}"));
        }
        let ks: Vec<f64> = s.shaft_stiffness().iter().flatten().copied().collect();
        close(&ks, &flat(&out["shaft_stiffness"]), &format!("{name}: shaft"));
        let (a, b) = s.bearing_loads();
        close(&[a, b], &flat(&out["bearing_loads"]), &format!("{name}: bearing loads"));
        let speeds = flat(&inputs["speeds"]);
        let stiff: Vec<f64> = speeds.iter().flat_map(|&w| mat(&s.stiffness(w))).collect();
        close(&stiff, &flat(&out["stiffness"]), &format!("{name}: K(Ω)"));
        let damp: Vec<f64> = speeds.iter().flat_map(|&w| mat(&s.damping(w))).collect();
        close(&damp, &flat(&out["damping"]), &format!("{name}: C(Ω)"));
        close(
            &mat(&s.stiffness_at(300.0, 0.7)),
            &flat(&out["stiffness_at"]),
            &format!("{name}: K(Ω, φ)"),
        );
        close(
            &mat(&s.state_matrix(300.0)),
            &flat(&out["state_matrix"]),
            &format!("{name}: A(Ω)"),
        );
        let z: Vec<f64> = {
            let (lo, hi) = s.extent();
            (0..7).map(|i| lo + (hi - lo) * i as f64 / 6.0).collect()
        };
        let shape: Vec<f64> = s.shape_matrix(&z).iter().flatten().copied().collect();
        close(&shape, &flat(&out["shape_matrix"]), &format!("{name}: shape"));
    }
}

#[test]
fn gravity_and_the_sag_are_the_pythons() {
    for (name, s, inputs, out) in rotors() {
        let speeds = flat(&inputs["speeds"]);
        let load: Vec<f64> = speeds.iter().flat_map(|&w| s.gravity_load(w)).collect();
        close(&load, &flat(&out["gravity_load"]), &format!("{name}: f_g"));
        let sag: Vec<f64> = speeds.iter().flat_map(|&w| s.static_deflection(w).unwrap()).collect();
        close(&sag, &flat(&out["static_deflection"]), &format!("{name}: q_s"));
        close(
            &s.rest_deflection(0.3).unwrap(),
            &flat(&out["rest_deflection"]),
            &format!("{name}: at rest"),
        );
        if let Some(g) = out.get("gravity_response") {
            let (q0, q2) = s.gravity_response(150.0).unwrap();
            // re and im together, to the scale of the whole vector (an im of round-off isn't to its own scale)
            let parts = |q: &[c64], v: &Value| {
                let found: Vec<f64> = q.iter().flat_map(|c| [c.re, c.im]).collect();
                let want: Vec<f64> = flat(&v["re"])
                    .into_iter()
                    .zip(flat(&v["im"]))
                    .flat_map(|(r, i)| [r, i])
                    .collect();
                close(&found, &want, &format!("{name}: gravity's response"));
            };
            let sag: Vec<f64> = q0.iter().map(|c| c.re).collect();
            close(&sag, &flat(&g["q0"]), &format!("{name}: gravity's mean sag"));
            parts(&q2, &g["q2"]);
        }
    }
}

/// The modes' frequencies, damping and whirl, and each simple mode's shape by its MAC with the Python's.
fn modes_match(found: &vib_models::rotor_modes::WhirlModes, want: &Value, what: &str) {
    let freq = flat(&want["freq_hz"]);
    close(&found.freq_hz, &freq, &format!("{what}: frequencies"));
    close(&found.zeta, &flat(&want["zeta"]), &format!("{what}: ζ"));
    whirl_close(&found.whirl, &flat(&want["whirl"]), &format!("{what}: whirl"));
    let (re, im) = (flat(&want["shapes"]["re"]), flat(&want["shapes"]["im"]));
    for (k, f) in freq.iter().enumerate() {
        let simple = freq
            .iter()
            .enumerate()
            .all(|(j, g)| j == k || (g - f).abs() > 1e-6 * f.abs());
        if !simple {
            continue;
        }
        let w: Vec<c64> = (0..8).map(|i| c64::new(re[8 * k + i], im[8 * k + i])).collect();
        let s = &found.shapes[k];
        let dot: c64 = s.iter().zip(&w).map(|(a, b)| a.conj() * b).sum();
        let norm = |v: &[c64]| v.iter().map(|c| c.norm_sqr()).sum::<f64>();
        let mac = dot.norm_sqr() / (norm(s) * norm(&w));
        assert!(mac > 1.0 - 1e-6, "{what}: mode {k}'s MAC {mac}");
    }
}

#[test]
fn the_whirl_modes_are_the_pythons() {
    let rpm = [100.0, 1000.0, 2500.0];
    for (name, s, _, out) in rotors() {
        for (r, want) in rpm.iter().zip(out["whirl_modes"].as_array().unwrap()) {
            let found = whirl_modes(&s, r * 2.0 * std::f64::consts::PI / 60.0).unwrap();
            modes_match(&found, want, &format!("{name} at {r} rpm"));
        }
        if let Some(want) = out.get("whirl_modes at rest") {
            modes_match(&whirl_modes(&s, 0.0).unwrap(), want, &format!("{name} at rest"));
        }
    }
}

#[test]
fn the_campbell_diagram_and_the_onset_are_the_pythons() {
    for (name, s, inputs, out) in rotors() {
        let top = number(&inputs["omega_max"]);
        let c = campbell(&s, top, 21, 8).unwrap();
        let want = &out["campbell"];
        close(
            &c.freq_hz.concat(),
            &flat(&want["freq_hz"]),
            &format!("{name}: Campbell f"),
        );
        close(&c.zeta.concat(), &flat(&want["zeta"]), &format!("{name}: Campbell ζ"));
        let whirl = if s.periodic() || s.films() {
            c.whirl[1..].concat()
        } else {
            c.whirl.concat()
        };
        whirl_close(&whirl, &flat(&want["whirl"]), &format!("{name}: Campbell whirl"));
        // A pair crossing 1X at one speed (a round rotor's forward and backward whirls) comes in either order:
        // sorted by speed to 9 digits, then whirl, as the fixture is.
        let digits = |w: f64| format!("{w:.8e}").parse::<f64>().unwrap();
        let sorted = |mut c: Vec<[f64; 3]>| {
            c.sort_by(|a, b| (digits(a[0]), a[1]).partial_cmp(&(digits(b[0]), b[1])).unwrap());
            c.concat()
        };
        let crit = sorted(c.criticals.iter().map(|&(w, r, z)| [w, r, z]).collect());
        let kept = sorted(flat(&want["criticals"]).chunks(3).map(|c| [c[0], c[1], c[2]]).collect());
        close(&crit, &kept, &format!("{name}: criticals"));
        let onset = stability_onset(&s, top, 121).unwrap();
        match (onset, out["stability_onset"].as_object()) {
            (None, None) => {}
            (Some(o), Some(w)) => {
                let want = [&w["omega"], &w["freq_hz"], &w["whirl"], &w["end"]].map(number);
                // bisected to 1e-3 rad/s: the speeds to that, the rest as found there
                assert!(
                    (o.omega - want[0]).abs() <= 2e-3,
                    "{name}: onset {} against {}",
                    o.omega,
                    want[0]
                );
                let end_close = (o.end.is_infinite() && want[3].is_infinite()) || (o.end - want[3]).abs() <= 2e-3;
                assert!(end_close, "{name}: end {} against {}", o.end, want[3]);
                close(&[o.freq_hz, o.whirl], &want[1..3], &format!("{name}: onset's mode"));
            }
            (o, w) => panic!("{name}: onset {o:?} against {w:?}"),
        }
    }
}
