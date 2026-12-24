//! Rotor stability's rotors against the Python's numbers (`tests/golden/rotor_model.json`; `tests/golden.py` says
//! what it holds): the matrices, the speed-dependent stiffness and damping (oil films too), gravity's load and
//! sag, the shaft's shape, the whirl modes, the Campbell diagram and the onset; and the Jeffcott rotor page's
//! (`tests/golden/jeffcott_model.json`): a shaft with mass, the 1X load, the steady response, probes and balancing.

use std::path::PathBuf;

use faer::{Mat, c64};
use serde_json::Value;
use vib_models::fluid_bearing::JournalBearing;
use vib_models::magnetic_bearing::MagneticBearing;
use vib_models::rotor_balance::{corrections, influence, influence_matrix};
use vib_models::rotor_modes::{
    campbell, jeffcott_presets, stability_onset, stability_presets, synchronous_response, whirl_modes,
};
use vib_models::rotor_sweep::{DIRECTIONS, phase_degrees, probe, steady_vectors};
use vib_models::rotor_system::{Bearing, Crack, Morton, PlaneWeight, RotorSystem, Seal, Stator};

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

/// As `close`, to a scale given.
fn close_to(found: &[f64], want: &[f64], scale: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!(
            (f - w).abs() <= RTOL * scale,
            "{what}[{i}]: {f} against {w} (of {scale})"
        );
    }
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
        magnet: opt(&v["magnet"]).map(magnet),
    }
}

/// The Python's `MagneticBearing`, from its plain form.
fn magnet(j: &Value) -> MagneticBearing {
    MagneticBearing {
        gap: number(&j["gap"]),
        bias: number(&j["bias"]),
        area: number(&j["area"]),
        turns: number(&j["turns"]) as u32,
        kp: number(&j["kp"]),
        ki: number(&j["ki"]),
        kd: number(&j["kd"]),
        filter_hz: number(&j["filter_hz"]),
        amplifier_hz: number(&j["amplifier_hz"]),
    }
}

fn complex(v: &Value) -> c64 {
    c64::new(number(&v["re"]), number(&v["im"]))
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
        skew: f("skew"),
        skew_angle: f("skew_angle"),
        weights: v["weights"].as_array().unwrap().iter().map(complex).collect(),
        plane_weights: v["plane_weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| PlaneWeight {
                z: number(&p[0]),
                weight: complex(&p[1]),
                disc: p[2].as_bool().unwrap(),
            })
            .collect(),
        gravity: f("gravity"),
        density: f("density"),
        elements: v["elements"].as_u64().unwrap() as usize,
        lumped: v["lumped"].as_bool().unwrap(),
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
            thermal_gain: number(&s["thermal_gain"]),
            thermal_lag: number(&s["thermal_lag"]),
        }),
        seal: opt(&v["seal"]).map(|s| Seal {
            k: number(&s["k"]),
            c: number(&s["c"]),
            kxy: number(&s["kxy"]),
            swirl: number(&s["swirl"]),
        }),
        crack: opt(&v["crack"]).map(|c| Crack {
            position: number(&c["position"]),
            depth: number(&c["depth"]),
            angle: number(&c["angle"]),
            breathing: c["breathing"].as_bool().unwrap(),
            compliance: opt(&c["compliance"]).map(|p| (number(&p[0]), number(&p[1]))),
        }),
        morton: opt(&v["morton"]).map(|m| Morton {
            gain: number(&m["gain"]),
            reference_rpm: number(&m["reference_rpm"]),
            lag: number(&m["lag"]),
            time_constant: number(&m["time_constant"]),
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
        let ks = mat(&s.shaft_stiffness());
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
        let shape: Vec<f64> = s.shape_matrix(&z).concat();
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
        let s = &found.shapes[k];
        let n = s.len();
        let w: Vec<c64> = (0..n).map(|i| c64::new(re[n * k + i], im[n * k + i])).collect();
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

/// Each live run of the fixture, run by its script as the Python ran it (`_live`).
fn live_run(inputs: &Value) -> vib_models::live_rotor::LiveRotor {
    use vib_models::live_rotor::LiveRotor;
    let s = system(&inputs["system"]);
    let mut live = LiveRotor::new(s, 0.0).unwrap();
    live.trip = opt(&inputs["trip"]).map(number);
    live.watch_spectra();
    live.set_ramp(number(&inputs["ramp"]));
    live.set_speed(number(&inputs["rpm"]));
    for step in inputs["script"].as_array().unwrap() {
        if let Some(frames) = step.as_u64() {
            for _ in 0..frames {
                live.advance(1.0 / 60.0).unwrap();
            }
            continue;
        }
        match step[0].as_str().unwrap() {
            "tap" => live.tap(),
            "hand" => live.hand(c64::new(number(&step[1]["re"]), number(&step[1]["im"]))),
            "speed" => live.set_speed(number(&step[1])),
            "system" => live.set_system(system(&step[1])).unwrap(),
            other => panic!("a step {other}"),
        }
    }
    live
}

#[test]
fn the_live_runs_are_the_pythons() {
    let cases = fixture("rotor_live")["cases"].as_object().unwrap().clone();
    for (name, c) in cases {
        live_matches(&name, &c);
    }
}

/// A live run replayed, its record, decays, sweeps, edits and waterfall against the Python's.
fn live_matches(name: &str, c: &Value) -> vib_models::live_rotor::LiveRotor {
    {
        let live = live_run(&c["inputs"]);
        let out = &c["outputs"];
        let every = out["every"].as_u64().unwrap() as usize;
        assert_eq!(live.tripped, out["tripped"].as_bool().unwrap(), "{name}: tripped");
        let t: Vec<f64> = live.record.t.iter().step_by(every).copied().collect();
        close(&t, &flat(&out["t"]), &format!("{name}: t"));
        let want = out["columns"].as_array().unwrap();
        // column by column, each to its group's scale (the stations and slopes, the forces): a force that's
        // round-off alone (the cross-coupled push of a rotor with none) to the forces' scale
        let group = |c: usize| match c {
            0 | 1 => c..c + 1,
            // the disk's slopes with the stations: at midspan it doesn't tilt, and they're round-off
            2..12 => 2..12,
            _ => 12..vib_models::live_rotor::N_COLUMNS,
        };
        for col in 0..vib_models::live_rotor::N_COLUMNS {
            let scale = want
                .iter()
                .flat_map(|r| group(col).map(move |g| number(&r[g]).abs()))
                .fold(0.0_f64, f64::max);
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[col]).collect();
            let mut kept: Vec<f64> = want.iter().map(|r| number(&r[col])).collect();
            if col == 1 {
                // the mark's angle, mod 2π: the same angle either side of the wrap
                let tau = 2.0 * std::f64::consts::PI;
                for (k, f) in kept.iter_mut().zip(&found) {
                    *k = f + ((*k - f + 0.5 * tau).rem_euclid(tau) - 0.5 * tau);
                }
            }
            // Bouncing on the ring (½X) amplifies the round-off between SciPy's FOH exponential and the
            // kernels': 2e-6 of the scale by 2 s.
            let scale = if name == "partial rub" { 100.0 * scale } else { scale };
            close_to(&found, &kept, scale, &format!("{name}: column {col}"));
        }
        let decays = out["decays"].as_array().unwrap();
        assert_eq!(live.decays.len(), decays.len(), "{name}: decays");
        for (d, w) in live.decays.iter().zip(decays) {
            close(
                &[d.rpm, d.hz, d.zeta],
                &[&w["rpm"], &w["hz"], &w["zeta"]].map(number),
                &format!("{name}: decay"),
            );
            assert_eq!(d.rotor as u64, w["rotor"].as_u64().unwrap());
        }
        let stale: Vec<bool> = out["stale"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let found: Vec<bool> = live.sweeps.iter().map(|s| s.stale).collect();
        assert_eq!(found, stale, "{name}: stale");
        close(&live.edits, &flat(&out["edits"]), &format!("{name}: edits"));
        let wf = live.waterfall.as_ref().unwrap();
        close(
            &wf.freqs,
            &flat(&out["waterfall"]["freqs"]),
            &format!("{name}: waterfall's frequencies"),
        );
        assert_eq!(
            wf.blocks.len() as u64,
            out["waterfall"]["count"].as_u64().unwrap(),
            "{name}: blocks"
        );
        let blocks = out["waterfall"]["blocks"].as_array().unwrap();
        for (b, w) in wf.blocks[wf.blocks.len() - blocks.len()..].iter().zip(blocks) {
            close(
                &[b.t, b.omega, b.rise],
                &[&w["t"], &w["omega"], &w["rise"]].map(number),
                &format!("{name}: block"),
            );
            let amps: Vec<f64> = b.amps.iter().map(|a| f64::from(*a)).collect();
            close(&amps, &flat(&w["amps"]), &format!("{name}: block's spectrum"));
        }
        live
    }
}

fn plain_c(v: &Value) -> Vec<f64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .flat_map(|(r, i)| [r, i])
        .collect()
}

fn mat_c(m: &Mat<c64>) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).flat_map(move |j| [m[(i, j)].re, m[(i, j)].im]))
        .collect()
}

#[test]
fn the_crack_and_the_bows_are_the_pythons() {
    let f = fixture("rotor_faults");
    let cases = f["cases"].as_object().unwrap();
    let comp = &cases["compliance"];
    let found: Vec<f64> = flat(&comp["inputs"]["depths"])
        .iter()
        .flat_map(|&d| {
            let (o, a) = vib_models::rotor_system::crack_compliance(d);
            [o, a]
        })
        .collect();
    close(&found, &flat(&comp["outputs"]), "crack compliance");
    for (name, c) in cases {
        let out = &c["outputs"];
        if out.get("crack_sign").is_none() {
            continue;
        }
        let s = system(&c["inputs"]["system"]);
        s.check().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            i64::from(s.crack_sign()),
            out["crack_sign"].as_i64().unwrap(),
            "{name}: sign"
        );
        close(
            &[s.crack_opening()],
            &[number(&out["crack_opening"])],
            &format!("{name}: opening"),
        );
        let (o, a) = s.crack_compliances();
        close(
            &[o, a],
            &flat(&out["crack_compliances"]),
            &format!("{name}: compliances"),
        );
        let open: Vec<f64> = [0.0, 1.0, 2.5, 4.0].iter().map(|&p| s.crack_open(p)).collect();
        close(&open, &flat(&out["crack_open"]), &format!("{name}: open"));
        assert_eq!(s.periodic(), out["periodic"].as_bool().unwrap(), "{name}: periodic");
        assert_eq!(s.spacing() as u64, out["spacing"].as_u64().unwrap(), "{name}: spacing");
        assert_eq!(
            s.rotating_frame(),
            out["rotating_frame"].as_bool().unwrap(),
            "{name}: frame"
        );
        if s.density > 0.0 {
            // a massless shaft's mesh is its stations' alone here (exact: it bends as a cubic between them)
            close(&s.reduced().nodes, &flat(&out["nodes"]), &format!("{name}: nodes"));
        }
        close(&mat(&s.matrices().3), &flat(&out["K"]), &format!("{name}: K"));
        let want = out["harmonics"].as_object().unwrap();
        let found = s.harmonics();
        let keys: Vec<String> = found.iter().map(|(k, _)| k.to_string()).collect();
        assert_eq!(keys, want.keys().cloned().collect::<Vec<_>>(), "{name}: harmonics");
        for (k, e) in &found {
            close(&mat_c(e), &plain_c(&want[&k.to_string()]), &format!("{name}: E_{k}"));
        }
        close(
            &mat(&s.stiffness_at(300.0, 0.7)),
            &flat(&out["stiffness_at"]),
            &format!("{name}: K(Ω, φ)"),
        );
        close(
            &s.rest_deflection(0.3).unwrap(),
            &flat(&out["rest_deflection"]),
            &format!("{name}: at rest"),
        );
        let sag: Vec<f64> = flat(&c["inputs"]["speeds"])
            .iter()
            .flat_map(|&w| s.static_deflection(w).unwrap())
            .collect();
        close(&sag, &flat(&out["static_deflection"]), &format!("{name}: q_s"));
        for (odd, key) in [(None, "None"), (Some(true), "True"), (Some(false), "False")] {
            let orders: Vec<f64> = s.harmonic_orders(odd).iter().map(|&k| f64::from(k)).collect();
            assert_eq!(orders, flat(&out["orders"][key]), "{name}: orders {key}");
        }
        close(
            &s.bow_shape(),
            &flat(&out["bow_shape"]),
            &format!("{name}: bow's shape"),
        );
        close(&s.bow_load(), &flat(&out["bow_load"]), &format!("{name}: bow's load"));
        for (stiff, want) in [false, true].iter().zip(out["axis K"].as_array().unwrap()) {
            close(
                &mat(&s.axis_system(*stiff).matrices().3),
                &flat(want),
                &format!("{name}: axis {stiff}"),
            );
        }
        if let Some(g) = out.get("gravity_response") {
            let (q0, q2) = s.gravity_response(150.0).unwrap();
            let sag: Vec<f64> = q0.iter().map(|c| c.re).collect();
            close(&sag, &flat(&g["q0"]), &format!("{name}: gravity's mean sag"));
            let found: Vec<f64> = q2.iter().flat_map(|c| [c.re, c.im]).collect();
            close(&found, &plain_c(&g["q2"]), &format!("{name}: gravity's 2X"));
        }
    }
}

#[test]
fn the_faults_live_runs_are_the_pythons() {
    let f = fixture("rotor_faults");
    for (name, c) in f["cases"].as_object().unwrap() {
        let Some(bows) = c["outputs"].get("bows") else {
            continue;
        };
        live_matches(name, c);
        // the bows after every tenth frame, replayed
        let i = &c["inputs"];
        let mut live = vib_models::live_rotor::LiveRotor::new(system(&i["system"]), 0.0).unwrap();
        live.set_ramp(number(&i["ramp"]));
        live.set_speed(number(&i["rpm"]));
        let mut found = Vec::new();
        for step in i["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    live.advance(1.0 / 60.0).unwrap();
                    found.push(live.sim.thermal_bow + live.sim.film_bow);
                }
            } else {
                live.tap();
            }
        }
        let found: Vec<f64> = found.iter().step_by(10).flat_map(|c| [c.re, c.im]).collect();
        close(&found, &plain_c(bows), &format!("{name}: bows"));
    }
}

/// A Rotor stability state from its plain JSON (`StabilityTrial`).
fn setup(v: &Value) -> vib_models::stability_trials::StabilityTrial {
    let o = |k: &str| opt(&v[k]).map(number);
    vib_models::stability_trials::StabilityTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        preset: v["preset"].as_str().unwrap().into(),
        length: o("length"),
        diameter: o("diameter"),
        position: o("position"),
        disc_mass: o("disc_mass"),
        internal_damping: o("internal_damping"),
        kx: o("kx"),
        ky: o("ky"),
        cx: o("cx"),
        target_rpm: o("target_rpm"),
        top_rpm: o("top_rpm"),
        rotor: opt(&v["rotor"]).map(system),
        seal_c: o("seal_c"),
        seal_swirl: o("seal_swirl"),
        seal_kxy: o("seal_kxy"),
        swirl: o("swirl"),
        element: v["element"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        theory: v["theory"].as_bool().unwrap(),
        log: v["log"].as_bool().unwrap(),
        playback: v["playback"].as_u64().unwrap() as usize,
        ramp: number(&v["ramp"]),
    }
}

/// The two rotors alike, field by field, their numbers to the fixture's 10 digits.
fn same_system(found: &RotorSystem, want: &Value, what: &str) {
    let w = system(want);
    // Their printed forms: the same words, and each number within 1e-9 of its size.
    let split = |r: &RotorSystem| {
        let text = format!("{r:?}");
        let mut words = String::new();
        let mut numbers = Vec::new();
        for token in text.split([' ', ',', '(', ')', '{', '}']) {
            match token.parse::<f64>() {
                Ok(x) => numbers.push(x),
                Err(_) => words.push_str(token),
            }
        }
        (words, numbers)
    };
    let ((fw, fnum), (ww, wnum)) = (split(found), split(&w));
    assert_eq!(fw, ww, "{what}: the rotor's fields");
    for (a, b) in fnum.iter().zip(&wnum) {
        assert!(
            (a - b).abs() <= 1e-9 * b.abs().max(1e-12),
            "{what}: {a} against {b}\n{found:?}\n{w:?}"
        );
    }
}

fn rows(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(flat).collect()
}

fn pair(v: &Value) -> Option<(f64, f64)> {
    opt(v).map(|p| (number(&p[0]), number(&p[1])))
}

#[test]
fn rotor_stabilitys_trials_are_the_pythons() {
    let fx = fixture("stability");
    for t in fx["trials"].as_array().unwrap() {
        let s = setup(&t["setup"]);
        same_system(&s.system(), &t["system"], &s.name);
        close(
            &[s.running_rpm(), s.top()],
            &[number(&t["running_rpm"]), number(&t["top"])],
            &s.name,
        );
    }
    for p in fx["presets"].as_array().unwrap() {
        let s = vib_models::stability_trials::StabilityTrial {
            preset: p["preset"].as_str().unwrap().into(),
            ..Default::default()
        };
        same_system(&s.system(), &p["system"], &s.preset);
        close(&[s.top()], &[number(&p["top"])], &s.preset);
    }
}

/// Every panel at a checkpoint against the Python's (`_stability_views`).
fn views_match(
    session: &vib_models::stability_session::StabilitySession,
    scale: &mut vib_models::free_body::ArrowScale,
    want: &Value,
    what: &str,
) {
    use vib_models::{jeffcott, stability};
    let live = &session.live;
    let top = session.loaded.top();
    close(&[live.t()], &[number(&want["t"])], &format!("{what}: t"));
    let sv = stability::stability(live, top, true).unwrap();
    let w = &want["stability"];
    close(&sv.rpm, &flat(&w["rpm"]), &format!("{what}: points' rpm"));
    close(&sv.zeta, &flat(&w["zeta"]), &format!("{what}: points' ζ"));
    close(&sv.hz, &flat(&w["hz"]), &format!("{what}: points' Hz"));
    let stale: Vec<bool> = w["stale"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_bool().unwrap())
        .collect();
    assert_eq!(sv.stale, stale, "{what}: stale");
    close(
        &sv.theory_rpm,
        &flat(&w["theory_rpm"]),
        &format!("{what}: theory's rpm"),
    );
    let theory = rows(&w["theory_zeta"]);
    assert_eq!(sv.theory_zeta.len(), theory.len(), "{what}: theory's speeds");
    for (i, (f, t)) in sv.theory_zeta.iter().zip(&theory).enumerate() {
        // NaN where a speed has fewer modes, on both sides
        let gaps = |v: &[f64]| v.iter().map(|z| z.is_nan()).collect::<Vec<_>>();
        assert_eq!(gaps(f), gaps(t), "{what}: theory's curves at speed {i}");
        let keep = |v: &[f64]| v.iter().map(|z| if z.is_nan() { 0.0 } else { *z }).collect::<Vec<_>>();
        whirl_close(&keep(f), &keep(t), &format!("{what}: theory's ζ at speed {i}"));
    }
    let forward: Vec<bool> = w["theory_forward"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_bool().unwrap())
        .collect();
    assert_eq!(sv.theory_forward, forward, "{what}: theory's ways");
    for (f, key) in [(sv.onset, "onset"), (sv.stable_again, "stable_again")] {
        match (f, opt(&w[key])) {
            (None, None) => {}
            (Some(f), Some(v)) => assert!((f - number(v)).abs() < 1e-3 * number(v).max(1.0), "{what}: {key}"),
            other => panic!("{what}: {key} {other:?}"),
        }
    }
    assert_eq!(
        stability::readout(live),
        want["readout"].as_str().unwrap(),
        "{what}: readout"
    );
    assert_eq!(
        session.clock(0.5 * live.t()),
        want["clock"].as_str().unwrap(),
        "{what}: clock"
    );
    assert_eq!(
        session.context(&session.loaded.preset),
        want["context"].as_str().unwrap(),
        "{what}: context"
    );
    for (log, key) in [(true, "waterfall_log"), (false, "waterfall_linear")] {
        let wv = stability::waterfall(live, top, log);
        let w = &want[key];
        close(&wv.hz, &flat(&w["hz"]), &format!("{what}: {key} Hz"));
        close(&wv.rpm, &flat(&w["rpm"]), &format!("{what}: {key} rpm"));
        close(&wv.t, &flat(&w["t"]), &format!("{what}: {key} t"));
        assert_eq!(wv.t.len() as u64, w["lines"].as_u64().unwrap(), "{what}: {key} lines");
        let n = wv.amps.len();
        for (f, t) in wv.amps[n.saturating_sub(3)..].iter().zip(rows(&w["amps"])) {
            close(f, &t, &format!("{what}: {key} amps"));
        }
        for (f, t) in wv.heights[n.saturating_sub(3)..].iter().zip(rows(&w["heights"])) {
            close(f, &t, &format!("{what}: {key} heights"));
        }
        close(&[wv.reach], &[number(&w["reach"])], &format!("{what}: {key} reach"));
        match (wv.tallest, pair(&w["tallest"])) {
            (None, None) => {}
            (Some(a), Some(b)) => close(&[a.0, a.1], &[b.0, b.1], &format!("{what}: {key} tallest")),
            other => panic!("{what}: {key} tallest {other:?}"),
        }
    }
    for (name, at) in [("now", None), ("back", Some(0.6 * live.t()))] {
        let b = jeffcott::body(live, at);
        let w = &want[format!("body_{name}").as_str()];
        close(&b.q, &flat(&w["q"]), &format!("{what}: body {name} q"));
        close(
            &[b.phase, b.peak, b.rpm],
            &[&w["phase"], &w["peak"], &w["rpm"]].map(number),
            &format!("{what}: body"),
        );
        assert_eq!(
            b.trails[0].len() as u64,
            w["trail_rows"].as_u64().unwrap(),
            "{what}: trail rows"
        );
        for (tr, wt) in b.trails.iter().zip(w["trails"].as_array().unwrap()) {
            let f: Vec<f64> = tr.iter().step_by(10).flat_map(|(x, y)| [*x, *y]).collect();
            close(&f, &flat(wt), &format!("{what}: trail"));
        }
        let fb = jeffcott::free_body(live, if at.is_none() { Some(&mut *scale) } else { None }, at, false);
        let w = &want[format!("free_body_{name}").as_str()];
        let arrows = w["arrows"].as_array().unwrap();
        assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
        let forces = |a: &vib_models::free_body::Arrow| {
            let d = a.direction.unwrap();
            [a.value * d.0, a.value * d.1]
        };
        let found: Vec<f64> = fb.arrows.iter().chain([&fb.net]).flat_map(forces).collect();
        let kept: Vec<f64> = arrows
            .iter()
            .chain([&w["net"]])
            .flat_map(|a| {
                let v = number(&a["value"]);
                let d = flat(&a["direction"]);
                [v * d[0], v * d[1]]
            })
            .collect();
        close(&found, &kept, &format!("{what}: forces {name}"));
        for (a, wa) in fb.arrows.iter().zip(arrows) {
            assert_eq!(a.name, wa["name"].as_str().unwrap());
            assert_eq!(a.role, wa["role"].as_str().unwrap());
        }
        close(
            &[fb.scale],
            &[number(&w["scale"])],
            &format!("{what}: arrows' scale {name}"),
        );
        let o = fb.outline.as_ref().unwrap();
        let wo = &w["outline"];
        close(&o.lines.concat(), &flat(&wo["lines"]), &format!("{what}: the mark"));
        close(
            &o.circles.concat(),
            &flat(&wo["circles"]),
            &format!("{what}: the disk and heavy spot"),
        );
        let pins: Vec<f64> = o.pins.iter().flat_map(|p| [p.0, p.1]).collect();
        close(&pins, &flat(&wo["pins"]), &format!("{what}: the axis"));
    }
    let st = jeffcott::strip(live, 5.0);
    let w = &want["strip"];
    assert_eq!(st.t.len() as u64, w["rows"].as_u64().unwrap(), "{what}: strip rows");
    let every = |v: &[f64]| v.iter().step_by(10).copied().collect::<Vec<_>>();
    for (f, key) in [(&st.t, "t"), (&st.x, "x"), (&st.y, "y"), (&st.rpm, "rpm")] {
        close(&every(f), &flat(&w[key]), &format!("{what}: strip {key}"));
    }
    close(&st.edits, &flat(&w["edits"]), &format!("{what}: strip edits"));
    let s = &session.system;
    for (e, (boxes, edits)) in want["boxes"]
        .as_array()
        .unwrap()
        .iter()
        .zip(want["edited"].as_array().unwrap())
        .enumerate()
    {
        let found = stability::element_boxes(s, e);
        let boxes = boxes.as_array().unwrap();
        assert_eq!(found.len(), boxes.len(), "{what}: part {e}'s boxes");
        for (i, (b, wb)) in found.iter().zip(boxes).enumerate() {
            assert_eq!(b.label, wb["label"].as_str().unwrap());
            assert_eq!(b.unit, wb["unit"].as_str().unwrap());
            assert_eq!(b.decimals as u64, wb["decimals"].as_u64().unwrap());
            let nums = [b.value, b.scale, b.low, b.high];
            close(
                &nums,
                &[&wb["value"], &wb["scale"], &wb["low"], &wb["high"]].map(number),
                &format!("{what}: box"),
            );
            same_system(
                &stability::edited(s, e, i, 1.5 * b.value + 0.25),
                &edits[i],
                &format!("{what}: edited {e} {i}"),
            );
        }
    }
    let h = jeffcott::hand_force(s, c64::new(0.3, -0.2));
    close(
        &[h.re, h.im],
        &[number(&want["hand"]["re"]), number(&want["hand"]["im"])],
        &format!("{what}: hand"),
    );
}

#[test]
fn rotor_stabilitys_views_and_session_are_the_pythons() {
    use vib_models::stability_session::StabilitySession;
    let fx = fixture("stability");
    let trials: Vec<_> = fx["trials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| setup(&t["setup"]))
        .collect();
    for (name, c) in fx["sessions"].as_object().unwrap() {
        let first = trials[c["trial"].as_u64().unwrap() as usize].clone();
        let mut session = StabilitySession::new(first.clone()).unwrap();
        let mut state = session.load(first).unwrap();
        let mut scale = vib_models::free_body::ArrowScale::new(0.9);
        let checkpoints = c["checkpoints"].as_array().unwrap();
        let mut next = 0;
        for step in c["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    session.advance(1.0 / 60.0).unwrap();
                }
                views_match(&session, &mut scale, &checkpoints[next], &format!("{name} @{next}"));
                next += 1;
                continue;
            }
            match step[0].as_str().unwrap() {
                "tap" => session.tap(),
                "edit" => {
                    let i = |k: usize| step[k].as_u64().unwrap() as usize;
                    session.edit(i(1), i(2), number(&step[3])).unwrap();
                }
                "push" => session.push(number(&step[1]), number(&step[2])),
                "let_go" => session.let_go(),
                "preset" => {
                    let changed = vib_models::stability_trials::StabilityTrial {
                        preset: step[1].as_str().unwrap().into(),
                        ..state.clone()
                    };
                    state = session.preset(&changed).unwrap();
                }
                "speed" => {
                    state.target_rpm = Some(number(&step[1]));
                    session.set_speed(&state);
                }
                "restart" => assert!(session.resume(&state).unwrap(), "{name}: tripped"),
                other => panic!("a step {other}"),
            }
        }
        match (session.handled_at, opt(&c["handled_at"])) {
            (None, None) => {}
            (Some(a), Some(b)) => close(&[a], &[number(b)], &format!("{name}: handled at")),
            other => panic!("{name}: handled at {other:?}"),
        }
        let rotor = session.state(&session.blank()).rotor;
        match (rotor, opt(&c["state_rotor"])) {
            (None, None) => {}
            (Some(r), Some(w)) => same_system(&r, w, &format!("{name}: the state's rotor")),
            other => panic!("{name}: the state's rotor {other:?}"),
        }
    }
}

// ------------------------------------------------------------------ the Jeffcott rotor page's rotors

fn jeffcott_rotors() -> Vec<(String, RotorSystem, Value, Value)> {
    let cases = fixture("jeffcott_model")["cases"].as_object().unwrap().clone();
    cases
        .into_iter()
        .filter(|(name, _)| name != "presets" && name != "balancing")
        .map(|(name, c)| {
            let s = system(&c["inputs"]["system"]);
            s.check().unwrap_or_else(|e| panic!("{name}: {e}"));
            (name, s, c["inputs"].clone(), c["outputs"].clone())
        })
        .collect()
}

fn complexes(v: &Value) -> Vec<c64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .map(|(r, i)| c64::new(r, i))
        .collect()
}

/// Complex values, re and im together to the scale of the whole (an im of round-off isn't to its own scale).
fn close_c(found: &[c64], want: &Value, what: &str) {
    let found: Vec<f64> = found.iter().flat_map(|c| [c.re, c.im]).collect();
    let want: Vec<f64> = complexes(want).iter().flat_map(|c| [c.re, c.im]).collect();
    close(&found, &want, what);
}

#[test]
fn the_jeffcott_presets_are_the_pythons() {
    let want = fixture("jeffcott_model")["cases"]["presets"]["outputs"].clone();
    let cases = fixture("jeffcott_model")["cases"].clone();
    for (p, w) in jeffcott_presets().iter().zip(want.as_array().unwrap()) {
        assert_eq!(p.name, w["name"].as_str().unwrap());
        assert_eq!(
            (p.top_rpm, p.target_rpm),
            (number(&w["top_rpm"]), number(&w["target_rpm"]))
        );
        let mut kept = system(&cases[p.name]["inputs"]["system"]);
        // m R²/2 and m R²/4, kept to 10 digits
        for (k, f) in [(&mut kept.ip, p.system.ip), (&mut kept.id, p.system.id)] {
            assert!((*k - f).abs() <= 1e-9 * f, "{}: kept to 10 digits", p.name);
            *k = f;
        }
        assert_eq!(p.system, kept, "{}", p.name);
    }
}

#[test]
fn the_jeffcott_rotors_matrices_and_loads_are_the_pythons() {
    for (name, s, _, out) in jeffcott_rotors() {
        assert_eq!(s.n_dof() as u64, out["n_dof"].as_u64().unwrap(), "{name}: n_dof");
        close(
            &s.fixed_interface_freqs(),
            &flat(&out["fixed_interface_freqs"]),
            &format!("{name}: the shaft's modes"),
        );
        let (m, c, g, k) = s.matrices();
        for (what, found) in [("M", &m), ("C", &c), ("G", &g), ("K", &k), ("H", &s.circulatory())] {
            close(&mat(found), &flat(&out[what]), &format!("{name}: {what}"));
        }
        close(
            &mat(&s.shaft_stiffness()),
            &flat(&out["shaft_stiffness"]),
            &format!("{name}: shaft"),
        );
        close(
            &mat(&s.plane_mass()),
            &flat(&out["plane_mass"]),
            &format!("{name}: plane mass"),
        );
        close_c(
            &[s.mass_unbalance()],
            &out["mass_unbalance"],
            &format!("{name}: unbalance"),
        );
        close_c(
            &[s.couple_unbalance()],
            &out["couple_unbalance"],
            &format!("{name}: couple"),
        );
        for (i, (w, a)) in [(100.0, 0.0), (300.0, 50.0)].into_iter().enumerate() {
            close_c(
                &s.rotating_load(w, a),
                &out["rotating_load"][i],
                &format!("{name}: 1X load at {w}"),
            );
        }
        let z: Vec<f64> = {
            let (lo, hi) = s.extent();
            (0..9).map(|i| lo + (hi - lo) * i as f64 / 8.0).collect()
        };
        close(
            &s.shape_matrix(&z).concat(),
            &flat(&out["shape_matrix"]),
            &format!("{name}: shape"),
        );
        let (a, b) = s.bearing_loads();
        close(&[a, b], &flat(&out["bearing_loads"]), &format!("{name}: bearing loads"));
        close(
            &s.gravity_load(0.0),
            &flat(&out["gravity_load"]),
            &format!("{name}: f_g"),
        );
        close(
            &s.static_deflection(0.0).unwrap(),
            &flat(&out["static_deflection"]),
            &format!("{name}: q_s"),
        );
        close(
            &mat(&s.state_matrix(300.0)),
            &flat(&out["state_matrix"]),
            &format!("{name}: A(Ω)"),
        );
    }
}

#[test]
fn the_jeffcott_rotors_whirl_is_the_pythons() {
    for (name, s, inputs, out) in jeffcott_rotors() {
        for (r, want) in [0.0, 1000.0, 3000.0].iter().zip(out["whirl_modes"].as_array().unwrap()) {
            let found = whirl_modes(&s, r * 2.0 * std::f64::consts::PI / 60.0).unwrap();
            modes_match(&found, want, &format!("{name} at {r} rpm"));
        }
        let top = number(&inputs["omega_max"]);
        let c = campbell(&s, top, 21, 8).unwrap();
        let want = &out["campbell"];
        close(
            &c.freq_hz.concat(),
            &flat(&want["freq_hz"]),
            &format!("{name}: Campbell f"),
        );
        close(&c.zeta.concat(), &flat(&want["zeta"]), &format!("{name}: Campbell ζ"));
        whirl_close(
            &c.whirl.concat(),
            &flat(&want["whirl"]),
            &format!("{name}: Campbell whirl"),
        );
        let digits = |w: f64| format!("{w:.8e}").parse::<f64>().unwrap();
        let sorted = |mut c: Vec<[f64; 3]>| {
            c.sort_by(|a, b| (digits(a[0]), a[1]).partial_cmp(&(digits(b[0]), b[1])).unwrap());
            c.concat()
        };
        let crit = sorted(c.criticals.iter().map(|&(w, r, z)| [w, r, z]).collect());
        let kept = sorted(flat(&want["criticals"]).chunks(3).map(|c| [c[0], c[1], c[2]]).collect());
        close(&crit, &kept, &format!("{name}: criticals"));
    }
}

#[test]
fn the_jeffcott_rotors_steady_response_and_probes_are_the_pythons() {
    for (name, s, inputs, out) in jeffcott_rotors() {
        let sweep = flat(&inputs["sweep"]);
        let every: Vec<f64> = sweep.iter().step_by(6).copied().collect();
        let q = synchronous_response(&s, &every).unwrap();
        close_c(
            &q.concat(),
            &out["synchronous_response"],
            &format!("{name}: 1X response"),
        );
        let vectors = steady_vectors(&s, &sweep).unwrap();
        for d in DIRECTIONS {
            for k in 0..4 {
                let at: Vec<(c64, c64)> = vectors.iter().map(|v| v[k]).collect();
                let read = probe(&at, d);
                close_c(&read, &out["probes"][d][k], &format!("{name}: {d} at station {k}"));
                // the phase where the reading is more than round-off (a probe at a node reads nothing)
                let big = read.iter().map(|c| c.norm()).fold(0.0, f64::max);
                let found = phase_degrees(&read, None);
                let want = flat(&out["phases"][d][k]);
                for (i, (f, w)) in found.iter().zip(&want).enumerate() {
                    if read[i].norm() > 1e-6 * big {
                        assert!(
                            (f - w).abs() < 1e-4,
                            "{name}: {d} at station {k}, phase {i}: {f} against {w}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn balancing_is_the_pythons() {
    let out = fixture("jeffcott_model")["cases"]["balancing"]["outputs"].clone();
    let one = &out["single"];
    let (found, run, trial) = (
        complexes(&one["found"]),
        complexes(&one["run"]),
        complexes(&one["trial"])[0],
    );
    let alpha: Vec<c64> = (0..2).map(|k| influence(found[k], run[k], trial).unwrap()).collect();
    close_c(&alpha, &one["alpha"], "single plane: α");
    let a = Mat::from_fn(2, 1, |i, _| alpha[i]);
    close_c(
        &corrections(&found, &a, c64::new(0.0, 0.0)).unwrap(),
        &one["correction"],
        "single plane: W",
    );
    let two = &out["two"];
    let found = complexes(&two["found"]);
    let runs: Vec<Vec<c64>> = two["runs"]["re"]
        .as_array()
        .unwrap()
        .iter()
        .zip(two["runs"]["im"].as_array().unwrap())
        .map(|(r, i)| flat(r).into_iter().zip(flat(i)).map(|(r, i)| c64::new(r, i)).collect())
        .collect();
    let trials = complexes(&two["trials"]);
    let alpha = influence_matrix(&found, &runs, &trials).unwrap();
    let flat_alpha: Vec<c64> = (0..4)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| alpha[(i, j)])
        .collect();
    close_c(&flat_alpha, &two["alpha"], "two planes: α");
    close_c(
        &corrections(&found, &alpha, c64::new(0.0, 0.0)).unwrap(),
        &two["corrections"],
        "two planes: W",
    );
    // A second probe on the same plane can't tell two planes apart.
    let same = Mat::from_fn(2, 2, |i, _| alpha[(i, 0)]);
    assert!(corrections(&found[..2], &same, c64::new(0.0, 0.0)).is_err());
}

/// Each of the Jeffcott page's live runs, run by its script as the Python ran it (`jeffcott_live`).
fn jeffcott_run(inputs: &Value) -> vib_models::live_rotor::LiveRotor {
    use vib_models::live_rotor::LiveRotor;
    let mut live = LiveRotor::new(system(&inputs["system"]), 0.0).unwrap();
    live.set_ramp(number(&inputs["ramp"]));
    live.set_speed(number(&inputs["rpm"]));
    for step in inputs["script"].as_array().unwrap() {
        if let Some(frames) = step.as_u64() {
            for _ in 0..frames {
                live.advance(1.0 / 60.0).unwrap();
            }
            continue;
        }
        match step[0].as_str().unwrap() {
            "tap" => live.tap(),
            "hand" => live.hand(complex(&step[1])),
            "system" => live.set_system(system(&step[1])).unwrap(),
            other => panic!("a step {other}"),
        }
    }
    live
}

#[test]
fn the_jeffcott_live_runs_are_the_pythons() {
    use vib_models::live_rotor::N_COLUMNS;
    let cases = fixture("jeffcott_live")["cases"].as_object().unwrap().clone();
    for (name, c) in cases {
        let live = jeffcott_run(&c["inputs"]);
        let out = &c["outputs"];
        let every = out["every"].as_u64().unwrap() as usize;
        let t: Vec<f64> = live.record.t.iter().step_by(every).copied().collect();
        close(&t, &flat(&out["t"]), &format!("{name}: t"));
        let want = out["columns"].as_array().unwrap();
        // each column to its group's scale: the speed, the mark's angle, the stations and slopes, the forces
        let group = |c: usize| match c {
            0 | 1 => c..c + 1,
            2..12 => 2..12,
            _ => 12..N_COLUMNS,
        };
        for col in 0..N_COLUMNS {
            let scale = want
                .iter()
                .flat_map(|r| group(col).map(move |g| number(&r[g]).abs()))
                .fold(0.0_f64, f64::max);
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[col]).collect();
            let mut kept: Vec<f64> = want.iter().map(|r| number(&r[col])).collect();
            if col == 1 {
                let tau = 2.0 * std::f64::consts::PI;
                for (k, f) in kept.iter_mut().zip(&found) {
                    *k = f + ((*k - f + 0.5 * tau).rem_euclid(tau) - 0.5 * tau);
                }
            }
            close_to(&found, &kept, scale, &format!("{name}: column {col}"));
        }
        close(&live.edits, &flat(&out["edits"]), &format!("{name}: edits"));
        let sweeps = out["sweeps"].as_array().unwrap();
        assert_eq!(live.sweeps.len(), sweeps.len(), "{name}: sweeps");
        for (k, (s, w)) in live.sweeps.iter().zip(sweeps).enumerate() {
            let what = format!("{name}: sweep {k}");
            assert_eq!(s.stale, w["stale"].as_bool().unwrap(), "{what}: stale");
            close(&[s.sweep.rate], &[number(&w["rate"])], &format!("{what}: rate"));
            close(&s.sweep.speed, &flat(&w["speed"]), &format!("{what}: speed"));
            let parts = |v: &[Vec<[c64; 2]>]| -> Vec<c64> { v.iter().flatten().flatten().copied().collect() };
            for (field, found) in [("vectors", &s.sweep.vectors), ("vectors2", &s.sweep.vectors2)] {
                let found = parts(found);
                if found.is_empty() {
                    assert!(flat(&w[field]).is_empty(), "{what}: {field}");
                    continue;
                }
                close_c(&found, &w[field], &format!("{what}: {field}"));
            }
            let peaks: Vec<f64> = s.sweep.peaks.iter().flatten().flatten().copied().collect();
            close(&peaks, &flat(&w["peaks"]), &format!("{what}: peaks"));
        }
        // the rings' peaks by frequency: a forward and a backward whirl of one height (at rest) come in either order
        let mut found: Vec<[f64; 3]> = live.rings.iter().map(|r| [r.rpm, r.hz, r.size]).collect();
        let mut kept: Vec<[f64; 3]> = out["rings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| [number(&r["rpm"]), number(&r["hz"]), number(&r["size"])])
            .collect();
        found.sort_by(|a, b| a[1].total_cmp(&b[1]));
        kept.sort_by(|a, b| a[1].total_cmp(&b[1]));
        close(&found.concat(), &kept.concat(), &format!("{name}: rings"));
        let decays: Vec<[f64; 4]> = live
            .decays
            .iter()
            // at rest the forward and backward whirl are one mode: either may be the one measured
            .map(|d| {
                [
                    d.rpm,
                    if d.rpm == 0.0 { d.hz.abs() } else { d.hz },
                    d.zeta,
                    d.rotor as f64,
                ]
            })
            .collect();
        let kept: Vec<f64> = out["decays"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|d| [&d["rpm"], &d["hz"], &d["zeta"], &d["rotor"]].map(number))
            .collect();
        close(&decays.concat(), &kept, &format!("{name}: decays"));
    }
}

/// The Jeffcott page's state as `core/plain.py` writes it (its prediction aside).
fn jeffcott_trial(v: &Value) -> vib_models::jeffcott_trials::JeffcottTrial {
    let o = |k: &str| opt(&v[k]).map(number);
    let u = |k: &str| v[k].as_u64().unwrap() as usize;
    let text = |k: &str| v[k].as_str().unwrap().to_string();
    vib_models::jeffcott_trials::JeffcottTrial {
        name: text("name"),
        note: text("note"),
        preset: text("preset"),
        length: o("length"),
        diameter: o("diameter"),
        position: o("position"),
        disc_mass: o("disc_mass"),
        internal_damping: o("internal_damping"),
        kx: o("kx"),
        ky: o("ky"),
        cx: o("cx"),
        target_rpm: o("target_rpm"),
        top_rpm: o("top_rpm"),
        rotor: opt(&v["rotor"]).map(system),
        unbalance: o("unbalance"),
        unbalance_angle: o("unbalance_angle"),
        skew: o("skew"),
        element: u("element"),
        station: u("station"),
        direction: text("direction"),
        tab: u("tab"),
        theory: v["theory"].as_bool().unwrap(),
        polar: v["polar"].as_bool().unwrap(),
        playback: u("playback"),
        planes: u("planes"),
        ramp: number(&v["ramp"]),
    }
}

/// A free body against the Python's: its forces as vectors to the largest's scale, names and roles, the arrows'
/// scale and the outline.
fn same_free_body(fb: &vib_models::free_body::FreeBody, w: &Value, what: &str) {
    let arrows = w["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    let forces = |a: &vib_models::free_body::Arrow| {
        let d = a.direction.unwrap();
        [a.value * d.0, a.value * d.1]
    };
    let found: Vec<f64> = fb.arrows.iter().chain([&fb.net]).flat_map(forces).collect();
    let kept: Vec<f64> = arrows
        .iter()
        .chain([&w["net"]])
        .flat_map(|a| {
            let v = number(&a["value"]);
            let d = flat(&a["direction"]);
            [v * d[0], v * d[1]]
        })
        .collect();
    close(&found, &kept, &format!("{what}: forces"));
    for (a, wa) in fb.arrows.iter().zip(arrows) {
        assert_eq!(a.name, wa["name"].as_str().unwrap());
        assert_eq!(a.role, wa["role"].as_str().unwrap());
    }
    close(&[fb.scale], &[number(&w["scale"])], &format!("{what}: arrows' scale"));
    let o = fb.outline.as_ref().unwrap();
    let wo = &w["outline"];
    close(&o.lines.concat(), &flat(&wo["lines"]), &format!("{what}: the mark"));
    close(
        &o.circles.concat(),
        &flat(&wo["circles"]),
        &format!("{what}: the disk and heavy spot"),
    );
    let pins: Vec<f64> = o.pins.iter().flat_map(|p| [p.0, p.1]).collect();
    close(&pins, &flat(&wo["pins"]), &format!("{what}: the axis"));
}

/// `tests/golden.py`'s `_thin`: every `every`-th, and the last.
fn thin(v: &[f64], every: usize) -> Vec<f64> {
    let mut keep: Vec<usize> = (every - 1..v.len()).step_by(every).collect();
    if !v.is_empty() && keep.last() != Some(&(v.len() - 1)) {
        keep.push(v.len() - 1);
    }
    keep.iter().map(|&i| v[i]).collect()
}

fn same_response(r: &vib_models::jeffcott::ResponseView, w: &Value, what: &str) {
    let traces = w["traces"].as_array().unwrap();
    assert_eq!(r.traces.len(), traces.len(), "{what}: traces");
    for (t, wt) in r.traces.iter().zip(traces) {
        close(&t.rpm, &flat(&wt["rpm"]), &format!("{what}: rpm"));
        close_c(&t.vector, &wt["vector"], &format!("{what}: vector"));
        assert_eq!(t.stale, wt["stale"].as_bool().unwrap(), "{what}: stale");
    }
    close(&r.theory_rpm, &flat(&w["theory_rpm"]), &format!("{what}: theory rpm"));
    if r.theory.is_empty() {
        assert!(complexes(&w["theory"]).is_empty(), "{what}: no theory");
    } else {
        close_c(&r.theory, &w["theory"], &format!("{what}: theory"));
    }
    close(&r.criticals, &flat(&w["criticals"]), &format!("{what}: criticals"));
    assert_eq!(r.station, w["station"].as_str().unwrap());
    assert_eq!(r.direction, w["direction"].as_str().unwrap());
}

fn same_campbell(c: &vib_models::jeffcott::CampbellView, w: &Value, what: &str) {
    // the rings' points by whirl, then frequency: a forward and backward pair of one height come in either order
    let points = |rpm: &[f64], hz: &[f64], fw: &[bool], size: &[f64]| -> Vec<f64> {
        let mut p: Vec<[f64; 4]> = (0..rpm.len())
            .map(|i| [rpm[i], if fw[i] { hz[i] } else { -hz[i] }, size[i], 0.0])
            .collect();
        p.sort_by(|a, b| a[1].total_cmp(&b[1]));
        p.concat()
    };
    let fw: Vec<bool> = w["forward"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_bool().unwrap())
        .collect();
    close(
        &points(&c.rpm, &c.hz, &c.forward, &c.size),
        &points(&flat(&w["rpm"]), &flat(&w["hz"]), &fw, &flat(&w["size"])),
        &format!("{what}: rings"),
    );
    close(&[c.top_rpm], &[number(&w["top_rpm"])], &format!("{what}: top"));
    close(
        &c.branches_rpm,
        &flat(&w["branches_rpm"]),
        &format!("{what}: branches' rpm"),
    );
    close(
        &c.branches_hz.concat(),
        &flat(&w["branches_hz"]),
        &format!("{what}: branches"),
    );
    let kept: Vec<&Value> = w["branches_forward"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap())
        .collect();
    let found = c.branches_forward.concat();
    assert_eq!(found.len(), kept.len(), "{what}: branches' whirl");
    for (i, (f, k)) in found.iter().zip(kept).enumerate() {
        // null: a straight-line whirl, its sign round-off's
        assert!(k.is_null() || k.as_bool() == Some(*f), "{what}: branch whirl {i}");
    }
    close(&c.criticals, &flat(&w["criticals"]), &format!("{what}: criticals"));
}

#[test]
fn the_jeffcott_pages_views_are_the_pythons() {
    use vib_models::free_body::FreeBody;
    use vib_models::jeffcott;
    use vib_models::live_rotor::LiveRotor;
    let cases = fixture("jeffcott_views")["cases"].as_object().unwrap().clone();
    for (name, c) in &cases {
        if name == "edited" || name.starts_with("balance") {
            continue;
        }
        let what = name.as_str();
        let (inputs, out) = (&c["inputs"], &c["outputs"]);
        let trial = jeffcott_trial(&inputs["trial"]);
        let system = trial.system();
        same_system(&system, &out["system"], &format!("{what}: system"));
        close(
            &[trial.running_rpm(), trial.top()],
            &[number(&out["running_rpm"]), number(&out["top"])],
            &format!("{what}: speeds"),
        );
        let hidden = trial.hidden();
        assert_eq!(hidden, out["hidden"].as_bool().unwrap(), "{what}: hidden");
        let names: Vec<&str> = out["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap())
            .collect();
        assert_eq!(jeffcott::ELEMENTS.to_vec(), names, "{what}: names");
        for (e, boxes) in out["boxes"].as_array().unwrap().iter().enumerate() {
            let found = jeffcott::element_boxes(&system, e, hidden);
            let boxes = boxes.as_array().unwrap();
            assert_eq!(found.len(), boxes.len(), "{what}: part {e}'s boxes");
            for (b, wb) in found.iter().zip(boxes) {
                assert_eq!(b.label, wb["label"].as_str().unwrap());
                assert_eq!(b.unit, wb["unit"].as_str().unwrap());
                assert_eq!(b.tip, wb["tip"].as_str().unwrap());
                assert_eq!(b.decimals as u64, wb["decimals"].as_u64().unwrap());
                close(
                    &[b.value, b.scale, b.low, b.high],
                    &[&wb["value"], &wb["scale"], &wb["low"], &wb["high"]].map(number),
                    &format!("{what}: box"),
                );
            }
        }
        close(
            &jeffcott::rest_hz(&system, 3).unwrap(),
            &flat(&out["rest_hz"]),
            &format!("{what}: rest Hz"),
        );

        let mut live = LiveRotor::new(system.clone(), 0.0).unwrap();
        live.set_ramp(number(&inputs["ramp"]));
        live.set_speed(trial.running_rpm());
        let tap = inputs["tap"].as_u64().unwrap();
        for i in 0..inputs["frames"].as_u64().unwrap() {
            if i == tap {
                live.tap();
            }
            live.advance(1.0 / 60.0).unwrap();
        }
        let back = number(&out["at"]);
        close(&[live.t() - 0.5], &[back], &format!("{what}: when"));
        for (key, at) in [("body", None), ("body_at", Some(back))] {
            let b = jeffcott::body(&live, at);
            let w = &out[key];
            close(&b.q, &flat(&w["q"]), &format!("{what}: {key} q"));
            close(
                &[b.phase, b.peak, b.rpm],
                &[&w["phase"], &w["peak"], &w["rpm"]].map(number),
                &format!("{what}: {key}"),
            );
            for (tr, wt) in b.trails.iter().zip(w["trails"].as_array().unwrap()) {
                let f: Vec<f64> = tr.iter().step_by(10).flat_map(|(x, y)| [*x, *y]).collect();
                close(&f, &flat(wt), &format!("{what}: {key} trail"));
            }
        }
        let fb: FreeBody = jeffcott::free_body(&live, None, None, hidden);
        same_free_body(&fb, &out["free_body"], &format!("{what}: free body"));
        let fb = jeffcott::free_body(&live, None, Some(back), hidden);
        same_free_body(&fb, &out["free_body_at"], &format!("{what}: free body back"));
        let top = trial.top();
        for (key, station, direction, theory) in [
            ("response", trial.station, trial.direction.as_str(), false),
            ("response_theory", trial.station, trial.direction.as_str(), true),
            ("response_a_y", 0, "y", false),
        ] {
            let r = jeffcott::response(&live, station, direction, top, theory).unwrap();
            same_response(&r, &out[key], &format!("{what}: {key}"));
        }
        for (key, theory) in [("campbell", false), ("campbell_theory", true)] {
            let cv = jeffcott::campbell(&live, top, theory).unwrap();
            same_campbell(&cv, &out[key], &format!("{what}: {key}"));
        }
        close(
            &jeffcott::criticals(live.system(), top).unwrap(),
            &flat(&out["criticals"]),
            &format!("{what}: criticals"),
        );
        let st = jeffcott::strip(&live, 5.0);
        let w = &out["strip"];
        assert_eq!(st.t.len() as u64, w["size"].as_u64().unwrap(), "{what}: strip rows");
        for (f, key) in [(&st.t, "t"), (&st.x, "x"), (&st.y, "y"), (&st.rpm, "rpm")] {
            close(&thin(f, 25), &flat(&w[key]), &format!("{what}: strip {key}"));
        }
        close(&st.edits, &flat(&w["edits"]), &format!("{what}: strip edits"));
        assert_eq!(
            jeffcott::readout(&live, hidden),
            out["readout"].as_str().unwrap(),
            "{what}: readout"
        );
    }

    let first = system(&cases["edited"]["inputs"]["system"]);
    let by = number(&cases["edited"]["inputs"]["by"]);
    for (e, edits) in cases["edited"]["outputs"].as_array().unwrap().iter().enumerate() {
        for (i, (b, w)) in jeffcott::element_boxes(&first, e, false)
            .iter()
            .zip(edits.as_array().unwrap())
            .enumerate()
        {
            same_system(
                &jeffcott::edited(&first, e, i, b.value * by),
                w,
                &format!("edited {e} {i}"),
            );
        }
    }

    for name in ["balance on the disk", "balance in two planes"] {
        let (inputs, out) = (&cases[name]["inputs"], &cases[name]["outputs"]);
        let trial = jeffcott_trial(&inputs["trial"]);
        let trial_weights: Vec<c64> = inputs["trial_weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(complex)
            .collect();
        let mut live = LiveRotor::new(trial.system(), 0.0).unwrap();
        live.set_ramp(trial.ramp);
        live.set_speed(trial.running_rpm());
        let mut log = jeffcott::new_log(trial.planes, live.system());
        let planes: Vec<f64> = log.planes.iter().map(|z| z.unwrap_or(f64::NAN)).collect();
        let kept: Vec<f64> = out["planes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|z| opt(z).map_or(f64::NAN, number))
            .collect();
        close(&planes, &kept, &format!("{name}: planes"));
        let probes: Vec<Value> = log.probes.iter().map(|(s, d)| serde_json::json!([s, d])).collect();
        assert_eq!(&Value::Array(probes), &out["probes"], "{name}: probes");
        let steps = out["steps"].as_array().unwrap();
        let mut k = 0;
        let run = |live: &mut LiveRotor, frames: usize| {
            for _ in 0..frames {
                live.advance(1.0 / 60.0).unwrap();
            }
        };
        let read = |live: &LiveRotor, log: &mut jeffcott::BalanceLog, k: &mut usize| {
            let w = &steps[*k];
            let what = format!("{name}: {}", w["step"].as_str().unwrap());
            let got = log.measure(live);
            assert_eq!(got.is_some(), w["read"].as_bool().unwrap(), "{what}: read");
            close(&[live.t()], &[number(&w["t"])], &format!("{what}: t"));
            let v = jeffcott::balancing(log);
            let wv = &w["view"];
            let rows = wv["rows"].as_array().unwrap();
            assert_eq!(v.rows.len(), rows.len(), "{what}: rows");
            for (r, wr) in v.rows.iter().zip(rows) {
                for (f, key) in [
                    (&r.label, "label"),
                    (&r.weights, "weights"),
                    (&r.rpm, "rpm"),
                    (&r.readings, "readings"),
                ] {
                    assert_eq!(f, wr[key].as_str().unwrap(), "{what}: row {key}");
                }
            }
            assert_eq!(v.influence, wv["influence"].as_str().unwrap(), "{what}: influence");
            assert_eq!(v.correction, wv["correction"].as_str().unwrap(), "{what}: correction");
            match (&v.add, opt(&wv["add"])) {
                (None, None) => {}
                (Some(a), Some(wa)) => {
                    let kept: Vec<c64> = wa.as_array().unwrap().iter().map(complex).collect();
                    let f: Vec<f64> = a.iter().flat_map(|c| [c.re, c.im]).collect();
                    let k2: Vec<f64> = kept.iter().flat_map(|c| [c.re, c.im]).collect();
                    close(&f, &k2, &format!("{what}: add"));
                }
                other => panic!("{what}: add {other:?}"),
            }
            *k += 1;
        };
        run(&mut live, 120);
        read(&live, &mut log, &mut k);
        run(&mut live, 300);
        read(&live, &mut log, &mut k);
        for (plane, w) in trial_weights.iter().enumerate() {
            let s = jeffcott::stuck(live.system(), &log, plane, *w);
            same_system(&s, &steps[k]["system"], &format!("{name}: stuck {plane}"));
            k += 1;
            live.set_system(s).unwrap();
            run(&mut live, 90);
            read(&live, &mut log, &mut k);
        }
        let add = log.correction().expect("the runs tell the planes apart");
        let balanced = jeffcott::corrected(live.system(), &log, &add);
        same_system(&balanced, &steps[k]["system"], &format!("{name}: corrected"));
        k += 1;
        live.set_system(balanced).unwrap();
        run(&mut live, 90);
        read(&live, &mut log, &mut k);
        assert_eq!(k, steps.len(), "{name}: every step");
    }
}

fn bearing_cases() -> Vec<(String, Value, Value)> {
    fixture("bearings_model")["cases"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, c)| (k.clone(), c["inputs"].clone(), c["outputs"].clone()))
        .collect()
}

#[test]
fn the_magnetic_bearings_are_the_pythons() {
    let mut seen = 0;
    for (name, inputs, out) in bearing_cases()
        .into_iter()
        .filter(|(n, _, _)| n.starts_with("magnet: "))
    {
        let m = magnet(&inputs["magnet"]);
        m.check().unwrap();
        let what = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("force_constant", m.force_constant()),
            ("current_gain", m.current_gain()),
            ("negative_stiffness", m.negative_stiffness()),
            ("capacity", m.capacity()),
            ("touchdown", m.touchdown()),
        ] {
            close(&[v], &[number(&out[k])], &what(k));
        }
        assert_eq!(m.n_states() as f64, number(&out["n_states"]), "{name}");
        let (a, b, c) = m.state_space();
        close(&a.concat(), &flat(&out["a"]), &what("a"));
        close(&b, &flat(&out["b"]), &what("b"));
        close(&c, &flat(&out["c"]), &what("c"));
        let s: Vec<c64> = inputs["s"].as_array().unwrap().iter().map(complex).collect();
        // G(0) with integral action is infinite: compared part by part (inf and NaN as they are)
        let parts = |v: Vec<c64>| v.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<f64>>();
        let want = |k: &str| parts(out[k].as_array().unwrap().iter().map(complex).collect());
        let gains = parts(s.iter().map(|&x| m.gain(x)).collect());
        let stiff = parts(s.iter().map(|&x| m.dynamic_stiffness(x)).collect());
        for (found, want, k) in [(gains, want("gain"), "gain"), (stiff, want("dynamic_stiffness"), "K_b")] {
            for (i, (f, w)) in found.iter().zip(&want).enumerate() {
                let same = (f.is_nan() && w.is_nan()) || f == w || (f - w).abs() <= RTOL * w.abs().max(1.0);
                assert!(same, "{name}: {k}[{i}] {f} against {w}");
            }
        }
        let (kb, cb): (Vec<f64>, Vec<f64>) = flat(&inputs["hz"]).iter().map(|&f| m.equivalent(f)).unzip();
        close(&kb, &flat(&out["k_b"]), &what("k_b"));
        close(&cb, &flat(&out["c_b"]), &what("c_b"));
        let (lo, hi) = m.damped_band(1e6);
        let band = flat(&out["damped_band"]);
        for (f, w) in [(lo, band[0]), (hi, band[1])] {
            assert!(
                f == w || (f.is_nan() && w.is_nan()) || (f - w).abs() <= 1e-9 * w.abs(),
                "{name}: band {f} against {w}"
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 5);
}

#[test]
fn the_rotor_on_magnets_is_the_pythons() {
    let mut seen = 0;
    for (name, inputs, out) in bearing_cases()
        .into_iter()
        .filter(|(n, _, _)| !n.starts_with("magnet: ") && !n.starts_with("run: ") && n != "presets")
    {
        let s = system(&inputs["system"]);
        s.check().unwrap();
        let what = |k: &str| format!("{name}: {k}");
        assert_eq!(s.n_control() as f64, number(&out["n_control"]), "{name}");
        assert_eq!(s.n_states() as f64, number(&out["n_states"]), "{name}");
        let speeds = flat(&inputs["speeds"]);
        let a: Vec<f64> = speeds.iter().flat_map(|&w| mat(&s.state_matrix(w))).collect();
        close(&a, &flat(&out["state_matrix"]), &what("A"));
        close(&mat(&s.input_matrix()), &flat(&out["input_matrix"]), &what("B"));
        let z: Vec<f64> = speeds.iter().flat_map(|&w| s.static_state(w, None)).collect();
        close(&z, &flat(&out["static_state"]), &what("the rest state"));
        let q: Vec<f64> = speeds.iter().flat_map(|&w| s.static_deflection(w).unwrap()).collect();
        close(&q, &flat(&out["static_deflection"]), &what("the sag"));
        close(
            &s.rest_deflection(0.3).unwrap(),
            &flat(&out["rest_deflection"]),
            &what("at rest"),
        );
        for (k, (sv, want)) in [c64::new(0.0, 0.0), c64::new(0.0, 300.0)]
            .iter()
            .zip(out["support_stiffness"].as_array().unwrap())
            .enumerate()
        {
            let (d, pinned) = s.support_stiffness(*sv);
            let diag: Vec<c64> = (0..d.nrows()).map(|i| d[(i, i)]).collect();
            close_c(&diag, &want["D"], &what(&format!("D {k}")));
            let want_p: Vec<usize> = flat(&want["pinned"]).iter().map(|&p| p as usize).collect();
            assert_eq!(pinned, want_p, "{name}: pinned {k}");
        }
        let r = synchronous_response(&s, &[100.0, 300.0, 600.0]).unwrap();
        close_c(&r.concat(), &out["synchronous_response"], &what("1X"));
        for (rpm, want) in [100.0, 1000.0, 2500.0]
            .iter()
            .zip(out["whirl_modes"].as_array().unwrap())
        {
            let found = whirl_modes(&s, rpm * 2.0 * std::f64::consts::PI / 60.0).unwrap();
            let at = format!("{name} at {rpm} rpm");
            modes_match(&found, want, &at);
            let d = number(&want["drift"]);
            assert!(
                found.drift == d || (found.drift - d).abs() <= 1e-6 * d.abs(),
                "{at}: drift {} against {d}",
                found.drift
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_simulator_on_magnets_and_films_with_the_shaker_is_the_pythons() {
    use vib_models::rotor_simulator::RotorSimulator;
    let mut seen = 0;
    for (name, inputs, out) in bearing_cases().into_iter().filter(|(n, _, _)| n.starts_with("run: ")) {
        let mut sim = RotorSimulator::new(system(&inputs["system"])).unwrap();
        let every = number(&inputs["every"]) as usize;
        let (mut t, mut q, mut omega, mut control) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for step in inputs["script"].as_array().unwrap() {
            let x = |i: usize| number(&step[i]);
            match step[0].as_str().unwrap() {
                "accel" => sim.accel = x(1),
                "target" => sim.target = x(1),
                "hand" => (sim.hand, sim.hand_at) = (c64::new(x(1), x(2)), x(3) as usize),
                "shake" => (sim.shake, sim.shake_hz) = (c64::new(x(1), x(2)), x(3)),
                "system" => sim.set_system(system(&step[1])).unwrap(),
                _ => {
                    let r = sim.advance(x(1)).unwrap();
                    for k in (0..r.t.len()).step_by(every) {
                        t.push(r.t[k]);
                        q.extend_from_slice(&r.q[k]);
                        omega.push(r.omega[k]);
                        if let Some(c) = &r.control {
                            control.extend_from_slice(&c[k]);
                        }
                    }
                }
            }
        }
        let what = |k: &str| format!("{name}: {k}");
        close(&t, &flat(&out["t"]), &what("t"));
        close(&omega, &flat(&out["omega"]), &what("Ω"));
        close(&q, &flat(&out["q"]), &what("q"));
        close(&control, &flat(&out["control"]), &what("the controllers"));
        close(&sim.state, &flat(&out["state"]), &what("the state"));
        close(&[sim.step_size().unwrap()], &[number(&out["step_size"])], &what("h"));
        seen += 1;
    }
    assert_eq!(seen, 2);
}

#[test]
fn the_bearings_presets_are_the_pythons() {
    let cases = bearing_cases();
    let want = &cases.iter().find(|(n, _, _)| n == "presets").unwrap().2;
    for (p, w) in vib_models::rotor_modes::bearings_presets()
        .iter()
        .zip(want.as_array().unwrap())
    {
        assert_eq!(p.name, w["name"].as_str().unwrap());
        assert_eq!(p.top_rpm, number(&w["top_rpm"]));
        assert_eq!(p.target_rpm, number(&w["target_rpm"]));
        same_system(&p.system, &w["system"], p.name);
    }
}

#[test]
fn the_bearings_live_runs_are_the_pythons() {
    use vib_models::live_bearing::LiveBearing;
    let cases = fixture("bearings_live")["cases"].as_object().unwrap().clone();
    assert_eq!(cases.len(), 5);
    for (name, c) in cases {
        let (inputs, out) = (&c["inputs"], &c["outputs"]);
        let mut live = LiveBearing::new(system(&inputs["system"]), number(&inputs["rpm"])).unwrap();
        for step in inputs["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    live.advance(1.0 / 60.0).unwrap();
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "speed" => live.set_speed(number(&step[1])),
                "hand" => live.hand(if step[1].is_object() {
                    complex(&step[1])
                } else {
                    c64::new(number(&step[1]), 0.0)
                }),
                "shake" => live.shake(
                    if step[1].is_object() {
                        complex(&step[1])
                    } else {
                        c64::new(number(&step[1]), 0.0)
                    },
                    number(&step[2]),
                ),
                "system" => live.set_system(system(&step[1])).unwrap(),
                other => panic!("{other}"),
            }
        }
        let what = |k: &str| format!("{name}: {k}");
        let every = number(&out["every"]) as usize;
        let j = &live.watch.journal;
        assert_eq!(live.watch.landed, out["landed"].as_bool().unwrap(), "{name}: landed");
        assert_eq!(live.live.tripped, out["tripped"].as_bool().unwrap(), "{name}: tripped");
        close(&[live.t()], &[number(&out["time"])], &what("t"));
        let t: Vec<f64> = j.t.iter().step_by(every).copied().collect();
        close(&t, &flat(&out["t"]), &what("the journal's t"));
        let rows: Vec<f64> = j.rows.iter().step_by(every).flatten().copied().collect();
        let want = flat(&out["journal"]);
        // each pair of columns (x and y) to its own scale: places (µm), velocities, forces and currents (a y left
        // at round-off by a push along x is held to x's). A velocity is np.gradient of the places, a step's change
        // in them about 1e-3 of their size, so their round-off comes through a thousandfold: the velocities, and
        // the film's force on them, are held to 1e-4 of their scale.
        let column = |v: &[f64], c: usize| -> Vec<f64> { v.iter().skip(c).step_by(8).copied().collect() };
        for c in 0..8 {
            let (f, w) = (column(&rows, c), column(&want, c));
            let label = what(&format!(
                "the journal's {}",
                vib_models::live_bearing::JOURNAL_COLUMNS[c]
            ));
            let pair = c - c % 2;
            let scale = [pair, pair + 1]
                .iter()
                .flat_map(|&p| column(&want, p))
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            close_to(&f, &w, if (2..6).contains(&c) { 100.0 * scale } else { scale }, &label);
        }
        let (last, want_last) = (j.rows.last().unwrap(), flat(&out["last"]));
        for (k, label) in [(0, "place"), (2, "rates"), (4, "push"), (6, "currents")] {
            let scale = want_last[k].abs().max(want_last[k + 1].abs()) * if k == 2 || k == 4 { 100.0 } else { 1.0 };
            close_to(
                &last[k..k + 2],
                &want_last[k..k + 2],
                scale,
                &what(&format!("its last {label}")),
            );
        }
        let loci = out["loci"].as_array().unwrap();
        assert_eq!(live.watch.loci.len(), loci.len(), "{name}: loci");
        for (p, w) in live.watch.loci.iter().zip(loci) {
            close(
                &[p.rpm, p.x, p.y],
                &[number(&w["rpm"]), number(&w["x"]), number(&w["y"])],
                &what("a locus point"),
            );
            assert_eq!(p.stale, w["stale"].as_bool().unwrap(), "{name}");
        }
        let stiff = out["stiffness"].as_array().unwrap();
        assert_eq!(live.watch.stiffness.len(), stiff.len(), "{name}: stiffness points");
        for (p, w) in live.watch.stiffness.iter().zip(stiff) {
            close(&[p.hz], &[number(&w["hz"])], &what("f"));
            close(&[p.k], &[number(&w["k"])], &what("k"));
            close(&[p.c], &[number(&w["c"])], &what("c"));
            assert_eq!(p.stale, w["stale"].as_bool().unwrap(), "{name}");
        }
    }
}

fn bearings_trial(v: &Value) -> vib_models::bearings_trials::BearingsTrial {
    let of = |k: &str| opt(&v[k]).map(number);
    vib_models::bearings_trials::BearingsTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        preset: v["preset"].as_str().unwrap().into(),
        length: of("length"),
        diameter: of("diameter"),
        position: of("position"),
        disc_mass: of("disc_mass"),
        internal_damping: of("internal_damping"),
        kx: of("kx"),
        ky: of("ky"),
        cx: of("cx"),
        target_rpm: of("target_rpm"),
        top_rpm: of("top_rpm"),
        rotor: opt(&v["rotor"]).map(system),
        bearing_length: of("bearing_length"),
        bearing_diameter: of("bearing_diameter"),
        clearance: of("clearance"),
        viscosity: of("viscosity"),
        kp: of("kp"),
        ki: of("ki"),
        kd: of("kd"),
        bias: of("bias"),
        amplifier_hz: of("amplifier_hz"),
        element: number(&v["element"]) as usize,
        tab: number(&v["tab"]) as usize,
        theory: v["theory"].as_bool().unwrap(),
        shaking: v["shaking"].as_bool().unwrap(),
        shake_hz: number(&v["shake_hz"]),
        playback: number(&v["playback"]) as usize,
        ramp: number(&v["ramp"]),
    }
}

/// Places as the fixture keeps them (to 1e-9 of the clearance), held to 1e-6 of the clearance at least.
fn same_places(found: &[f64], want: &Value, what: &str) {
    let w = flat(want);
    let scale = w.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    close_to(found, &w, scale, what);
}

fn same_body(b: &vib_models::bearings::BodyView, w: &Value, what: &str) {
    close(&[b.size], &[number(&w["size"])], &format!("{what}: size"));
    same_places(&[b.x, b.y], &json_pair(w, "x", "y"), &format!("{what}: the journal"));
    same_places(&b.trail_x, &w["trail_x"], &format!("{what}: its path x"));
    same_places(&b.trail_y, &w["trail_y"], &format!("{what}: its path y"));
    assert_eq!(b.film, w["film"].as_bool().unwrap(), "{what}: film");
    close(&b.theta, &flat(&w["theta"]), &format!("{what}: θ"));
    close(&b.pressure, &flat(&w["pressure"]), &format!("{what}: the pressure"));
    close(&[b.peak], &[number(&w["peak"])], &format!("{what}: its peak"));
    close(&b.currents, &flat(&w["currents"]), &format!("{what}: the coils"));
}

fn json_pair(w: &Value, a: &str, b: &str) -> Value {
    Value::Array(vec![w[a].clone(), w[b].clone()])
}

#[test]
fn the_bearings_pages_views_are_the_pythons() {
    use vib_models::bearings as view;
    use vib_models::bearings_trials::{SHAKE, TRIP};
    use vib_models::live_bearing::LiveBearing;
    let cases = fixture("bearings_views")["cases"].as_object().unwrap().clone();
    assert_eq!(cases.len(), 8);
    for (name, c) in cases {
        let (inputs, out) = (&c["inputs"], &c["outputs"]);
        let trial = bearings_trial(&inputs["trial"]);
        let system = trial.system();
        let mut live = LiveBearing::new(system.clone(), 0.0).unwrap();
        live.live.trip = Some(TRIP);
        live.live.set_ramp(trial.ramp);
        live.start(system, 0.0).unwrap();
        live.set_speed(trial.running_rpm());
        live.shake(c64::new(if trial.shaking { SHAKE } else { 0.0 }, 0.0), trial.shake_hz);
        for _ in 0..number(&inputs["frames"]) as usize {
            live.advance(1.0 / 60.0).unwrap();
        }
        for step in inputs["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    live.advance(1.0 / 60.0).unwrap();
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "hand" => {
                    let drag = if step[1].is_object() {
                        complex(&step[1])
                    } else {
                        c64::new(number(&step[1]), 0.0)
                    };
                    live.hand(view::hand_force(live.system(), drag));
                }
                "box" => {
                    let s = view::edited(
                        live.system(),
                        number(&step[1]) as usize,
                        number(&step[2]) as usize,
                        number(&step[3]),
                    );
                    live.set_system(s).unwrap();
                }
                other => panic!("{other}"),
            }
        }
        let what = |k: &str| format!("{name}: {k}");
        close(&[live.t()], &[number(&out["t"])], &what("t"));
        assert_eq!(live.watch.loci.len() as f64, number(&out["loci"]), "{name}: loci");
        assert_eq!(
            live.watch.stiffness.len() as f64,
            number(&out["stiffness"]),
            "{name}: stiffness points"
        );
        let back = live.t() - 0.5;
        same_body(&view::body(&live, None), &out["body"], &what("the body"));
        same_body(
            &view::body(&live, Some(back)),
            &out["body_at"],
            &what("the body scrubbed"),
        );
        same_free_body(
            &view::free_body(&live, None, None),
            &out["free_body"],
            &what("cut free"),
        );
        same_free_body(
            &view::free_body(&live, None, Some(back)),
            &out["free_body_at"],
            &what("cut free, scrubbed"),
        );
        let film = view::fluid_film(&live, trial.theory);
        let same_film = |f: &view::FilmView, w: &Value, what: &str| {
            close(&f.rpm, &flat(&w["rpm"]), &format!("{what}: rpm"));
            close(&f.x, &flat(&w["x"]), &format!("{what}: x"));
            close(&f.y, &flat(&w["y"]), &format!("{what}: y"));
            let stale: Vec<bool> = w["stale"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_bool().unwrap())
                .collect();
            assert_eq!(f.stale, stale, "{what}: stale");
            same_places(&[f.now.0, f.now.1], &w["now"], &format!("{what}: now"));
            close(&f.theory_x, &flat(&w["theory_x"]), &format!("{what}: theory x"));
            close(&f.theory_y, &flat(&w["theory_y"]), &format!("{what}: theory y"));
            close(&f.k.concat(), &flat(&w["k"]), &format!("{what}: k"));
            close(&f.c.concat(), &flat(&w["c"]), &format!("{what}: c"));
            close(
                &[f.eccentricity, f.attitude, f.sommerfeld],
                &[
                    number(&w["eccentricity"]),
                    number(&w["attitude"]),
                    number(&w["sommerfeld"]),
                ],
                &format!("{what}: ε, χ, S"),
            );
            assert_eq!(f.note, w["note"].as_str().unwrap(), "{what}: note");
        };
        same_film(&film, &out["film"], &what("the film"));
        if !trial.theory {
            same_film(
                &view::fluid_film(&live, true),
                &out["theory"],
                &what("the film's theory"),
            );
        }
        assert_eq!(
            view::coefficients(&film),
            out["coefficients"].as_str().unwrap(),
            "{name}: coefficients"
        );
        let m = view::magnetic(&live, trial.theory);
        let w = &out["magnetic"];
        close(&m.hz, &flat(&w["hz"]), &what("magnet f"));
        close(&m.k, &flat(&w["k"]), &what("magnet k"));
        close(&m.c, &flat(&w["c"]), &what("magnet c"));
        close(&m.theory_hz, &flat(&w["theory_hz"]), &what("theory f"));
        close(&m.theory_k, &flat(&w["theory_k"]), &what("theory k"));
        close(&m.theory_c, &flat(&w["theory_c"]), &what("theory c"));
        let band = flat(&w["band"]);
        for (f, b) in [m.band.0, m.band.1].iter().zip(&band) {
            assert!(
                f == b || (f.is_nan() && b.is_nan()) || (f - b).abs() <= 1e-9 * b.abs(),
                "{name}: band"
            );
        }
        assert_eq!(m.note, w["note"].as_str().unwrap(), "{name}: magnet note");
        assert_eq!(
            view::readout(&live),
            out["readout"].as_str().unwrap(),
            "{name}: readout"
        );
        let strip = view::strip(&live, 2.0);
        let every = 10;
        let thin = |v: &[f64]| v.iter().step_by(every).copied().collect::<Vec<f64>>();
        close(&thin(&strip.t), &flat(&out["strip"]["t"]), &what("strip t"));
        let (sx, sy) = (flat(&out["strip"]["x"]), flat(&out["strip"]["y"]));
        // to 1e-5 of the strip's scale: just after a push lands on an oil film, its whole force's Newton stops at
        // its tolerance, which the two sides' round-off reach by different steps
        let scale = 10.0 * sx.iter().chain(&sy).fold(1.0_f64, |m, v| m.max(v.abs()));
        close_to(&thin(&strip.x), &sx, scale, &what("strip x"));
        close_to(&thin(&strip.y), &sy, scale, &what("strip y"));
        close(&[view::phase(&live, None)], &[number(&out["phase"])], &what("the mark"));
        close(
            &[view::phase(&live, Some(back))],
            &[number(&out["phase_at"])],
            &what("the mark, scrubbed"),
        );
        let hf = view::hand_force(live.system(), c64::new(0.3, -0.2));
        close_c(&[hf], &out["hand_force"], &what("the hand"));
        for element in 0..2 {
            let want = &out["boxes"][element.to_string()];
            let specs = view::element_boxes(live.system(), element);
            let rows = want["boxes"].as_array().unwrap();
            assert_eq!(specs.len(), rows.len(), "{name}: boxes {element}");
            for (k, (b, r)) in specs.iter().zip(rows).enumerate() {
                assert_eq!(b.label, r[0].as_str().unwrap());
                assert_eq!(b.unit, r[1].as_str().unwrap());
                close(
                    &[b.value, b.scale, b.low, b.high, b.decimals as f64],
                    &flat(&Value::Array(r.as_array().unwrap()[2..].to_vec())),
                    &what("a box"),
                );
                let edited = view::edited(live.system(), element, k, 1.1 * b.value);
                same_system(&edited, &want["edited"][k], &what("edited"));
            }
        }
    }
}
