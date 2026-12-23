//! Modal coupling's core against the Python's (`tests/golden/modal_coupling.json`; `tests/golden.py` says what it
//! holds): for chains split, a mode of each side kept and A's mass chosen both ways, each side's modes, the two
//! oscillators, the 2-DOF model, its modes paired with the chain's, the FRFs and both sweeps; and the cases it refuses,
//! with why. Texts exactly; numbers to RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_kernels::linalg::Mat;
use vib_models::chain::ChainSystem;
use vib_models::modal::modal_analysis;
use vib_models::modal_coupling::{
    FRF_POINTS, SWEEPS, Subsystem, alone_frf, compare_coupled, coupled_frf, coupled_model, point_vector, sweep,
};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "modal_coupling.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A number as the fixture writes it: a string where it isn't finite.
fn num(x: f64) -> Value {
    if x.is_nan() {
        json!("nan")
    } else if x.is_infinite() {
        json!(if x > 0.0 { "inf" } else { "-inf" })
    } else {
        json!(x)
    }
}

fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|x| num(*x)).collect())
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) if ["inf", "-inf", "nan"].contains(&s.as_str()) => s.parse().ok(),
        _ => None,
    }
}

fn leaves(v: &Value, out: &mut Vec<f64>) -> bool {
    match v {
        Value::Array(a) => a.iter().all(|x| leaves(x, out)),
        _ => number(v).map(|x| out.push(x)).is_some(),
    }
}

fn same_number(f: f64, w: f64, scale: f64) -> bool {
    if w.is_finite() {
        (f - w).abs() <= RTOL * scale
    } else {
        f == w || (f.is_nan() && w.is_nan())
    }
}

fn same(found: &Value, want: &Value, path: &str) {
    let (mut fw, mut ww) = (Vec::new(), Vec::new());
    if matches!(want, Value::Array(_)) && leaves(want, &mut ww) {
        assert!(leaves(found, &mut fw), "{path}: not numbers: {found}");
        assert_eq!(fw.len(), ww.len(), "{path}: lengths");
        let scale = ww
            .iter()
            .filter(|w| w.is_finite())
            .fold(0.0f64, |m, w| m.max(w.abs()))
            .max(1e-300);
        for (i, (f, w)) in fw.iter().zip(&ww).enumerate() {
            assert!(same_number(*f, *w, scale), "{path}[{i}]: {f} against {w} (of {scale})");
        }
        return;
    }
    if let Some(w) = number(want) {
        let f = number(found).unwrap_or_else(|| panic!("{path}: {found} against {w}"));
        assert!(same_number(f, w, w.abs().max(1.0)), "{path}: {f} against {w}");
        return;
    }
    match want {
        Value::Array(w) => {
            let f = found.as_array().unwrap_or_else(|| panic!("{path}: {found}"));
            assert_eq!(f.len(), w.len(), "{path}: lengths");
            for (i, (a, b)) in f.iter().zip(w).enumerate() {
                same(a, b, &format!("{path}[{i}]"));
            }
        }
        Value::Object(w) => {
            for (k, b) in w {
                let a = found.get(k).unwrap_or_else(|| panic!("{path}.{k}: missing"));
                same(a, b, &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(found, want, "{path}"),
    }
}

fn arr(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| number(x).unwrap()).collect()
}

fn pairs(xs: &[c64]) -> Value {
    Value::Array(xs.iter().map(|x| json!([num(x.re), num(x.im)])).collect())
}

fn chain(c: &Value) -> ChainSystem {
    ChainSystem::new(
        arr(&c["masses"]),
        arr(&c["stiffness"]),
        arr(&c["damping"]),
        arr(&c["friction"]),
        number(&c["static_ratio"]).unwrap(),
    )
    .unwrap()
}

fn mat(m: &Mat) -> Value {
    Value::Array(
        (0..m.rows)
            .map(|i| nums(&(0..m.cols).map(|j| m.at(i, j)).collect::<Vec<_>>()))
            .collect(),
    )
}

/// A damping ratio as the fixture holds it: NaN for none, 0 for an undamped chain's round-off.
fn zeta(z: Option<f64>) -> f64 {
    match z {
        None => f64::NAN,
        Some(z) if z.abs() < 1e-12 => 0.0,
        Some(z) => z,
    }
}

fn side(s: &Subsystem) -> Value {
    json!({
        "omegas": nums(&s.omegas),
        "participation": nums(&s.participation()),
        "effective": nums(&s.effective_masses()),
        "tip": nums(&s.tip_masses()),
        "modal_damping": nums(&s.modal_damping()),
        "zetas": nums(&s.zetas()),
        "phi": mat(&s.phi),
    })
}

#[test]
fn every_split_s_model_frfs_and_sweeps() {
    let f = fixture();
    let freqs = arr(&f["freqs"]);
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() >= 9);
    for (n, c) in cases.iter().enumerate() {
        let s = chain(c);
        let at = |k: &str| c[k].as_u64().unwrap() as usize;
        let m = coupled_model(
            &s,
            at("split"),
            at("mode_a"),
            at("mode_b"),
            c["a_mass"].as_str().unwrap(),
            c["residual"].as_bool().unwrap(),
        )
        .unwrap();
        let path = format!("cases[{n}]");
        same(&side(&m.a), &c["A"], &format!("{path}.A"));
        same(&side(&m.b), &c["B"], &format!("{path}.B"));
        same(
            &nums(&[m.osc_a.m, m.osc_a.k, m.osc_a.c]),
            &c["osc_a"],
            &format!("{path}.osc_a"),
        );
        same(
            &nums(&[m.osc_b.m, m.osc_b.k, m.osc_b.c]),
            &c["osc_b"],
            &format!("{path}.osc_b"),
        );
        same(&num(m.m_residual), &c["m_residual"], &format!("{path}.m_residual"));
        for (k, mm) in [("M", &m.m), ("C", &m.c), ("K", &m.k)] {
            same(&mat(mm), &c[k], &format!("{path}.{k}"));
        }
        same(&nums(&m.omegas), &c["omegas"], &format!("{path}.omegas"));
        same(&nums(&m.zetas.map(zeta)), &c["zetas"], &format!("{path}.zetas"));
        same(&mat(&m.shapes), &c["shapes"], &format!("{path}.shapes"));
        same(&num(m.mass_ratio()), &c["mass_ratio"], &format!("{path}.mass_ratio"));
        same(&num(m.freq_ratio()), &c["freq_ratio"], &format!("{path}.freq_ratio"));
        assert_eq!(json!(m.rayleigh_ritz()), c["rayleigh_ritz"], "{path}.rayleigh_ritz");
        let compare: Vec<Value> = compare_coupled(&m, &modal_analysis(&s).unwrap())
            .iter()
            .map(|p| {
                nums(&[
                    p.index as f64,
                    p.fn_hz,
                    zeta(p.zeta),
                    p.full_index as f64,
                    p.fn_full,
                    zeta(p.zeta_full),
                    p.mac,
                ])
            })
            .collect();
        same(&Value::Array(compare), &c["compare"], &format!("{path}.compare"));
        for p in FRF_POINTS {
            same(
                &nums(&point_vector(&m, p).unwrap()),
                &c["points"][p],
                &format!("{path}.points.{p}"),
            );
            same(
                &pairs(&coupled_frf(&m, &freqs, p).unwrap()),
                &c["frf"][p],
                &format!("{path}.frf.{p}"),
            );
        }
        for sd in ["A", "B"] {
            same(
                &pairs(&alone_frf(&m, &freqs, sd).unwrap()),
                &c["alone"][sd],
                &format!("{path}.alone.{sd}"),
            );
        }
        for kind in SWEEPS {
            let sw = sweep(&m, kind, 25).unwrap();
            let found = json!({
                "x": nums(&sw.x),
                "f_a": nums(&sw.f_a),
                "f_b": nums(&sw.f_b),
                "two_dof": Value::Array(sw.two_dof.iter().map(|r| nums(r)).collect()),
                "full": Value::Array(sw.full.iter().map(|r| nums(r)).collect()),
                "x_now": num(sw.x_now),
            });
            same(&found, &c["sweeps"][kind], &format!("{path}.sweeps.{kind}"));
        }
    }
}

#[test]
fn it_refuses_what_the_python_refuses_with_its_reasons() {
    let f = fixture();
    for r in f["refused"].as_array().unwrap() {
        let at = |k: &str| r[k].as_u64().unwrap() as usize;
        let why = coupled_model(
            &chain(r),
            at("split"),
            at("mode_a"),
            at("mode_b"),
            r["a_mass"].as_str().unwrap(),
            true,
        )
        .err()
        .expect("refused");
        assert_eq!(why.to_string(), r["why"].as_str().unwrap());
    }
}

#[test]
fn the_tip_and_residual_model_is_rayleigh_ritz_an_upper_bound() {
    let s = ChainSystem::uniform(5, 1.0, 400.0, 0.5).unwrap();
    for split in 1..5 {
        let m = coupled_model(&s, split, 0, 0, "tip", true).unwrap();
        assert!(m.rayleigh_ritz());
        let full = modal_analysis(&s).unwrap();
        for (r, f) in m.fn_hz().iter().enumerate() {
            let chain = full.modes[r].fn_hz();
            assert!(
                *f >= chain * (1.0 - 1e-12),
                "split {split}, mode {}: {f} below {chain}",
                r + 1
            );
        }
    }
}
