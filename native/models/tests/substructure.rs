//! Substructuring's core against the Python's (`tests/golden/substructure.json`; `tests/golden.py` says what it
//! holds): for chains cut, modes kept and reduced each of the three ways, every substructure and the assembled model,
//! the modes paired, the component modes, the receptance and the damping coupling; the cases it refuses, with why;
//! and the time responses with the back expansion. Texts exactly; numbers to RTOL of the largest in their array (a
//! lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_kernels::linalg::Mat;
use vib_models::back_expansion::RecoveryResponse;
use vib_models::chain::ChainSystem;
use vib_models::forcing::{ForceController, ForceKind, ForceSettings};
use vib_models::modal::modal_analysis;
use vib_models::substructure::{
    Substructure, compare_modes, component_mode_synthesis, component_modes, kept_ranges, reduced_frf,
    substructure_damping,
};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "substructure.json",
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

fn opt(x: Option<f64>) -> Value {
    num(x.unwrap_or(f64::NAN))
}

/// A damping ratio as the fixture holds it: NaN for none, 0 for an undamped chain's round-off.
fn zeta(z: Option<f64>) -> Value {
    num(z.map_or(f64::NAN, |z| if z.abs() < 1e-12 { 0.0 } else { z }))
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn rows(xs: &[Vec<f64>]) -> Value {
    Value::Array(xs.iter().map(|r| nums(r)).collect())
}

fn sub_case(s: &Substructure) -> Value {
    json!({
        "name": s.name.to_string(),
        "elements": s.elements,
        "interior": s.interior,
        "boundary": s.boundary,
        "M": mat(&s.m),
        "C": mat(&s.c),
        "K": mat(&s.k),
        "free": s.free,
        "omegas": nums(&s.omegas),
        "Phi": mat(&s.phi),
        "n_kept": s.n_kept,
        "Psi": mat(&s.psi),
        "T": mat(&s.t),
        "M_red": mat(&s.m_red),
        "C_red": mat(&s.c_red),
        "K_red": mat(&s.k_red),
        "n_rigid": s.n_rigid,
        "G": s.g.as_ref().map_or(Value::Null, mat),
        "damping": nums(&<[f64; 2]>::from(substructure_damping(s))),
    })
}

#[test]
fn every_reduction_matches_the_python() {
    let fx = fixture();
    let freqs = arr(&fx["freqs"]);
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 30);
    for (c, case) in cases.iter().enumerate() {
        let s = chain(case);
        let (interfaces, kept) = (usizes(&case["interfaces"]), usizes(&case["kept"]));
        let method = case["method"].as_str().unwrap();
        let path = format!("cases[{c}] ({method}, cut at {interfaces:?}, keeping {kept:?})");
        let ranges = kept_ranges(&s, &interfaces, method).unwrap();
        let ranges: Vec<[usize; 2]> = ranges.iter().map(|&(lo, hi)| [lo, hi]).collect();
        assert_eq!(json!(ranges), case["ranges"], "{path}: ranges");
        let m = match component_mode_synthesis(&s, &interfaces, &kept, method) {
            Ok(m) => m,
            Err(why) => {
                assert_eq!(json!(why), case["error"], "{path}: refused");
                continue;
            }
        };
        assert!(case.get("error").is_none(), "{path}: should be refused");
        let full = modal_analysis(&s).unwrap();
        let compare = compare_modes(&m, &full);
        let components = component_modes(&m, &full);
        let frf: Vec<Value> = reduced_frf(&m, &freqs, s.n() - 1).iter().map(|r| pairs(r)).collect();
        let found = json!({
            "subs": m.substructures.iter().map(sub_case).collect::<Vec<_>>(),
            "boundary": m.boundary,
            "labels": m.labels,
            "T": mat(&m.t),
            "M": mat(&m.m),
            "C": mat(&m.c),
            "K": mat(&m.k),
            "omegas": nums(&m.omegas),
            "shapes": mat(&m.shapes),
            "compare": compare.iter().map(|c| json!([c.index, num(c.fn_true), opt(c.fn_red), opt(c.mac), zeta(c.zeta_true), zeta(c.zeta_red)])).collect::<Vec<_>>(),
            "red_shapes": compare.iter().map(|c| nums(c.shape_red.as_deref().unwrap_or(&[]))).collect::<Vec<_>>(),
            "components": components.iter().map(|c| json!([c.substructure.to_string(), c.index, num(c.fn_hz), zeta(c.zeta), c.kept, c.closest, num(c.closest_fn_hz), num(c.share)])).collect::<Vec<_>>(),
            "component_shapes": components.iter().map(|c| nums(&c.shape)).collect::<Vec<_>>(),
            "frf": frf,
        });
        for key in found.as_object().unwrap().keys() {
            same(&found[key], &case[key], &format!("{path}.{key}"));
        }
    }
}

#[test]
fn the_refusals_say_why() {
    let fx = fixture();
    let eight = ChainSystem::uniform(8, 1.0, 400.0, 2.0).unwrap();
    let mut floating = eight.clone();
    let mut k = floating.stiffness().to_vec();
    k[0] = 0.0;
    k[1] = 0.0;
    floating = ChainSystem::new(
        floating.masses().to_vec(),
        k,
        floating.damping().to_vec(),
        vec![0.0; 8],
        1.0,
    )
    .unwrap();
    for case in fx["refused"].as_array().unwrap() {
        let s = if case["chain"] == "floating" { &floating } else { &eight };
        let why = component_mode_synthesis(
            s,
            &usizes(&case["interfaces"]),
            &usizes(&case["kept"]),
            case["method"].as_str().unwrap(),
        )
        .err()
        .unwrap_or_default();
        assert_eq!(json!(why), case["why"]);
    }
}

#[test]
fn the_time_responses_and_their_recoveries_match_the_python() {
    let fx = fixture();
    let every = 25;
    for (i, case) in fx["runs"].as_array().unwrap().iter().enumerate() {
        let s = chain(case);
        let m = component_mode_synthesis(
            &s,
            &usizes(&case["interfaces"]),
            &usizes(&case["kept"]),
            case["method"].as_str().unwrap(),
        )
        .unwrap();
        let kind = match case["kind"].as_str().unwrap() {
            "step" => ForceKind::Step,
            "harmonic" => ForceKind::Harmonic,
            _ => ForceKind::Pulse,
        };
        let mut force = ForceController::new(ForceSettings {
            kind,
            freq_hz: 2.5,
            ..ForceSettings::default()
        });
        force.switch_on();
        let dof = case["dof"].as_u64().map(|d| d as usize);
        let mut run = RecoveryResponse::new(m, force, dof).unwrap();
        let h = run.run.step_size();
        let samples = run.record(0.4);
        let pick = |xs: &[Vec<f64>]| -> Vec<Vec<f64>> { xs.iter().skip(every - 1).step_by(every).cloned().collect() };
        let picked = |xs: &[f64]| -> Vec<f64> { xs.iter().skip(every - 1).step_by(every).copied().collect() };
        let r = pick(&samples.r);
        let rec = &run.recovery;
        let boundary: Option<Vec<Vec<f64>>> = r.iter().map(|r| rec.boundary_only(r)).collect();
        let coupled: Vec<Vec<f64>> = r.iter().map(|r| rec.coupled(r)).collect();
        let found = json!({
            "h": h,
            "steps": samples.t.len(),
            "t": nums(&picked(&samples.t)),
            "force": nums(&picked(&samples.force)),
            "x_full": rows(&pick(&samples.x_full)),
            "r": rows(&r),
            "x_enhanced": rows(&pick(&samples.x_enhanced)),
            "coupled": rows(&coupled),
            "from_boundary": rows(&r.iter().map(|r| rec.from_boundary(r)).collect::<Vec<_>>()),
            "from_modes": rows(&r.iter().map(|r| rec.from_modes(r)).collect::<Vec<_>>()),
            "boundary_only": boundary.as_deref().map_or(Value::Null, rows),
            "springs": rows(&coupled.iter().map(|x| rec.spring_forces(x)).collect::<Vec<_>>()),
            "owners": (0..s.n()).map(|d| rec.owner(d)).collect::<Vec<_>>(),
            "x_reduced_end": nums(&run.run.x_reduced()),
            "x_enhanced_end": nums(&run.x_enhanced()),
        });
        for key in found.as_object().unwrap().keys() {
            same(&found[key], &case[key], &format!("runs[{i}].{key}"));
        }
    }
}
