//! FRF matrix's core against the Python's (`tests/golden/frf_matrix.json`; `tests/golden.py` says what it holds):
//! for four chains H(ω) and its modal terms both ways; for two, force identification from the same draws, the
//! measurement, G's singular values, the L-curve, its corner, the discrepancy principle's λ and the regularized
//! solutions. Texts exactly; numbers to RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_models::chain::ChainSystem;
use vib_models::force_id::{
    LAMBDAS, Output, SAMPLES, Shape, discrepancy, error, force_history, l_curve, markov, set_up, step_for, tikhonov,
    tsvd,
};
use vib_models::frf_draws::DRAWS;
use vib_models::frf_matrix::{Frf, frf_matrix, modal_frf_terms};
use vib_models::modal::modal_analysis;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "frf_matrix.json",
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

fn rows(xs: &[Vec<c64>]) -> Value {
    Value::Array(xs.iter().map(|r| pairs(r)).collect())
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

fn frf(h: &Frf) -> Value {
    Value::Array(h.iter().map(|m| rows(m)).collect())
}

#[test]
fn every_chain_s_frf_matrix_and_its_modal_terms() {
    let f = fixture();
    let freqs = arr(&f["freqs"]);
    for (name, c) in f["chains"].as_object().unwrap() {
        let s = chain(c);
        let r = modal_analysis(&s).unwrap();
        same(&frf(&frf_matrix(&s, &freqs)), &c["H"], &format!("{name}.H"));
        for (key, exact) in [("exact", true), ("classical", false)] {
            let terms = modal_frf_terms(&s, &r, exact).unwrap();
            let found = Value::Array(
                terms
                    .iter()
                    .map(|t| {
                        json!({
                            "label": t.label,
                            "mode": t.mode,
                            "fn_hz": num(t.fn_hz),
                            "zeta": num(if t.zeta.abs() < 1e-12 { 0.0 } else { t.zeta }),
                            "poles": pairs(&t.poles),
                            "H": frf(&t.evaluate(&freqs)),
                        })
                    })
                    .collect(),
            );
            same(&found, &c[key], &format!("{name}.{key}"));
        }
    }
}

#[test]
fn the_draws_are_numpys() {
    let f = fixture();
    let want = arr(&f["draws"]);
    for (i, (got, w)) in DRAWS.iter().zip(&want).enumerate() {
        assert!(
            (got - w).abs() <= 1e-9 * w.abs().max(1.0),
            "draw {i}: {got} against {w}"
        );
    }
}

#[test]
fn force_identification_from_the_same_draws() {
    let f = fixture();
    let draws = arr(&f["draws"]);
    for (name, c) in f["force_id"].as_object().unwrap() {
        let s = chain(c);
        let h = step_for(&s, SAMPLES, 4.0);
        same(&num(h), &c["h"], &format!("{name}.h"));
        for shape in Shape::ALL {
            let found = force_history(shape, SAMPLES, h, 0.1, &draws).unwrap();
            same(
                &nums(&found),
                &c["shapes"][shape.name()],
                &format!("{name}.{}", shape.name()),
            );
        }
        let force = c["force"].as_u64().unwrap() as usize;
        let sensors: Vec<usize> = c["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let truth = force_history(Shape::Double, SAMPLES, h, 0.1, &draws).unwrap();
        for output in Output::ALL {
            let want = &c[output.name()];
            let path = format!("{name}.{}", output.name());
            let g = markov(&s, force, &sensors, output, h, SAMPLES);
            let first: Vec<Value> = (0..g.rows).map(|i| nums(&g.row(i)[..3])).collect();
            same(&Value::Array(first), &want["G"], &format!("{path}.G"));
            let p = set_up(g, &truth, 0.02, &draws).unwrap();
            same(&nums(&p.y), &want["y"], &format!("{path}.y"));
            same(&num(p.noise), &want["noise"], &format!("{path}.noise"));
            same(&nums(&p.s), &want["s"], &format!("{path}.s"));
            let curve = l_curve(&p, LAMBDAS);
            same(&nums(&curve.lams), &want["lams"], &format!("{path}.lams"));
            same(&nums(&curve.residual), &want["residual"], &format!("{path}.residual"));
            same(&nums(&curve.size), &want["size"], &format!("{path}.size"));
            same(&num(curve.corner), &want["corner"], &format!("{path}.corner"));
            let lam = discrepancy(&p);
            same(&num(lam), &want["discrepancy"], &format!("{path}.discrepancy"));
            for (key, l) in [("corner", curve.corner), ("discrepancy", lam)] {
                same(
                    &nums(&tikhonov(&p, l)),
                    &want["tikhonov"][key],
                    &format!("{path}.tikhonov.{key}"),
                );
            }
            for k in [10, 40] {
                same(
                    &nums(&tsvd(&p, k)),
                    &want["tsvd"][k.to_string()],
                    &format!("{path}.tsvd.{k}"),
                );
            }
            same(
                &num(error(&tikhonov(&p, curve.corner), &truth)),
                &want["error"],
                &format!("{path}.error"),
            );
        }
    }
}
