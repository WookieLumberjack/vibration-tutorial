//! State-space modes' core against the Python's numbers (`tests/golden/state_modes.json`; `tests/golden.py` says
//! what it holds): for each system, A's modes, the four bases and A in each, their coupling and what each pair
//! passes, the complex columns, coordinates, and guessed shapes with the λ they ask for.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::bases::TwoMass;
use vib_models::state_modes::{self as sm, M4, Pair};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "state_modes.json",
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
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest in its array.
fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs())).max(1e-300);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!(
            (f - w).abs() <= RTOL * scale,
            "{what}[{i}]: {f} against {w} (of {scale})"
        );
    }
}

/// A scalar to RTOL of `scale` (its natural size: a zero's is the thing it's beside).
fn near(found: f64, want: &Value, scale: f64, what: &str) {
    let w = number(want);
    assert!(
        (found - w).abs() <= RTOL * scale.max(w.abs()),
        "{what}: {found} against {w}"
    );
}

fn complex(z: &[c64]) -> Vec<f64> {
    z.iter().flat_map(|v| [v.re, v.im]).collect()
}

fn m4(a: &M4) -> Vec<f64> {
    a.iter().flatten().copied().collect()
}

fn pair(p: &Pair) -> Vec<f64> {
    p.iter().flatten().copied().collect()
}

fn ratio(v: &Value) -> c64 {
    let a = flat(v);
    c64::new(a[0], a[1])
}

#[test]
fn every_system_matches_the_python() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 7);
    for (name, case) in cases {
        let s = flat(&case["system"]);
        let p = TwoMass {
            m1: s[0],
            m2: s[1],
            k1: s[2],
            k2: s[3],
            k3: s[4],
            c: s[5],
        };
        let (m, c, k) = p.matrices();
        let a = sm::a_matrix(&m, &c, &k);
        let modes = sm::state_modes(&m, &c, &k);
        let want = case["modes"].as_array().unwrap();
        assert_eq!(modes.len(), want.len(), "{name}: modes");
        for (r, (mode, w)) in modes.iter().zip(want).enumerate() {
            let what = format!("{name}: mode {r}");
            close(
                &complex(&mode.eigenvalues),
                &flat(&w["eigenvalues"]),
                &format!("{what} λ"),
            );
            close(&complex(&mode.shape), &flat(&w["shape"]), &format!("{what} ψ"));
            close(&pair(&mode.columns), &flat(&w["columns"]), &format!("{what} columns"));
            assert_eq!(mode.swings(), w["swings"].as_bool().unwrap(), "{what} swings");
            let n = mode.natural();
            near(mode.sigma(), &w["sigma"], n, &format!("{what} σ"));
            near(mode.omega(), &w["omega"], n, &format!("{what} ω"));
            near(n, &w["natural"], n, &format!("{what} |λ|"));
            near(mode.zeta(), &w["zeta"], 1.0, &format!("{what} ζ"));
            near(mode.phase(), &w["phase"], 180.0, &format!("{what} phase"));
            close(
                &complex(&[sm::ratio(mode)]),
                &flat(&w["ratio"]),
                &format!("{what} ratio"),
            );
        }
        let own: Vec<f64> = (0..2).map(|i| sm::own_frequency(&m, &k, i)).collect();
        close(&own, &flat(&case["own_frequency"]), &format!("{name}: ω̂"));
        let (omega, v) = sm::undamped_modes(&m, &k);
        let mut found = omega.to_vec();
        found.extend(v.iter().flatten());
        close(
            &found,
            &flat(&case["undamped_modes"]),
            &format!("{name}: undamped modes"),
        );
        let ratios = [c64::new(0.8, 0.3), c64::new(-1.2, -0.1)];
        for (bname, w) in case["bases"].as_object().unwrap() {
            let what = format!("{name}: {bname}");
            let b = if bname == "shape" {
                sm::shape_basis(&m, &c, &k, ratios)
            } else {
                sm::basis(bname, &m, &c, &k)
            };
            close(&m4(&b), &flat(&w["B"]), &format!("{what} B"));
            let ab = sm::in_basis(&b, &a);
            close(&m4(&ab), &flat(&w["in_basis"]), &format!("{what} B⁻¹AB"));
            near(sm::coupling(&ab), &w["coupling"], 1.0, &format!("{what} coupling"));
            for r in 0..2 {
                near(sm::passed(&ab, r), &w["passed"][r], 1.0, &format!("{what} passed {r}"));
            }
            let z = [[0.03, -0.01, 0.2, 0.5], [0.0, 0.02, -0.4, 0.1]];
            let wz: Vec<f64> = sm::coordinates(&b, &z).iter().flatten().copied().collect();
            close(&wz, &flat(&w["coordinates"]), &format!("{what} coordinates"));
        }
        let y = sm::complex_columns(&sm::state_basis(&m, &c, &k), [modes[0].swings(), modes[1].swings()]);
        let yf: Vec<c64> = y.iter().flatten().copied().collect();
        close(&complex(&yf), &flat(&case["complex_columns"]), &format!("{name}: Y"));
        for (i, g) in case["guessed"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name}: guess {i}");
            let (psi, lam) = sm::guessed_mode(&m, &c, &k, ratio(&g["ratio"]));
            close(&complex(&psi), &flat(&g["shape"]), &format!("{what} ψ"));
            close(&complex(&[lam]), &flat(&g["lambda"]), &format!("{what} λ"));
            close(
                &pair(&sm::pair_columns(&psi, lam)),
                &flat(&g["pair"]),
                &format!("{what} pair"),
            );
        }
    }
}
