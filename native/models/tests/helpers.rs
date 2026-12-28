//! What the tests share, in place of a copy a file (#923).

use std::path::PathBuf;

use serde_json::Value;

/// The golden fixture `name` (`tests/golden/<name>`, `tests/golden.py` writes them), read.
pub fn golden(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A fixture's number: a JSON number, or the Python's text for one ("inf", "nan", "1e-3"); null is NaN, a bool
/// 0 or 1.
pub fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

/// A fixture's numbers, nested arrays flattened in order; a null (a value the Python left out) is skipped.
pub fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => Vec::new(),
        _ => vec![number(v)],
    }
}

/// As `flat`, but a null kept in its place, as NaN (a gap in a curve).
pub fn flat_nan(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat_nan).collect(),
        _ => vec![number(v)],
    }
}

/// `got` against the fixture's `want`, each within `rtol` of the largest finite value wanted; a NaN or an infinity
/// wanted must be met exactly.
pub fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (g - w).abs() <= rtol * scale
        } else {
            w.is_nan() && g.is_nan() || g == w
        };
        assert!(same, "{what}[{i}]: {g}, the Python's {w} (of {scale})");
    }
}
