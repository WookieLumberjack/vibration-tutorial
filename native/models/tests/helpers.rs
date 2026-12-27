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
