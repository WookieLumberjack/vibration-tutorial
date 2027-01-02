//! What the tests share, in place of a copy a file (#923).

use std::path::{Path, PathBuf};

use serde_json::Value;

/// The golden fixture `name` (`tests/golden/<name>`, `tests/golden.py` writes them), read.
pub fn golden(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// `number`, as `theory/<notes>.html` shows it ("1.7 %" gives 1.7): fails if the notes don't (#1073 RST-2). The
/// Rust's `quoted`, as `tests/notes_quoting.py`'s: which numbers a notes file shows is the Python's to read (one
/// reading of the HTML), written for these tests to `notes_numbers.json` beside them for every notes file a Rust
/// test quotes; `tests/test_tutorial_numbers.py` checks it's current and counts these calls as ties (two string
/// literals, as the Python's).
pub fn quoted(notes: &str, number: &str) -> f64 {
    static NUMBERS: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let numbers = NUMBERS.get_or_init(|| {
        let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests", "notes_numbers.json"]
            .iter()
            .collect();
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).unwrap()
    });
    let shown = numbers[notes].as_array().unwrap_or_else(|| {
        panic!("{notes}: not in notes_numbers.json; write it with VIB_WRITE_GOLDEN=1 uv run pytest tests/test_tutorial_numbers.py")
    });
    assert!(
        shown.iter().any(|n| n.as_str() == Some(number)),
        "{notes}.html doesn't quote {number}"
    );
    number.trim_end_matches(" %").parse().unwrap()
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
    if let Some(why) = mismatch(what, got, want, rtol) {
        panic!("{why}");
    }
}

/// Where `got` first misses `want`, as `close` judges, if it does.
fn mismatch(what: &str, got: &[f64], want: &[f64], rtol: f64) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!(
            "{what}: length {} against the Python's {}",
            got.len(),
            want.len()
        ));
    }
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
        if !same {
            return Some(format!("{what}[{i}]: {g}, the Python's {w} (of {scale})"));
        }
    }
    None
}

// The bless mode (#950 B4, decision 5): when a model changes on purpose, `VIB_BLESS=1 cargo test -p vib-models
// <page>` writes the Rust's values into that page's fixture where they no longer match, instead of failing, and
// marks the fixture as the Rust's (`"written"`: by, os, arch, cpu), which `tests/test_golden.py` then leaves to the
// Rust. A test compares by `near` (or `near_nan`) on a node of `fixture(name)` to take part: the node's place in the
// fixture is found by its address, its text replaced in place, so the rest of the file (its keys' order, its
// numbers' digits) is untouched and the diff shows just what moved. Review that diff before committing it.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

static FIXTURES: LazyLock<Mutex<HashMap<String, &'static Value>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static WRITING: Mutex<()> = Mutex::new(());

fn golden_path(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect()
}

/// The golden fixture `name`, read once and kept for the run, so `near` can find where a node of it sits.
pub fn fixture(name: &str) -> &'static Value {
    let mut kept = FIXTURES.lock().unwrap();
    kept.entry(name.to_string()).or_insert_with(|| {
        let path = golden_path(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Box::leak(Box::new(serde_json::from_str(&text).unwrap()))
    })
}

/// A step from a JSON value to one inside it.
#[derive(Clone, Debug, PartialEq)]
enum Step {
    Key(String),
    Index(usize),
}

/// Where `node` sits in `root`, if it's in there.
fn place(root: &Value, node: &Value) -> Option<Vec<Step>> {
    if std::ptr::eq(root, node) {
        return Some(Vec::new());
    }
    let inner: Box<dyn Iterator<Item = (Step, &Value)>> = match root {
        Value::Object(map) => Box::new(map.iter().map(|(k, v)| (Step::Key(k.clone()), v))),
        Value::Array(items) => Box::new(items.iter().enumerate().map(|(i, v)| (Step::Index(i), v))),
        _ => return None,
    };
    for (step, value) in inner {
        if let Some(mut rest) = place(value, node) {
            rest.insert(0, step);
            return Some(rest);
        }
    }
    None
}

/// The fixture `want` is a node of, and its place there.
fn whose(want: &Value) -> Option<(String, Vec<Step>)> {
    let kept = FIXTURES.lock().unwrap();
    kept.iter()
        .find_map(|(name, root)| place(root, want).map(|p| (name.clone(), p)))
}

/// `got` against the fixture's node `want` (its numbers flattened, nulls skipped), as `close`; under
/// `VIB_BLESS=1`, written into the fixture where it doesn't match.
pub fn near(what: &str, got: &[f64], want: &Value, rtol: f64) {
    compare_or_bless(what, got, want, rtol, false);
}

/// As `near`, a null in `want` a gap (NaN) in `got`.
pub fn near_nan(what: &str, got: &[f64], want: &Value, rtol: f64) {
    compare_or_bless(what, got, want, rtol, true);
}

fn compare_or_bless(what: &str, got: &[f64], want: &Value, rtol: f64, gaps: bool) {
    let wanted = if gaps { flat_nan(want) } else { flat(want) };
    let Some(why) = mismatch(what, got, &wanted, rtol) else {
        return;
    };
    if std::env::var("VIB_BLESS").as_deref() != Ok("1") {
        panic!("{why}");
    }
    let (name, steps) =
        whose(want).unwrap_or_else(|| panic!("{what}: not a node of a fixture(), so it can't be blessed"));
    bless(&golden_path(&name), &steps, &reshaped(want, got, gaps));
}

/// `got` in `want`'s shape (its numbers in order, a null left a null unless `gaps` takes a value for it), or as a
/// flat array if their counts differ (the model's length changed).
fn reshaped(want: &Value, got: &[f64], gaps: bool) -> Value {
    fn fill(want: &Value, got: &mut std::slice::Iter<f64>, gaps: bool) -> Option<Value> {
        Some(match want {
            Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, got, gaps)).collect::<Option<_>>()?),
            Value::Null if !gaps => Value::Null,
            _ => json_number(*got.next()?),
        })
    }
    let mut it = got.iter();
    match fill(want, &mut it, gaps) {
        Some(v) if it.next().is_none() => v,
        _ => Value::Array(got.iter().map(|&x| json_number(x)).collect()),
    }
}

/// A number as the fixtures write one: a non-finite one as the Python's text, a NaN as null.
fn json_number(x: f64) -> Value {
    if x.is_nan() {
        Value::Null
    } else if x.is_infinite() {
        Value::String(if x > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
    }
}

/// The machine writing, for the fixture's `"written"`: the floating point a fixture holds depends on it.
pub fn machine() -> Value {
    let cpu = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| {
            t.lines().find_map(|l| {
                l.strip_prefix("model name")
                    .map(|r| r.trim_start_matches([' ', '\t', ':']).to_string())
            })
        })
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    } else {
        std::env::var("PROCESSOR_IDENTIFIER").ok()
    };
    serde_json::json!({"by": "rust", "os": std::env::consts::OS, "arch": std::env::consts::ARCH, "cpu": cpu.unwrap_or_default()})
}

/// Write `value` at `steps` in the fixture at `path`, in place, and mark the file the Rust's.
fn bless(path: &Path, steps: &[Step], value: &Value) {
    let _one = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let text = std::fs::read_to_string(path).unwrap();
    let span = span(&text, steps).unwrap_or_else(|| panic!("{}: no value at {steps:?}", path.display()));
    let mut text = format!(
        "{}{}{}",
        &text[..span.0],
        serde_json::to_string(value).unwrap(),
        &text[span.1..]
    );
    let written = serde_json::to_string(&machine()).unwrap();
    match span_of_key(&text, "written") {
        Some((a, b)) => text.replace_range(a..b, &written),
        None => {
            let open = text.find('{').expect("a fixture is an object");
            let rest = text[open + 1..].trim_start();
            let comma = if rest.starts_with('}') { "" } else { "," };
            text.insert_str(open + 1, &format!("\"written\":{written}{comma}"));
        }
    }
    std::fs::write(path, text).unwrap();
    eprintln!("blessed {} at {steps:?}", path.display());
}

fn span_of_key(text: &str, key: &str) -> Option<(usize, usize)> {
    span(text, &[Step::Key(key.into())])
}

/// The byte range of the value at `steps` in the JSON `text`.
fn span(text: &str, steps: &[Step]) -> Option<(usize, usize)> {
    let b = text.as_bytes();
    let mut at = skip_ws(b, 0);
    for step in steps {
        match (step, b.get(at)?) {
            (Step::Key(key), b'{') => {
                at = skip_ws(b, at + 1);
                loop {
                    if b.get(at)? == &b'}' {
                        return None;
                    }
                    let end = value_end(b, at)?;
                    let name: String = serde_json::from_str(&text[at..end]).ok()?;
                    at = skip_ws(b, end);
                    at = skip_ws(b, at + 1); // the colon
                    if &name == key {
                        break;
                    }
                    at = skip_ws(b, value_end(b, at)?);
                    if b.get(at)? == &b',' {
                        at = skip_ws(b, at + 1);
                    }
                }
            }
            (Step::Index(i), b'[') => {
                at = skip_ws(b, at + 1);
                for _ in 0..*i {
                    at = skip_ws(b, value_end(b, at)?);
                    if b.get(at)? != &b',' {
                        return None;
                    }
                    at = skip_ws(b, at + 1);
                }
                if b.get(at)? == &b']' {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some((at, value_end(b, at)?))
}

fn skip_ws(b: &[u8], mut at: usize) -> usize {
    while b.get(at).is_some_and(|c| c.is_ascii_whitespace()) {
        at += 1;
    }
    at
}

/// Where the JSON value starting at `at` ends.
fn value_end(b: &[u8], at: usize) -> Option<usize> {
    match b.get(at)? {
        b'"' => {
            let mut i = at + 1;
            loop {
                match b.get(i)? {
                    b'\\' => i += 2,
                    b'"' => return Some(i + 1),
                    _ => i += 1,
                }
            }
        }
        b'{' | b'[' => {
            let (mut depth, mut i) = (0usize, at);
            loop {
                match b.get(i)? {
                    b'"' => {
                        i = value_end(b, i)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(i + 1);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        _ => {
            let mut i = at;
            while b
                .get(i)
                .is_some_and(|c| !matches!(c, b',' | b'}' | b']') && !c.is_ascii_whitespace())
            {
                i += 1;
            }
            Some(i)
        }
    }
}

#[test]
fn bless_writes_what_moved_in_place_and_marks_the_fixture() {
    let dir = std::env::temp_dir().join(format!("vib-bless-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let original = r#"{"about":"x","cases":{"a":{"outputs":{"y":[[1.0,2.5],[3,null]],"z":"keep"}},"b":[7,8]}}"#;
    std::fs::write(dir.join("t.json"), original).unwrap();
    let text = std::fs::read_to_string(dir.join("t.json")).unwrap();
    let root: Value = serde_json::from_str(&text).unwrap();
    let y = &root["cases"]["a"]["outputs"]["y"];
    let steps = place(&root, y).unwrap();
    assert_eq!(
        steps,
        vec![
            Step::Key("cases".into()),
            Step::Key("a".into()),
            Step::Key("outputs".into()),
            Step::Key("y".into())
        ]
    );
    assert_eq!(
        &text[span(&text, &steps).unwrap().0..span(&text, &steps).unwrap().1],
        "[[1.0,2.5],[3,null]]"
    );
    assert_eq!(
        span(
            &text,
            &[Step::Key("cases".into()), Step::Key("b".into()), Step::Index(1)]
        )
        .map(|(a, b)| &text[a..b]),
        Some("8")
    );
    assert_eq!(
        reshaped(y, &[1.0, 2.0, 3.0], false),
        serde_json::json!([[1.0, 2.0], [3.0, null]])
    );
    assert_eq!(
        reshaped(y, &[1.0, 2.0], false),
        serde_json::json!([1.0, 2.0]),
        "a new length, flat"
    );
    bless(&dir.join("t.json"), &steps, &reshaped(y, &[1.0, 2.0, 3.0], false));
    let blessed = std::fs::read_to_string(dir.join("t.json")).unwrap();
    assert!(blessed.starts_with(r#"{"written":{"#) && blessed.contains(r#""by":"rust""#));
    assert!(
        blessed.ends_with(r#""cases":{"a":{"outputs":{"y":[[1.0,2.0],[3.0,null]],"z":"keep"}},"b":[7,8]}}"#),
        "{blessed}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
