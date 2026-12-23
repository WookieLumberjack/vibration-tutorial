//! What the Frame builder's golden tests share: a frame from its plain form (`core/plain.py`), and numbers compared
//! to the fixtures' ten digits.

#![allow(dead_code)] // each test uses its own share

use faer::c64;
use serde_json::Value;
use vib_models::frame::{self as fr, Element, Frame, Kind, Material, Node, Section, Shape, Support, Theory};

pub fn fixture(name: &str) -> Value {
    let path: std::path::PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

pub fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        Value::Bool(b) => f64::from(*b),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

pub fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

pub fn complex(v: &Value) -> Vec<c64> {
    let (re, im) = (flat(&v["re"]), flat(&v["im"]));
    re.iter().zip(&im).map(|(r, i)| c64::new(*r, *i)).collect()
}

/// Close to `want` within `rtol` of the largest |want| (NaN matching NaN).
pub fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: {} values, the Python has {}",
        got.len(),
        want.len()
    );
    let scale = want
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

/// `close`, but within `floor` too: where the fixture wrote round-off as 0.
pub fn close_floor(what: &str, got: &[f64], want: &[f64], rtol: f64, floor: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: {} values, the Python has {}",
        got.len(),
        want.len()
    );
    let scale = want
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0f64, |m, x| m.max(x.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!(
            (g - w).abs() <= (rtol * scale).max(floor),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

pub fn close_c(what: &str, got: &[c64], want: &[c64], rtol: f64) {
    let scale = want.iter().fold(0.0f64, |m, x| m.max(x.norm())).max(1e-300);
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

pub fn material(v: &Value) -> Material {
    let name = v["name"].as_str().unwrap();
    let m = fr::MATERIALS
        .into_iter()
        .find(|m| m.name == name)
        .expect("a material of the page's");
    assert_eq!(
        (m.e, m.nu, m.rho),
        (number(&v["E"]), number(&v["nu"]), number(&v["rho"]))
    );
    m
}

pub fn section(v: &Value) -> Section {
    Section {
        shape: if v["shape"] == "TUBE" {
            Shape::Tube
        } else {
            Shape::Rectangle
        },
        depth: number(&v["depth"]),
        width: number(&v["width"]),
        wall: number(&v["wall"]),
    }
}

/// A frame from its plain form (`core/plain.py`).
pub fn frame(v: &Value) -> Frame {
    let nodes = v["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            Node::new(
                number(&n["x"]),
                number(&n["y"]),
                Support::from_key(n["support"].as_str().unwrap()).unwrap(),
            )
        })
        .collect();
    let elements = v["elements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Element {
            kind: Kind::from_key(e["kind"].as_str().unwrap()).unwrap(),
            i: e["i"].as_u64().unwrap() as usize,
            j: e["j"].as_u64().map(|j| j as usize),
            material: material(&e["material"]),
            section: section(&e["section"]),
            value: number(&e["value"]),
            inertia: number(&e["inertia"]),
            anchor: e["anchor"].as_array().map(|a| (number(&a[0]), number(&a[1]))),
        })
        .collect();
    Frame {
        nodes,
        elements,
        lumped: v["lumped"].as_bool().unwrap(),
        theory: if v["theory"] == "TIMOSHENKO" {
            Theory::Timoshenko
        } else {
            Theory::Euler
        },
        zeta: number(&v["zeta"]),
    }
}

/// The same frame, its numbers to the fixture's ten digits.
pub fn same(what: &str, got: &Frame, want: &Frame) {
    let round = |f: &Frame| {
        let r = |x: f64| {
            if x == 0.0 {
                0.0
            } else {
                format!("{x:.9e}").parse::<f64>().unwrap()
            }
        };
        let mut f = f.clone();
        for n in &mut f.nodes {
            (n.x, n.y) = (r(n.x), r(n.y));
        }
        for e in &mut f.elements {
            e.value = r(e.value);
            e.anchor = e.anchor.map(|(x, y)| (r(x), r(y)));
        }
        f
    };
    assert_eq!(round(got), round(want), "{what}");
}

/// The flags in v, nested lists flattened in order.
pub fn bools(v: &Value) -> Vec<bool> {
    match v {
        Value::Array(a) => a.iter().flat_map(bools).collect(),
        _ => vec![v.as_bool().unwrap()],
    }
}
