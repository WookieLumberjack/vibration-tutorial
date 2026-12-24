//! What the Rotor builder's golden tests share: a rotor from its plain form (`tests/golden.py`'s `plain`), and
//! numbers compared to the fixtures' ten digits.

#![allow(dead_code)] // each test uses its own share

use std::path::PathBuf;

use faer::{Mat, c64};
use serde_json::Value;
use vib_models::fluid_bearing::JournalBearing;
use vib_models::frame::{MATERIALS, Material};
use vib_models::magnetic_bearing::MagneticBearing;
use vib_models::rotor_builder::{Bearing, BearingKind, Disc, Pedestal, Rotor, Seal, Section, Theory};

pub const RTOL: f64 = 1e-6;

pub fn fixture(name: &str) -> Value {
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

pub fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

pub fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

pub fn close_to(found: &[f64], want: &[f64], scale: f64, rtol: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = (f.is_nan() && w.is_nan()) || f == w || (f - w).abs() <= rtol * scale;
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

pub fn close(found: &[f64], want: &[f64], what: &str) {
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0_f64, |m, w| m.max(w.abs()));
    close_to(found, want, scale, RTOL, what);
}

/// Damping ratios, kept to 1e-6 in the fixture: to 2e-6 absolute.
pub fn ratio_close(found: &[f64], want: &[f64], what: &str) {
    close_to(found, want, 1.0, 2e-6, what);
}

/// Whirl ratios, in [-1, 1], to 1e-5 of 1 (as `tests/rotor.rs`' `whirl_close`): a close pair's shapes, so its
/// whirls, are to about 1e-6 from either solver.
pub fn whirl_close(found: &[f64], want: &[f64], what: &str) {
    close_to(found, want, 1.0, 1e-5, what);
}

pub fn mat(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

pub fn material(v: &Value) -> Material {
    let name = v["name"].as_str().unwrap();
    let m = MATERIALS
        .iter()
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("no material {name}"));
    assert_eq!(m.e, number(&v["E"]));
    *m
}

pub fn film(j: &Value) -> JournalBearing {
    JournalBearing {
        length: number(&j["length"]),
        diameter: number(&j["diameter"]),
        clearance: number(&j["clearance"]),
        viscosity: number(&j["viscosity"]),
        load: number(&j["load"]),
    }
}

pub fn magnet(j: &Value) -> MagneticBearing {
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

/// The Python's `Rotor`, from its plain form.
pub fn rotor(v: &Value) -> Rotor {
    let list = |k: &str| v[k].as_array().unwrap().clone();
    let f = |o: &Value, k: &str| number(&o[k]);
    Rotor {
        sections: list("sections")
            .iter()
            .map(|s| {
                Section::new(
                    f(s, "length"),
                    f(s, "outer"),
                    f(s, "inner"),
                    material(&s["material"]),
                    f(s, "elements") as usize,
                )
            })
            .collect(),
        discs: list("discs")
            .iter()
            .map(|d| Disc {
                z: f(d, "z"),
                mass: f(d, "mass"),
                ip: f(d, "ip"),
                id: f(d, "id"),
                diameter: f(d, "diameter"),
                thickness: f(d, "thickness"),
                name: d["name"].as_str().unwrap().into(),
                unbalance: f(d, "unbalance"),
                unbalance_angle: f(d, "unbalance_angle"),
            })
            .collect(),
        bearings: list("bearings")
            .iter()
            .map(|b| Bearing {
                z: f(b, "z"),
                kind: match b["kind"].as_str().unwrap() {
                    "SPRINGS" => BearingKind::Springs,
                    "FILM" => BearingKind::Film,
                    "MAGNET" => BearingKind::Magnet,
                    k => panic!("{k}"),
                },
                kxx: f(b, "kxx"),
                kyy: f(b, "kyy"),
                kxy: f(b, "kxy"),
                kyx: f(b, "kyx"),
                cxx: f(b, "cxx"),
                cyy: f(b, "cyy"),
                film: film(&b["film"]),
                magnet: magnet(&b["magnet"]),
                pedestal: (!b["pedestal"].is_null()).then(|| {
                    let p = &b["pedestal"];
                    Pedestal {
                        mx: f(p, "mx"),
                        my: f(p, "my"),
                        kx: f(p, "kx"),
                        ky: f(p, "ky"),
                        cx: f(p, "cx"),
                        cy: f(p, "cy"),
                    }
                }),
            })
            .collect(),
        seals: list("seals")
            .iter()
            .map(|s| Seal {
                z: f(s, "z"),
                k: f(s, "k"),
                c: f(s, "c"),
                swirl: f(s, "swirl"),
                mass: f(s, "mass"),
            })
            .collect(),
        theory: match v["theory"].as_str().unwrap() {
            "TIMOSHENKO" => Theory::Timoshenko,
            _ => Theory::Rayleigh,
        },
        gravity: number(&v["gravity"]),
        internal: number(&v["internal"]),
    }
}

pub fn complex(v: &Value) -> c64 {
    c64::new(number(&v["re"]), number(&v["im"]))
}
