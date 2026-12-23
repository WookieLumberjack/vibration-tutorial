//! Continuous systems' live run against the Python's (`tests/golden/live_continuum.json`; `tests/golden.py` says
//! what it holds): each script's actions replayed, and after each the time, both bodies' fields, which windows
//! have landed and the points landed so far.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::beams_plates::{Material, Plate, Theory};
use vib_models::continuum::{Continuum, End, Kind, Scheme};
use vib_models::continuum_bodies::MeshSpec;
use vib_models::live_continuum::{At, Drive, LiveContinuum, Medium, Setup, pace};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_continuum.json",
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
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest in its array, or to `floor` if that's looser.
fn close(found: &[f64], want: &Value, floor: f64, what: &str) {
    let want = flat(want);
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
    let tol = (RTOL * scale).max(floor);
    for (i, (f, w)) in found.iter().zip(&want).enumerate() {
        assert!((f - w).abs() <= tol, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn medium(v: &Value) -> Medium {
    let f = |k: &str| number(&v[k]);
    if let Some(p) = v.get("plate") {
        return Medium::Plate(Plate {
            a: number(&p["a"]),
            b: number(&p["b"]),
            thickness: number(&p["thickness"]),
            material: Material::default(),
            circular: p["circular"].as_bool().unwrap(),
        });
    }
    let s = |k: &str| v[k].as_str().unwrap();
    Medium::Continuum(Continuum {
        kind: Kind::from_name(s("kind")).unwrap(),
        length: f("length"),
        left: End::from_name(s("left")).unwrap(),
        right: End::from_name(s("right")).unwrap(),
        tension: f("tension"),
        line_density: f("line_density"),
        modulus: f("modulus"),
        density: f("density"),
        width: f("width"),
        depth: f("depth"),
    })
}

fn setup(v: &Value) -> Setup {
    let m = &v["mesh"];
    let theory = match v["theory"].as_str().unwrap() {
        "EULER" => Theory::Euler,
        "RAYLEIGH" => Theory::Rayleigh,
        "SHEAR" => Theory::Shear,
        "TIMOSHENKO" => Theory::Timoshenko,
        other => panic!("theory {other}"),
    };
    let out = Setup {
        medium: medium(&v["medium"]),
        mesh: MeshSpec {
            elements: m["elements"].as_u64().unwrap() as usize,
            scheme: Scheme::from_name(m["scheme"].as_str().unwrap()).unwrap(),
            cell_ratio: number(&m["cell_ratio"]),
            joint_at: m["joint_at"].as_f64(),
            joint_ratio: number(&m["joint_ratio"]),
            matched: m["matched"].as_bool().unwrap(),
        },
        theory,
        damping: number(&v["damping"]),
        poisson: number(&v["poisson"]),
    };
    out.check().expect("the fixture's setups run");
    out
}

fn drive(v: &Value) -> Drive {
    Drive {
        amplitude: number(&v["amplitude"]),
        freq_hz: number(&v["freq_hz"]),
        at: (number(&v["at"][0]), number(&v["at"][1])),
    }
}

fn at(v: &Value) -> At {
    let a = flat(v);
    if a.len() == 1 {
        At::Along(a[0])
    } else {
        At::Point(a[0], a[1])
    }
}

fn check(live: &LiveContinuum, want: &Value, what: &str) {
    close(&[live.t], &want["t"], 0.0, &format!("{what}: t"));
    let (u, v) = live.continuum_fields();
    let step = if live.setup.plate() { 37 } else { 40 };
    let every = |x: &[f64]| -> Vec<f64> { x.iter().step_by(step).copied().collect() };
    close(
        &every(&u),
        &want["continuum"][0],
        1e-15,
        &format!("{what}: continuum u"),
    );
    close(
        &every(&v),
        &want["continuum"][1],
        1e-12,
        &format!("{what}: continuum v"),
    );
    if live.mesh.is_some() {
        let (x, w) = live.mesh_fields();
        close(&x, &want["mesh"][0], 1e-15, &format!("{what}: mesh x"));
        close(&w, &want["mesh"][1], 1e-12, &format!("{what}: mesh v"));
    } else {
        assert!(want.get("mesh").is_none(), "{what}: no mesh");
    }
    let landed: Vec<bool> = live.windows.iter().map(|w| w.landed).collect();
    let want_landed: Vec<bool> = want["landed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_bool().unwrap())
        .collect();
    assert_eq!(landed, want_landed, "{what}: landed");
    let points = want["points"].as_array().unwrap();
    assert_eq!(live.recorder.points.len(), points.len(), "{what}: points");
    for (p, w) in live.recorder.points.iter().zip(points) {
        close(
            &[p.freq_hz, p.kappa],
            &Value::Array(w.as_array().unwrap()[..2].to_vec()),
            0.0,
            &format!("{what}: point"),
        );
        assert_eq!(p.body.name(), w[2].as_str().unwrap(), "{what}: point's body");
        assert_eq!(p.travels, w[3].as_bool().unwrap(), "{what}: point travels");
    }
    close(&live.edits, &want["edits"], 0.0, &format!("{what}: edits"));
}

#[test]
fn the_live_run_matches_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        let mut live = LiveContinuum::new(setup(&case["inputs"]["setup"]), drive(&case["inputs"]["drive"]));
        for (k, step) in case["outputs"]["steps"].as_array().unwrap().iter().enumerate() {
            let act = &step["action"];
            let what = format!("{name}, step {k} ({})", act["do"]);
            let result = &step["result"];
            match act["do"].as_str().unwrap() {
                "hold" => assert_eq!(
                    live.hold(at(&act["at"]), number(&act["value"])),
                    result.as_bool().unwrap(),
                    "{what}"
                ),
                "let_go" => live.let_go(),
                "tap" => live.tap(at(&act["at"]), number(&act["speed"])),
                "advance" => assert_eq!(
                    live.advance(number(&act["duration"])) as u64,
                    result.as_u64().unwrap(),
                    "{what}"
                ),
                "drive" => live.set_drive(drive(act)),
                "setup" => live.set_setup(setup(&act["setup"])),
                "until_landed" => {
                    let frame = pace(&live.setup) / 60.0;
                    let mut frames = 0;
                    while !live.all_landed() {
                        live.advance(frame);
                        frames += 1;
                        assert!(frames < 20000, "{what}: no point landed");
                    }
                    assert_eq!(frames, result.as_u64().unwrap(), "{what}: frames to land");
                }
                other => panic!("{other}"),
            }
            check(&live, &step["after"], &what);
        }
        seen += 1;
    }
    assert_eq!(seen, 15);
}

#[test]
fn a_setup_the_page_cant_run_is_refused() {
    let string = Continuum::new(Kind::String, 1.0, End::Fixed, End::Fixed);
    let beam = Continuum::new(Kind::Beam, 1.0, End::Pinned, End::Pinned);
    let with = |medium: Continuum, mesh: MeshSpec| Setup {
        mesh,
        ..Setup::new(Medium::Continuum(medium))
    };
    let matched = MeshSpec {
        matched: true,
        ..MeshSpec::new(10)
    };
    let cells = MeshSpec {
        cell_ratio: 3.0,
        ..MeshSpec::new(10)
    };
    assert!(with(beam, matched).check().is_err(), "a beam's matched end");
    assert!(with(beam, cells).check().is_err(), "a beam's two masses a cell");
    let consistent = MeshSpec {
        scheme: Scheme::Consistent,
        ..cells
    };
    assert!(
        with(string, consistent).check().is_err(),
        "a consistent mesh's two masses a cell"
    );
    assert!(
        with(string, MeshSpec { matched: true, ..cells }).check().is_err(),
        "both at once"
    );
    assert!(
        Setup {
            damping: 1.0,
            ..with(string, MeshSpec::new(10))
        }
        .check()
        .is_err(),
        "ζ = 1"
    );
    assert!(with(string, cells).check().is_ok());
}
