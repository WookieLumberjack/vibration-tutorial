//! Continuous systems' media, meshes, beams and plates against the Python's numbers (`tests/golden/continuum.json`;
//! `tests/golden.py` says what it holds): each medium's exact modes, the beam's roots for every pair of ends, the
//! element matrices and dispersion in each scheme, meshes' modes, a shape between the nodes, the errors and the
//! convergence; Timoshenko's and the other theories' branches; the rectangle's and the clamped circle's modes.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::beams_plates::{
    self as bp, Beam, Material, Plate, THEORIES, Theory, beam_frequencies, beam_omega, circular_modes, circular_radial,
    circular_roots, rect_modes,
};
use vib_models::continuum::{
    Continuum, End, FeModel, Kind, SCHEMES, beam_roots, convergence, dispersion, element_matrices, errors, order,
    string_dispersion,
};
use vib_models::numeric::{bessel_ie, bessel_j};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "continuum.json",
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
fn close_to(found: &[f64], want: &[f64], floor: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
    let tol = (RTOL * scale).max(floor);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!((f - w).abs() <= tol, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn close(found: &[f64], want: &Value, what: &str) {
    close_to(found, &flat(want), 0.0, what);
}

/// The same up to its sign: a shape whose largest deflection ties with its mirror image is scaled by whichever
/// round-off makes the larger.
fn close_up_to_sign(found: &[f64], want: &Value, what: &str) {
    let w = flat(want);
    let flip = found.iter().zip(&w).map(|(f, w)| f * w).sum::<f64>() < 0.0;
    let f: Vec<f64> = found.iter().map(|x| if flip { -x } else { *x }).collect();
    close_to(&f, &w, 1e-9, what);
}

fn medium(v: &Value) -> Continuum {
    let s = |k: &str| v[k].as_str().unwrap();
    let f = |k: &str| number(&v[k]);
    Continuum {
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
    }
}

#[test]
fn the_media_and_their_meshes_match_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if name.starts_with("beam") && !name.contains('-') {
            continue; // the roots and the thick beams: below
        }
        let c = medium(&case["inputs"]);
        c.check().unwrap();
        let o = &case["outputs"];
        let what = |k: &str| format!("{name}: {k}");
        close(
            &[c.rigidity(), c.mass_per_length(), c.speed()],
            &Value::from(vec![
                o["rigidity"].clone(),
                o["mass_per_length"].clone(),
                o["speed"].clone(),
            ]),
            &what("the medium"),
        );
        assert_eq!(
            c.rigid_modes() as u64,
            o["rigid_modes"].as_u64().unwrap(),
            "{name}: rigid modes"
        );
        close(&c.exact_wavenumbers(8), &o["exact_wavenumbers"], &what("κ"));
        close(&c.exact_hz(8), &o["exact_hz"], &what("exact Hz"));
        let kappa: Vec<f64> = (0..13).map(|i| 0.5 + (30.0 - 0.5) * i as f64 / 12.0).collect();
        let omega: Vec<f64> = kappa.iter().map(|k| c.omega(*k)).collect();
        close(&omega, &o["omega"], &what("ω"));
        for scheme in SCHEMES {
            let s = scheme.name();
            let h = c.length / 10.0;
            let (ke, me) = element_matrices(&c, h, scheme);
            close(&ke.data, &o[format!("elements {s}")]["K"], &what("K"));
            close(&me.data, &o[format!("elements {s}")]["M"], &what("M"));
            let top = std::f64::consts::PI / h;
            let ks: Vec<f64> = (0..9).map(|i| top * i as f64 / 8.0).collect();
            let d: Vec<f64> = dispersion(&c, h, scheme, &ks).into_iter().flatten().collect();
            close_to(
                &d,
                &flat(&o[format!("dispersion {s}")]),
                1e-6,
                &what(&format!("dispersion {s}")),
            );
            if c.kind != Kind::Beam {
                let ks: Vec<f64> = (0..9).map(|i| 0.1 + (top - 0.1) * i as f64 / 8.0).collect();
                let d: Vec<f64> = ks.iter().map(|k| string_dispersion(&c, h, scheme, *k)).collect();
                close(&d, &o[format!("string_dispersion {s}")], &what("string dispersion"));
            }
            for n in [1, 3, 8] {
                let w = &o[format!("mesh {s} {n}")];
                let model = FeModel::new(c, n, scheme);
                let modes = model.modes();
                let label = what(&format!("mesh {s} {n}"));
                let hz: Vec<f64> = modes.hz.iter().map(|f| if f.abs() < 1e-6 { 0.0 } else { *f }).collect();
                close(&hz, &w["hz"], &format!("{label}: Hz"));
                let free: Vec<u64> = model.free_dofs().iter().map(|i| *i as u64).collect();
                let want: Vec<u64> = w["free_dofs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert_eq!(free, want, "{label}: free DOFs");
                for (k, j) in w["single"].as_array().unwrap().iter().enumerate() {
                    let j = j.as_u64().unwrap() as usize;
                    close_up_to_sign(&modes.shapes[j], &w["shapes"][k], &format!("{label}: shape {j}"));
                }
                if let Some(last) = modes.shapes.last() {
                    let x: Vec<f64> = (0..11).map(|i| c.length * i as f64 / 10.0).collect();
                    close_up_to_sign(&model.field(last, &x), &w["field"], &format!("{label}: field"));
                    close_up_to_sign(
                        &model.deflections(last),
                        &w["deflections"],
                        &format!("{label}: deflections"),
                    );
                }
                let (exact, err) = errors(&model);
                close(&exact, &w["exact"], &format!("{label}: exact"));
                let err: Vec<f64> = err.iter().map(|e| if e.abs() < 1e-12 { 0.0 } else { *e }).collect();
                close_to(&err, &flat(&w["errors"]), 1e-10, &format!("{label}: errors"));
            }
            for mode in [1, 2, 3] {
                let w = &o[format!("convergence {s} {mode}")];
                let (counts, errs) = convergence(&c, scheme, mode);
                let label = what(&format!("convergence {s} {mode}"));
                let want: Vec<usize> = w["counts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                assert_eq!(counts, want, "{label}: counts");
                close_to(&errs, &flat(&w["errors"]), 1e-10, &label);
                match order(&counts, &errs) {
                    Some(p) => close_to(
                        &[(p * 10.0).round() / 10.0],
                        &[number(&w["order"])],
                        1e-9,
                        &format!("{label}: order (as shown)"),
                    ),
                    None => assert!(w["order"].is_null(), "{label}: no order"),
                }
            }
        }
        seen += 1;
    }
    assert_eq!(seen, 10, "every medium");
}

#[test]
fn the_beams_roots_match_the_python() {
    let fx = fixture();
    let roots = &fx["cases"]["beam roots"]["outputs"];
    for (key, want) in roots.as_object().unwrap() {
        let parts: Vec<&str> = key.split(' ').collect();
        let (left, right) = (End::from_name(parts[0]).unwrap(), End::from_name(parts[1]).unwrap());
        let count = parts.get(2).map_or(10, |c| c.parse().unwrap());
        close(&beam_roots(left, right, count), want, key);
    }
}

#[test]
fn the_thick_beams_and_plates_match_the_python() {
    let fx = fixture();
    let o = &fx["cases"]["beams and plates"]["outputs"];
    let beam = Beam::new(1.0, 0.1, 0.05, Material::default());
    let ks = [0.5, 3.0, 10.0, 31.4, 100.0, 300.0];
    let key = |t: Theory| match t {
        Theory::Euler => "EULER",
        Theory::Rayleigh => "RAYLEIGH",
        Theory::Shear => "SHEAR",
        Theory::Timoshenko => "TIMOSHENKO",
    };
    for t in THEORIES {
        let w: Vec<f64> = ks.iter().map(|k| beam_omega(&beam, *k, t, false)).collect();
        close(&w, &o["theories"][key(t)], t.name());
    }
    let upper: Vec<f64> = ks
        .iter()
        .map(|k| beam_omega(&beam, *k, Theory::Timoshenko, true))
        .collect();
    close(&upper, &o["theories"]["TIMOSHENKO upper"], "thickness shear");
    close(
        &beam_frequencies(&beam, 6, Theory::Timoshenko),
        &o["theories"]["frequencies"],
        "frequencies",
    );

    let p = &o["plates"];
    let rect = Plate::default();
    close(
        &[rect.rigidity(), rect.scale()],
        &Value::from(vec![p["rigidity"].clone(), p["scale"].clone()]),
        "D, √(D/ρh)",
    );
    let modes: Vec<f64> = rect_modes(&rect, 30)
        .iter()
        .flat_map(|m| [m.m as f64, m.n as f64, m.freq_hz])
        .collect();
    close(&modes, &p["rect"], "the rectangle's modes");
    for (n, want) in p["circular_roots"].as_object().unwrap() {
        close(
            &circular_roots(n.parse().unwrap(), 5, None),
            want,
            &format!("circular roots, n = {n}"),
        );
    }
    let circ = Plate {
        a: 0.25,
        b: 0.25,
        thickness: 0.002,
        material: Material {
            e: 69e9,
            nu: 0.33,
            rho: 2700.0,
        },
        circular: true,
    };
    let modes = circular_modes(&circ, 120);
    let flat_modes: Vec<f64> = modes
        .iter()
        .flat_map(|m| [m.m as f64, m.n as f64, m.freq_hz, m.root])
        .collect();
    close(&flat_modes, &p["circular"], "the circle's modes");
    for (k, m) in modes.iter().step_by(10).enumerate() {
        let r: Vec<f64> = (0..6).map(|i| circular_radial(m, i as f64 / 5.0)).collect();
        close_to(&r, &flat(&p["radial"][k]), 1e-9, &format!("radial {k}"));
    }
    let _ = bp::TWO_PI;
}

#[test]
fn the_bessel_functions_match_scipy() {
    // scipy.special.jv and ive at integer orders, near the origin and well past it
    for (n, x, j, ie) in [
        (0, 0.5, 0.938469807240813, 0.6450352704491501),
        (3, 10.0, 0.05837937930518667, 0.07983036102984051),
        (20, 25.0, 0.051994049228303106, 3.402324792950917e-05),
        (30, 54.0, -0.0591071309699011, 1.4873201889607284e-05),
        (5, 0.001, 2.604166558159724e-19, 2.601563910047913e-19),
        (10, 2.0, 2.5153862827167347e-07, 4.083016611265552e-08),
    ] {
        assert!((bessel_j(n, x) / j - 1.0).abs() < 1e-13, "J_{n}({x})");
        assert!((bessel_ie(n, x) / ie - 1.0).abs() < 1e-13, "ive_{n}({x})");
    }
}
