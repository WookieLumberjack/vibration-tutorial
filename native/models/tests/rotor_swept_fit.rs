//! The Rotor measurements swept fit against the Python's (`tests/golden/rotor_swept_fit.json`; `tests/golden.py`'s
//! `rotor_swept_fit` says what it holds). The search is Levenberg–Marquardt here and SciPy's trust region there,
//! each stopping at its own tolerance on the same minimum: the speeds agree to `RPM_TOL`, ζ and what follows from it
//! (the shapes, the curves, the misfit) to `TOL`.

use crate::builder_plain;

use builder_plain::{close_to, fixture, flat, number};
use faer::c64;
use serde_json::Value;
use vib_models::rotor_swept_fit::{self as sf, Forcing, Step, SweptFit, SweptLeg};

const RPM_TOL: f64 = 1e-7;
const TOL: f64 = 1e-5;

fn cases() -> Value {
    fixture("rotor_swept_fit")["cases"].clone()
}

fn complex_rows(v: &Value) -> Vec<Vec<c64>> {
    v["re"]
        .as_array()
        .unwrap()
        .iter()
        .zip(v["im"].as_array().unwrap())
        .map(|(r, i)| flat(r).into_iter().zip(flat(i)).map(|(a, b)| c64::new(a, b)).collect())
        .collect()
}

fn complex_list(v: &Value) -> Vec<c64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .map(|(a, b)| c64::new(a, b))
        .collect()
}

fn split(z: &[c64]) -> Vec<f64> {
    z.iter().map(|z| z.re).chain(z.iter().map(|z| z.im)).collect()
}

fn near(found: &[f64], want: &[f64], rtol: f64, what: &str) {
    let scale = want
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    close_to(found, want, scale, rtol, what);
}

fn legs(c: &Value, group: &str) -> Vec<SweptLeg> {
    c["legs"][group]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| SweptLeg {
            rpm: flat(&l["rpm"]),
            vectors: complex_rows(&l["vectors"]),
            rate: number(&l["rate"]),
            settling: number(&l["settling"]),
            weighted: true,
        })
        .collect()
}

fn forcing(key: &str) -> Forcing {
    Forcing::ALL.into_iter().find(|f| f.key() == key).unwrap()
}

fn same_fit(found: &SweptFit, want: &Value, what: &str) {
    let notes: Vec<&str> = want["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert_eq!(found.notes, notes, "{what}: the notes");
    let w = want["found"].as_array().unwrap();
    assert_eq!(found.found.len(), w.len(), "{what}: how many found");
    for (f, w) in found.found.iter().zip(w) {
        near(&[f.rpm], &[number(&w["rpm"])], RPM_TOL, &format!("{what}: rpm"));
        near(&[f.zeta], &[number(&w["zeta"])], TOL, &format!("{what}: ζ"));
        near(
            &split(&f.shape),
            &split(&complex_list(&w["shape"])),
            TOL,
            &format!("{what}: shape"),
        );
    }
    if found.found.is_empty() {
        return;
    }
    near(
        &[found.misfit],
        &[number(&want["misfit"])],
        TOL,
        &format!("{what}: the misfit"),
    );
    let curves = want["curves"].as_array().unwrap();
    assert_eq!(found.curves.len(), curves.len(), "{what}: the curves");
    for ((r, v), w) in found.curves.iter().zip(curves) {
        near(r, &flat(&w["rpm"]), 1e-9, &format!("{what}: a curve's rpm"));
        near(
            &split(&v.concat()),
            &split(&complex_rows(&w["vectors"]).concat()),
            TOL,
            &format!("{what}: a curve"),
        );
    }
    let (r, v) = found.steady.as_ref().unwrap();
    near(
        r,
        &flat(&want["steady"]["rpm"]),
        1e-9,
        &format!("{what}: the steady curve's rpm"),
    );
    let steady = complex_rows(&want["steady"]["vectors"]).concat();
    near(
        &split(&v.concat()),
        &split(&steady),
        TOL,
        &format!("{what}: the steady curve"),
    );
    let alone = want["alone"].as_array().unwrap();
    assert_eq!(found.alone.len(), alone.len(), "{what}: each leg alone");
    for (k, (f, w)) in found.alone.iter().zip(alone).enumerate() {
        same_fit(f, w, &format!("{what}, leg {k} alone"));
    }
}

#[test]
fn every_case_is_fitted_as_the_python_fits_it() {
    let c = cases();
    let band = flat(&c["band"]);
    for (name, case) in c.as_object().unwrap() {
        if name == "legs" || name == "band" {
            continue;
        }
        let group = legs(&c, case["legs"].as_str().unwrap());
        let which: Vec<SweptLeg> = flat(&case["which"])
            .iter()
            .map(|k| group[*k as usize].clone())
            .collect();
        let sensors: Vec<usize> = flat(&case["sensors"]).iter().map(|x| *x as usize).collect();
        let start: Vec<(f64, f64)> = case["start"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (number(&s[0]), number(&s[1])))
            .collect();
        let force = forcing(case["forcing"].as_str().unwrap());
        let mut steps: Vec<Step> = Vec::new();
        let mut report = |s: Step| {
            steps.push(s);
            true
        };
        let fit = if case["how"] == "swept" {
            sf::swept(&which, &sensors, band[0], band[1], &start, force, true, &mut report)
        } else {
            sf::grow(
                &which,
                &sensors,
                band[0],
                band[1],
                &start,
                force,
                sf::GROW_MOST,
                &mut report,
            )
        }
        .expect("not stopped");
        same_fit(&fit, &case["fit"], name);

        let steps: Vec<&Step> = steps.iter().filter(|s| s.kind != "misfit").collect();
        let want = case["steps"].as_array().unwrap();
        let kinds: Vec<&str> = steps.iter().map(|s| s.kind).collect();
        let want_kinds: Vec<&str> = want.iter().map(|s| s["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds, want_kinds, "{name}: the steps");
        for (s, w) in steps.iter().zip(want) {
            assert_eq!(s.why, w["why"].as_str().unwrap(), "{name}: a step's why");
            let legs: Vec<&str> = w["legs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap())
                .collect();
            assert_eq!(s.legs, legs, "{name}: a step's legs");
            if s.at.is_finite() {
                near(
                    &[s.at],
                    &[number(&w["at"])],
                    1e-9,
                    &format!("{name}: where a step tries"),
                );
            }
        }
    }
}

#[test]
fn a_fit_stops_when_asked() {
    let c = cases();
    let band = flat(&c["band"]);
    let up = legs(&c, "DFT");
    let mut asked = 0;
    let mut report = |_: Step| {
        asked += 1;
        asked < 3
    };
    let fit = sf::swept(
        &up[..1],
        &[0, 1, 2, 3],
        band[0],
        band[1],
        &[(2650.0, 0.04)],
        Forcing::Unbalance,
        true,
        &mut report,
    );
    assert_eq!(fit, Err(sf::Stopped));
    assert_eq!(asked, 3, "stopped at the third report");
}
