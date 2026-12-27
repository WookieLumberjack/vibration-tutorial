//! The Rotor measurements fits against the Python's numbers (`tests/golden/rotor_fits.json`; `tests/golden.py`'s
//! `rotor_fits` says what it holds).

use crate::builder_plain;

use builder_plain::{close, close_to, fixture, flat, number};
use faer::c64;
use serde_json::Value;
use vib_models::identification as ident;
use vib_models::rotor_builder::{Rotor, assemble};
use vib_models::rotor_builder_sweep::Critical;
use vib_models::rotor_builder_trials::opening_rotor;
use vib_models::rotor_fits::{self as rf, Method, Prepared, SpeedFit, Weight};
use vib_models::rotor_measurements::{self as rm, Kind, Sensor};

fn cases() -> Value {
    fixture("rotor_fits")["cases"].clone()
}

fn complex_rows(v: &Value) -> Vec<Vec<c64>> {
    let (re, im) = (&v["re"], &v["im"]);
    re.as_array()
        .unwrap()
        .iter()
        .zip(im.as_array().unwrap())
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

fn weight(key: &str) -> Weight {
    Weight::ALL.into_iter().find(|w| w.key() == key).unwrap()
}

fn prepared(v: &Value) -> Prepared {
    Prepared {
        rpm: flat(&v["rpm"]),
        vectors: complex_rows(&v["vectors"]),
        weight: weight(v["weight"].as_str().unwrap()),
    }
}

fn same_prepared(found: &Prepared, want: &Value, what: &str) {
    let w = prepared(want);
    assert_eq!(found.weight, w.weight, "{what}: the weight");
    close(&found.rpm, &w.rpm, &format!("{what}: rpm"));
    let (f, w): (Vec<c64>, Vec<c64>) = (found.vectors.concat(), w.vectors.concat());
    close(&split(&f), &split(&w), &format!("{what}: vectors"));
}

fn sensor(v: &Value) -> Sensor {
    Sensor {
        kind: if v["kind"] == "probe" {
            Kind::Probe
        } else {
            Kind::Velocity
        },
        bearing: number(&v["bearing"]) as usize,
        angle: number(&v["angle"]),
        z: number(&v["z"]),
    }
}

fn opt(v: &Value) -> Option<f64> {
    (!v.is_null()).then(|| number(v))
}

/// A fit against the Python's: what it found (each speed, ζ and shape, to `rtol` of the largest), its notes, the
/// poles chosen and their columns (if `picks`), its curve, and what a single-sensor method read.
fn same_fit(found: &SpeedFit, want: &Value, what: &str, rtol: f64, picks: bool) {
    let close = |f: &[f64], w: &[f64], what: &str| {
        let scale = w.iter().filter(|x| x.is_finite()).fold(0.0_f64, |m, x| m.max(x.abs()));
        close_to(f, w, scale, rtol, what);
    };
    let notes: Vec<&str> = want["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert_eq!(found.notes, notes, "{what}: the notes");
    if let Some(count) = want["found"].as_u64() {
        // what's found where the picks are the BLAS's: how many (the fixture keeps no values)
        assert_eq!(found.found.len(), count as usize, "{what}: how many found");
        assert_eq!(
            found.chosen.len(),
            want["chosen"].as_u64().unwrap() as usize,
            "{what}: how many poles chosen"
        );
        return;
    }
    let w = want["found"].as_array().unwrap();
    assert_eq!(found.found.len(), w.len(), "{what}: how many found");
    for (f, w) in found.found.iter().zip(w) {
        close(&[f.rpm], &[number(&w["rpm"])], &format!("{what}: rpm"));
        close(&[f.zeta], &[number(&w["zeta"])], &format!("{what}: ζ"));
        if !w["shape"].is_null() {
            close(
                &split(&f.shape),
                &split(&complex_list(&w["shape"])),
                &format!("{what}: shape"),
            );
        }
        assert_eq!(f.sensor, w["sensor"].as_u64().map(|s| s as usize), "{what}: the sensor");
    }
    if let Some(count) = want["chosen"].as_u64() {
        // the fixture keeps how many: which is the BLAS's to say
        assert_eq!(found.chosen.len(), count as usize, "{what}: how many poles chosen");
    } else if picks {
        let chosen: Vec<(usize, usize)> = want["chosen"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (number(&c[0]) as usize, number(&c[1]) as usize))
            .collect();
        assert_eq!(found.chosen, chosen, "{what}: the poles chosen");
        let spans: Vec<usize> = flat(&want["spans"]).iter().map(|x| *x as usize).collect();
        let damped: Vec<usize> = flat(&want["damped"]).iter().map(|x| *x as usize).collect();
        assert_eq!((&found.spans, &found.damped), (&spans, &damped), "{what}: the columns");
    }
    if !want["orders"].is_null() {
        let orders: Vec<usize> = flat(&want["orders"]).iter().map(|x| *x as usize).collect();
        assert_eq!(
            found.stabilization.as_ref().unwrap().orders,
            orders,
            "{what}: the orders"
        );
    }
    match (&found.curve, want["curve"].is_null()) {
        (None, true) => {}
        (Some(_), true) if !picks => {} // the fixture keeps no curve where the picks are the BLAS's
        (Some((r, v)), false) => {
            close(r, &flat(&want["curve"]["rpm"]), &format!("{what}: the curve's rpm"));
            let want_v = complex_rows(&want["curve"]["vectors"]).concat();
            close(&split(&v.concat()), &split(&want_v), &format!("{what}: the curve"));
        }
        _ => panic!("{what}: a curve on one side only"),
    }
    let inputs = &want["inputs"];
    let Some(got) = &found.inputs else {
        assert!(inputs.is_null(), "{what}: inputs on the Python's side only");
        return;
    };
    let pair = |v: &Value| -> Option<Vec<f64>> { (!v.is_null()).then(|| flat(v)) };
    assert_eq!(got.peak.is_some(), !inputs["peak"].is_null(), "{what}: a peak");
    if let (Some(p), Some(w)) = (got.peak, pair(&inputs["peak"])) {
        close(&[p.0, p.1], &w, &format!("{what}: the peak"));
    }
    let half = [opt(&inputs["half"][0]), opt(&inputs["half"][1])];
    for (g, w) in [got.half.0, got.half.1].iter().zip(half) {
        assert_eq!(g.is_some(), w.is_some(), "{what}: a half-power speed");
        if let (Some(g), Some(w)) = (g, w) {
            close(&[*g], &[w], &format!("{what}: a half-power speed"));
        }
    }
    if let (Some(s), Some(w)) = (got.steep, pair(&inputs["steep"])) {
        close(&[s.0], &[w[0]], &format!("{what}: the steepest speed"));
        close(&[s.1, s.2], &w[1..], &format!("{what}: the steepest lag and slope"));
    }
    assert_eq!(got.steep.is_some(), !inputs["steep"].is_null(), "{what}: steep");
    if let (Some(s), Some(w)) = (got.window, pair(&inputs["window"])) {
        close(&[s.0, s.1], &w, &format!("{what}: the window"));
    }
    if let Some(points) = &got.points {
        close(
            &split(points),
            &split(&complex_list(&inputs["points"])),
            &format!("{what}: points"),
        );
        // the circle drawn through them: the fixture leaves it out (a near-flat arc's moves 1e-5 with the BLAS)
        assert_eq!(got.circle, Some(ident::fit_circle(points)), "{what}: the circle");
        // with no circle Ω_n ran to its bound, where each search stops at its own point: the vector drawn there isn't
        // the Python's
        if !found.notes.iter().any(|n| n == "no circle") {
            let res = got.resonance.unwrap();
            let w = &inputs["resonance"];
            close(
                &[res.re, res.im],
                &[number(&w["re"]), number(&w["im"])],
                &format!("{what}: Ω_n's vector"),
            );
        }
    } else {
        assert!(inputs["points"].is_null(), "{what}: points");
    }
}

#[test]
fn prepare_sorts_integrates_compensates_and_weights_as_the_python() {
    let c = &cases()["prepare"];
    let sensors: Vec<Sensor> = c["sensors"].as_array().unwrap().iter().map(sensor).collect();
    let rpm = flat(&c["rpm"]);
    let vectors = complex_rows(&c["vectors"]);
    let slow = complex_list(&c["slow roll"]);
    for (name, case) in c["cases"].as_object().unwrap() {
        let p = rf::prepare(
            &rpm,
            &vectors,
            &sensors,
            case["compensated"].as_bool().unwrap().then_some(&slow[..]),
            number(&c["slow rpm"]),
            case["integrated"].as_bool().unwrap(),
            weight(case["weight"].as_str().unwrap()),
        );
        same_prepared(&p, &case["out"], name);
    }
}

fn steady_setup() -> (Rotor, Vec<Sensor>, Prepared, Vec<Critical>) {
    let c = &cases()["steady"];
    let rotor = opening_rotor();
    let sensors = rm::sensors(&rotor, &[], rm::PROBE_INBOARD);
    let criticals = c["criticals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| Critical {
            rpm: number(&x["rpm"]),
            whirl: number(&x["whirl"]),
            zeta: number(&x["zeta"]),
            branch: number(&x["branch"]) as usize,
        })
        .collect();
    (rotor, sensors, prepared(&c["prepared"]), criticals)
}

#[test]
fn the_steady_vectors_are_prepared_as_the_pythons() {
    let c = &cases()["steady"];
    let (rotor, sensors, _, criticals) = steady_setup();
    let assembly = assemble(&rotor).unwrap();
    let rpm: Vec<f64> = (0..400).map(|i| 300.0 + 5700.0 * i as f64 / 399.0).collect();
    let v = rm::steady_vectors(&assembly, &sensors, &rpm, rm::Bow::default(), 0.0);
    let p = rf::prepare(&rpm, &v, &sensors, None, 0.0, true, Weight::Unbalance);
    same_prepared(&p, &c["prepared"], "the steady vectors");
    let exact = rm::compatibility(&rotor, 6000.0).criticals;
    let rpms: Vec<f64> = exact.iter().map(|c| c.rpm).collect();
    close(
        &rpms,
        &criticals.iter().map(|c| c.rpm).collect::<Vec<_>>(),
        "the criticals",
    );
}

#[test]
fn every_single_sensor_method_fits_the_steady_vectors_as_the_python() {
    let c = &cases()["steady"];
    let (_, _, p, _) = steady_setup();
    for (name, case) in c["singles"].as_object().unwrap() {
        let method = Method::from_key(case["method"].as_str().unwrap()).unwrap();
        let band = flat(&case["band"]);
        let k = number(&case["sensor"]) as usize;
        same_fit(
            &rf::fit(&p, method, &[k], band[0], band[1], None),
            &case["fit"],
            name,
            rtol(method),
            true,
        );
    }
}

/// The circle fit's angles are fitted by Levenberg–Marquardt here and by SciPy's trust region there, each to its
/// own tolerance: ζ agrees to 1e-5 (`identification`'s docstring).
fn rtol(method: Method) -> f64 {
    if method == Method::Circle {
        1e-5
    } else {
        builder_plain::RTOL
    }
}

#[test]
fn lscf_and_lsrf_fit_the_steady_vectors_as_the_python() {
    // Linux only, as `tests/golden.py`'s LINUX_ONLY has the fixture: its picks are poles by (order, index), and on
    // Windows a pole round-off leaves stable (2878 rpm) joins order 10, moving every index after it (#950 A6)
    if !cfg!(target_os = "linux") {
        return;
    }
    let c = &cases()["steady"];
    let (rotor, sensors, p, criticals) = steady_setup();
    for (name, case) in c["poles"].as_object().unwrap() {
        let method = Method::from_key(case["method"].as_str().unwrap()).unwrap();
        let band = flat(&case["band"]);
        let use_: Vec<usize> = flat(&case["sensors"]).iter().map(|x| *x as usize).collect();
        let picks: Option<Vec<(usize, usize)>> = (!case["picks"].is_null()).then(|| {
            case["picks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (number(&x[0]) as usize, number(&x[1]) as usize))
                .collect()
        });
        let fit = rf::fit(&p, method, &use_, band[0], band[1], picks.as_deref());
        // on the steady vectors each order finds the same poles to round-off, so which of a column's is its middle
        // is round-off's to say: unpicked, only how many are compared
        same_fit(&fit, &case["fit"], name, builder_plain::RTOL, picks.is_some());
    }
    let every: Vec<usize> = (0..sensors.len()).collect();
    let lscf = rf::fit(&p, Method::Lscf, &every, 2300.0, 4800.0, Some(&[(10, 0), (10, 2)]));
    let comparison = rf::compare(&lscf.found, &criticals, 2300.0, 4800.0);
    let want = c["compare"].as_array().unwrap();
    assert_eq!(comparison.len(), want.len(), "compared");
    for (f, w) in comparison.iter().zip(want) {
        close(&[f.critical.rpm], &[number(&w["critical"])], "a critical");
        assert_eq!(f.found.is_none(), w["found"].is_null(), "a critical found or missed");
        if let Some(found) = &f.found {
            close(&[found.rpm], &[number(&w["found"])], "the critical found");
        }
    }

    let assembly = assemble(&rotor).unwrap();
    for (f, w) in lscf.found.iter().zip(c["shape mac"].as_array().unwrap()) {
        close(
            &rf::shape_mac(&assembly, &sensors, f, rf::MAC_BRANCHES),
            &flat(w),
            "a shape's MAC",
        );
    }
}

#[test]
fn the_macs_are_the_pythons() {
    let c = &cases()["steady"];
    let (rotor, sensors, p, criticals) = steady_setup();
    let assembly = assemble(&rotor).unwrap();
    let every = number(&c["mac by speed"]["every"]) as usize;
    let some = Prepared {
        rpm: p.rpm.iter().step_by(every).copied().collect(),
        vectors: p.vectors.iter().step_by(every).cloned().collect(),
        weight: p.weight,
    };
    let by_speed = rf::mac_by_speed(&assembly, &sensors, &some, rf::MAC_BRANCHES);
    let want = &c["mac by speed"];
    close_to(
        &by_speed.mac.concat(),
        &flat(&want["mac"]),
        1.0,
        1e-6,
        "the MAC against speed",
    );
    close(
        &by_speed.hz.concat(),
        &flat(&want["hz"]),
        "the exact modes' frequencies",
    );
    close_to(
        &by_speed.whirl.concat(),
        &flat(&want["whirl"]),
        1.0,
        1e-6,
        "their whirl",
    );

    let crit: Vec<f64> = criticals.iter().map(|c| c.rpm).collect();
    let speeds = rf::grid_speeds(number(&c["grid"]["top"]), &crit);
    close(&speeds, &flat(&c["grid"]["speeds"]), "the grid's speeds");
    let grid = rf::exact_grid(&assembly, &sensors, &speeds, rf::MAC_BRANCHES);
    close(&grid.hz.concat(), &flat(&c["grid"]["hz"]), "the grid's frequencies");
    close_to(
        &grid.whirl.concat(),
        &flat(&c["grid"]["whirl"]),
        1.0,
        1e-6,
        "the grid's whirl",
    );
    let s = flat(&c["on grid"]["slice"]);
    let (a, b, step) = (s[0] as usize, s[1] as usize, s[2] as usize);
    let in_run = Prepared {
        rpm: p.rpm[a..b].iter().step_by(step).copied().collect(),
        vectors: p.vectors[a..b].iter().step_by(step).cloned().collect(),
        weight: p.weight,
    };
    let use_: Vec<usize> = flat(&c["on grid"]["use"]).iter().map(|x| *x as usize).collect();
    let on_grid = rf::mac_on_grid(&grid, &in_run, &use_);
    close(
        &on_grid.rpm,
        &flat(&c["on grid"]["rpm"]),
        "the grid's speeds in the run",
    );
    close_to(
        &on_grid.mac.concat(),
        &flat(&c["on grid"]["mac"]),
        1.0,
        1e-6,
        "the MAC on the grid",
    );

    let use_: Vec<usize> = flat(&c["auto mac"]["use"]).iter().map(|x| *x as usize).collect();
    let auto = rf::auto_mac(&assembly, &sensors, &criticals, &use_);
    close_to(&auto.concat(), &flat(&c["auto mac"]["mac"]), 1.0, 1e-6, "the AutoMAC");
}

#[test]
fn a_fast_runs_fits_are_the_pythons() {
    let c = &cases()["run"];
    let p = prepared(&c["prepared"]);
    let band = flat(&c["band"]);
    for (name, case) in c["singles"].as_object().unwrap() {
        let method = Method::from_key(case["method"].as_str().unwrap()).unwrap();
        let k = number(&case["sensor"]) as usize;
        same_fit(
            &rf::fit(&p, method, &[k], band[0], band[1], None),
            &case["fit"],
            name,
            rtol(method),
            true,
        );
    }
}
