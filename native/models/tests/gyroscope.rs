//! The top in the cup against the Python's numbers (`tests/golden/gyroscope.json`; `tests/golden.py` says what it
//! holds): the tops' moments, the closed forms (steady precession, the least spin, the effective potential, the
//! turning points, a let-go motion's cubic, roots, nutation period, mean precession and path), and `TopSimulator`
//! scripted with the hand's push and spin and a live change of the top, sample by sample.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::gyroscope::{
    Launch, Motion, Path, RPM, Shape, Top, TopSimulator, effective_potential, least_spin, steady_precession,
    turning_points,
};
use vib_models::numeric::{cubic_roots, ellipk, leggauss};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "gyroscope.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {v}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want` (NaN where the Python's is).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert!(
                g.is_nan() == w.is_nan() && (w.is_nan() || g == w),
                "{what}[{i}]: {g}, the Python's {w}"
            );
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn shape(v: &Value) -> Shape {
    match v.as_str() {
        Some("DISC") => Shape::Disc,
        Some("SQUARE") => Shape::Square,
        Some("RECTANGLE") => Shape::Rectangle,
        s => panic!("a shape {s:?}"),
    }
}

fn top(v: &Value) -> Top {
    Top {
        mass: number(&v["mass"]),
        radius: number(&v["radius"]),
        height: number(&v["height"]),
        gravity: number(&v["gravity"]),
        shape: shape(&v["shape"]),
        breadth: number(&v["breadth"]),
    }
}

fn launch(v: &Value) -> Launch {
    match v.as_str() {
        Some("REST") => Launch::Rest,
        Some("SLOW") => Launch::Slow,
        Some("FAST") => Launch::Fast,
        Some("SET") => Launch::Set,
        s => panic!("a launch {s:?}"),
    }
}

fn path_name(p: Path) -> &'static str {
    match p {
        Path::Steady => "STEADY",
        Path::Waves => "WAVES",
        Path::Cusps => "CUSPS",
        Path::Loops => "LOOPS",
    }
}

#[test]
fn the_numeric_pieces_are_scipys() {
    // K(m) at a few parameters, scipy.special.ellipk's
    close(
        "ellipk",
        &[ellipk(0.0), ellipk(0.5), ellipk(0.99)],
        &[std::f64::consts::FRAC_PI_2, 1.8540746773013719, 3.6956373629898747],
        1e-14,
    );
    let (x, w) = leggauss(64);
    assert!(x.windows(2).all(|p| p[0] < p[1]), "ascending");
    assert!((w.iter().sum::<f64>() - 2.0).abs() < 1e-14, "the weights sum to 2");
    let x4: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(4)).sum();
    assert!((x4 - 0.4).abs() < 1e-14, "∫x⁴ = 2/5: {x4}");
    // (u − 1)(u − 2)(u − 3) and (u − 1)(u² + 1)
    let mut r: Vec<f64> = cubic_roots(1.0, -6.0, 11.0, -6.0).iter().map(|p| p.0).collect();
    r.sort_by(f64::total_cmp);
    close("three real roots", &r, &[1.0, 2.0, 3.0], 1e-14);
    let c = cubic_roots(2.0, -2.0, 2.0, -2.0);
    assert_eq!(c.iter().filter(|p| p.1 == 0.0).count(), 1, "one real root");
    assert!(c.iter().any(|p| (p.0 - 1.0).abs() < 1e-14 && p.1 == 0.0));
    assert!(c.iter().any(|p| p.0.abs() < 1e-14 && (p.1.abs() - 1.0).abs() < 1e-14));
}

#[test]
fn the_tops_moments_and_closed_forms_match() {
    let f = fixture();
    for (name, t) in f["tops"].as_object().unwrap() {
        let tp = top(&t["top"]);
        assert_eq!(tp.symmetric(), t["symmetric"].as_bool().unwrap(), "{name}");
        let got = [
            tp.polar(),
            tp.plate(),
            tp.transverse(),
            tp.second(),
            tp.corner(),
            tp.weight_moment(),
            tp.sleeping_spin(),
        ];
        let want: Vec<f64> = [
            "polar",
            "plate",
            "transverse",
            "second",
            "corner",
            "weight_moment",
            "sleeping_spin",
        ]
        .iter()
        .map(|k| number(&t[*k]))
        .collect();
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            close(&format!("{name} {k}"), &[*g], &[*w], RTOL);
        }
    }
    let disk = top(&f["tops"]["disk"]["top"]);
    for s in f["steady"].as_array().unwrap() {
        let w = number(&s["rpm"]) * RPM;
        let th = if s["flat"].as_bool().unwrap() {
            std::f64::consts::FRAC_PI_2
        } else {
            number(&s["tilt"])
        };
        let (slow, fast) = steady_precession(&disk, w, th);
        close("steady", &[slow, fast], &flat(&s["rates"]), RTOL);
        close("least", &[least_spin(&disk, th)], &[number(&s["least"])], RTOL);
    }
    let p = &f["potential"];
    close(
        "U",
        &effective_potential(&disk, 0.004, 0.003, &flat(&p["theta"])),
        &flat(&p["U"]),
        RTOL,
    );
    for s in f["turning"].as_array().unwrap() {
        let (a, b) = turning_points(&disk, number(&s["p_psi"]), number(&s["p_phi"]), number(&s["energy"]));
        close("turning points", &[a, b], &flat(&s["tilts"]), 1e-8);
    }
}

#[test]
fn let_go_motions_match() {
    let f = fixture();
    for (name, m) in f["motions"].as_object().unwrap() {
        let tp = top(&m["top"]);
        let mo = Motion::launched(
            tp,
            number(&m["rpm"]) * RPM,
            number(&m["tilt"]),
            launch(&m["launch"]),
            number(&m["rate"]),
        );
        let what = |k: &str| format!("{name}: {k}");
        close(&what("precession"), &[mo.precession], &[number(&m["precession"])], RTOL);
        close(
            &what("p_psi"),
            &[mo.spin_momentum()],
            &[number(&m["spin_momentum"])],
            RTOL,
        );
        close(
            &what("p_phi"),
            &[mo.vertical_momentum()],
            &[number(&m["vertical_momentum"])],
            RTOL,
        );
        close(
            &what("energy"),
            &[mo.energy(), mo.total_energy()],
            &[number(&m["energy"]), number(&m["total_energy"])],
            RTOL,
        );
        close(&what("L"), &mo.angular_momentum(), &flat(&m["angular_momentum"]), RTOL);
        close(&what("cubic"), &mo.cubic(), &flat(&m["cubic"]), RTOL);
        let (u1, u2, u3) = mo.roots();
        close(&what("roots"), &[u1, u2, u3], &flat(&m["roots"]), RTOL);
        let (t1, t2) = mo.turning();
        close(&what("turning"), &[t1, t2], &flat(&m["turning"]), 1e-8);
        assert_eq!(mo.steady(), m["steady"].as_bool().unwrap(), "{name}");
        close(
            &what("nutation"),
            &[mo.nutation_period()],
            &[number(&m["nutation_period"])],
            1e-8,
        );
        // a mean that is round-off (no gravity) is judged against the spin
        let mean = number(&m["mean_precession"]);
        let scale = mean.abs().max(1e-9 * number(&m["spin"]).abs());
        assert!(
            (mo.mean_precession() - mean).abs() <= 1e-8 * scale,
            "{name}: mean {} against {mean}",
            mo.mean_precession()
        );
        assert_eq!(path_name(mo.path()), m["path"].as_str().unwrap(), "{name}");
        let u = flat(&m["u"]);
        let rates: Vec<f64> = u.iter().map(|u| mo.precession_rate(*u)).collect();
        close(&what("φ'"), &rates, &flat(&m["precession_rate"]), RTOL);
        let fu: Vec<f64> = u.iter().map(|u| mo.f(*u)).collect();
        close(&what("f"), &fu, &flat(&m["f"]), RTOL);
        close(
            &what("U"),
            &mo.effective_potential(&flat(&m["theta"])),
            &flat(&m["potential"]),
            RTOL,
        );
    }
}

#[test]
fn the_simulator_steps_as_the_pythons() {
    let f = fixture();
    let tops = &f["tops"];
    for (name, r) in f["runs"].as_object().unwrap() {
        let mo = Motion::launched(
            top(&r["top"]),
            number(&r["rpm"]) * RPM,
            number(&r["tilt"]),
            launch(&r["launch"]),
            number(&r["rate"]),
        );
        let mut sim = TopSimulator::new(mo);
        for (k, step) in r["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k}");
            match step["op"].as_str().unwrap() {
                "advance" => {
                    let s = sim.advance(number(&step["duration"]));
                    assert_eq!(s.len() as u64, step["count"].as_u64().unwrap(), "{what}: count");
                    let rows = step["rows"].as_array().unwrap();
                    let n = s.len();
                    let mut keep: Vec<usize> = (24..n).step_by(25).collect();
                    if keep.last() != Some(&(n - 1)) {
                        keep.push(n - 1);
                    }
                    assert_eq!(keep.len(), rows.len(), "{what}: rows");
                    for (i, row) in keep.iter().zip(rows) {
                        let want = flat(row);
                        let got = [
                            vec![s.t[*i]],
                            s.axis[*i].to_vec(),
                            s.mark[*i].to_vec(),
                            vec![s.energy[*i]],
                            s.momentum[*i].to_vec(),
                            vec![s.work[*i]],
                        ]
                        .concat();
                        close(&format!("{what} t"), &got[..1], &want[..1], RTOL);
                        close(&format!("{what} axis, mark"), &got[1..7], &want[1..7], 1e-8);
                        close(&format!("{what} energy"), &got[7..8], &want[7..8], 1e-8);
                        close(&format!("{what} L"), &got[8..11], &want[8..11], 1e-8);
                        let work = want[11];
                        assert!(
                            (got[11] - work).abs() <= 1e-8 * want[7].abs().max(work.abs()),
                            "{what} work"
                        );
                    }
                }
                "push" => sim.push(flat(&step["torque"]).try_into().unwrap(), number(&step["duration"])),
                "axial" => sim.axial = number(&step["torque"]),
                _ => {
                    let new = top(&step["top"]);
                    let name = tops
                        .as_object()
                        .unwrap()
                        .iter()
                        .find(|(_, t)| top(&t["top"]) == new)
                        .map(|p| p.0);
                    assert!(name.is_some(), "a fixture's top");
                    let jump = sim.set_top(new);
                    close(&format!("{what} jump"), &[jump], &[number(&step["jump"])], 1e-8);
                }
            }
            let after = &step["after"];
            close(&format!("{what} q"), &sim.q, &flat(&after["q"]), 1e-8);
            close(&format!("{what} L"), &sim.l, &flat(&after["L"]), 1e-8);
            close(
                &format!("{what} t, h"),
                &[sim.t, sim.h],
                &[number(&after["t"]), number(&after["h"])],
                RTOL,
            );
            close(
                &format!("{what} energy"),
                &[sim.energy()],
                &[number(&after["energy"])],
                1e-8,
            );
            close(&format!("{what} ω"), &sim.omega(), &flat(&after["omega"]), 1e-8);
            close(&format!("{what} axis"), &sim.axis(), &flat(&after["axis"]), 1e-8);
        }
    }
}
