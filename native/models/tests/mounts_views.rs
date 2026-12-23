//! Rigid body on mounts' views against the Python's (`tests/golden/mounts_views.json`; `tests/golden.py` says what it
//! holds): for each state the focus note, the modes table, the point it lands, the Frequencies tab from made-up
//! points, the Elastic center tab and the Floor force tab from made-up turns; and from live runs, the free-body
//! diagram, the drawing's magnification and the readout. A group of modes sharing a frequency is compared sorted by
//! main coordinate, as the fixture keeps it.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_mounts::{CAPACITY, LiveMounts};
use vib_models::mounts_trials::{Against, MountsTrial, Start};
use vib_models::mounts_views::{
    Point, centre_view, focus_note, force_view, free_body, frequencies_view, magnification, modes_view, point, readout,
};
use vib_models::plot::Curve;
use vib_models::rigid_mounts::Excitation;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "mounts_views.json",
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

/// Each number to RTOL of the largest finite one in its array; NaN against NaN, ∞ against ∞.
fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()))
        .max(1e-300);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= RTOL * scale
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn one(found: f64, want: &Value, what: &str) {
    close(&[found], &[number(want)], what);
}

fn text(found: &str, want: &Value, what: &str) {
    assert_eq!(found, want.as_str().unwrap(), "{what}");
}

fn curve(found: &Curve, want: &Value, what: &str) {
    close(&found.x, &flat(&want["x"]), &format!("{what} x"));
    close(&found.y, &flat(&want["y"]), &format!("{what} y"));
}

fn curves(found: &[Curve], want: &Value, what: &str) {
    let w = want.as_array().unwrap();
    assert_eq!(found.len(), w.len(), "{what}: count");
    for (i, (f, v)) in found.iter().zip(w).enumerate() {
        curve(f, v, &format!("{what}[{i}]"));
    }
}

pub fn state(v: &Value) -> MountsTrial {
    let excitation = v["excitation"].as_str().unwrap();
    MountsTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        mass: number(&v["mass"]),
        length: number(&v["length"]),
        width: number(&v["width"]),
        height: number(&v["height"]),
        offset: number(&v["offset"]),
        span: number(&v["span"]),
        track: number(&v["track"]),
        drop: number(&v["drop"]),
        tilt: number(&v["tilt"]),
        stiffness: number(&v["stiffness"]),
        shear_ratio: number(&v["shear_ratio"]),
        zeta: number(&v["zeta"]),
        excitation: *Excitation::ALL.iter().find(|e| e.name() == excitation).unwrap(),
        rpm: number(&v["rpm"]),
        unbalance: number(&v["unbalance"]),
        torque: number(&v["torque"]),
        at_x: number(&v["at_x"]),
        at_z: number(&v["at_z"]),
        crank: number(&v["crank"]),
        spin_inertia: number(&v["spin_inertia"]),
        ramp: number(&v["ramp"]),
        against: Against::from_name(v["against"].as_str().unwrap()).unwrap(),
        curves: v["curves"].as_bool().unwrap(),
        theory: v["theory"].as_bool().unwrap(),
        tab: v["tab"].as_u64().unwrap() as usize,
        start: v["start"]
            .as_u64()
            .map(|s| if s == 0 { Start::Run } else { Start::RunUp }),
        release: v["release"].as_u64().map(|r| r as usize),
    }
}

/// The modes' order with each group sharing a frequency sorted by its main coordinate (`_canonical_modes`).
fn canonical(freqs: &[f64], columns: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..freqs.len()).collect();
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && (freqs[j] - freqs[i]).abs() <= 1e-9 * freqs[i] {
            j += 1;
        }
        order[i..j].sort_by_key(|c| columns[*c]);
        i = j;
    }
    order
}

fn same_point(p: &Point, want: &Value, what: &str) {
    let order = canonical(&p.frequencies, &p.dominant);
    one(p.x, &want["x"], &format!("{what} x"));
    let f: Vec<f64> = order.iter().map(|c| p.frequencies[*c]).collect();
    close(&f, &flat(&want["frequencies"]), &format!("{what} frequencies"));
    let d: Vec<f64> = order.iter().map(|c| p.dominant[*c] as f64).collect();
    close(&d, &flat(&want["dominant"]), &format!("{what} dominant"));
}

/// The made-up points as the fixture lists them: each one's numbers, and whether it's on this system (else on
/// another, or plotted against another quantity).
fn points(t: &MountsTrial, v: &Value) -> Vec<Point> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let against = Against::from_name(p["against"].as_str().unwrap()).unwrap();
            let key = if p["mine"].as_bool().unwrap() {
                t.key()
            } else {
                (against, vec![u64::MAX])
            };
            let f = flat(&p["frequencies"]);
            let d = flat(&p["dominant"]);
            Point {
                x: number(&p["x"]),
                frequencies: std::array::from_fn(|i| f[i]),
                dominant: std::array::from_fn(|i| d[i] as usize),
                key,
            }
        })
        .collect()
}

/// A Floor force tab's inputs: the speeds, each turn's peaks, and whether the theory is drawn.
type Run<'a> = (&'a [f64], &'a [[f64; 5]], bool);

#[test]
fn each_states_panels_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let t = state(&i["state"]);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        text(&focus_note(&t), &out["focus_note"], &w("focus note"));

        for (m, rpm) in out["modes"].as_array().unwrap().iter().zip([t.rpm, 0.0]) {
            let v = modes_view(&t, rpm).unwrap();
            let dominant: Vec<usize> = (0..6)
                .map(|c| (0..6).fold(0, |b, r| if v.energy.at(r, c) > v.energy.at(b, c) { r } else { b }))
                .collect();
            let order = canonical(&v.frequencies, &dominant);
            let at = |k: &str| format!("{name}: modes at {rpm} rpm, {k}");
            let freqs: Vec<f64> = order.iter().map(|c| v.frequencies[*c]).collect();
            close(&freqs, &flat(&m["frequencies"]), &at("frequencies"));
            let energy: Vec<f64> = (0..6)
                .flat_map(|r| order.iter().map(move |c| (r, *c)))
                .map(|(r, c)| v.energy.at(r, c))
                .collect();
            close(&energy, &flat(&m["energy"]), &at("energy"));
            let driven: Vec<f64> = order.iter().map(|c| v.driven[*c]).collect();
            close(&driven, &flat(&m["driven"]), &at("driven"));
            let names: Vec<&str> = order.iter().map(|c| v.names[*c].as_str()).collect();
            let want: Vec<&str> = m["names"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap())
                .collect();
            assert_eq!(names, want, "{}", at("names"));
            text(&v.note, &m["note"], &at("note"));
        }

        same_point(&point(&t).unwrap(), &out["point"], &w("point"));

        let made = points(&t, &i["points"]);
        for (fv, curves_drawn) in out["frequencies"].as_array().unwrap().iter().zip([false, true]) {
            let v = frequencies_view(&t, &made, curves_drawn).unwrap();
            let at = |k: &str| format!("{name}: frequencies (curves {curves_drawn}), {k}");
            curves(&v.by_coordinate, &fv["by_coordinate"], &at("by coordinate"));
            curve(&v.earlier, &fv["earlier"], &at("earlier"));
            curve(&v.curves, &fv["curves"], &at("curves"));
            curve(&v.load_line, &fv["load_line"], &at("load line"));
            one(v.now, &fv["now"], &at("now"));
            one(v.focus, &fv["focus"], &at("focus"));
            close(&[v.x_range.0, v.x_range.1], &flat(&fv["x_range"]), &at("x range"));
            one(v.y_top, &fv["y_top"], &at("y top"));
            text(&v.label, &fv["label"], &at("label"));
            text(&v.note, &fv["note"], &at("note"));
        }

        let c = centre_view(&t);
        for (plane, k) in [(&c.front, "front"), (&c.side, "side")] {
            let want = &out["centre"][k];
            let at = |s: &str| format!("{name}: centre {k} {s}");
            curve(&plane.box_, &want["box"], &at("box"));
            curve(&plane.lines, &want["lines"], &at("lines"));
            curve(&plane.mounts, &want["mounts"], &at("mounts"));
            curve(&plane.centre, &want["centre"], &at("centre"));
            one(plane.reach, &want["reach"], &at("reach"));
        }
        text(&c.note, &out["centre"]["note"], &w("centre note"));

        let rpm = flat(&i["rpm"]);
        let peaks: Vec<[f64; 5]> = i["peaks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let r = flat(r);
                std::array::from_fn(|k| r[k])
            })
            .collect();
        let runs: [Run; 3] = [(&rpm, &peaks, false), (&rpm, &peaks, true), (&[], &[], true)];
        for (k, (fv, (r, p, th))) in out["force"].as_array().unwrap().iter().zip(runs).enumerate() {
            let v = force_view(&t, r, p, th).unwrap();
            let at = |s: &str| format!("{name}: force {k} {s}");
            curves(&v.mounts, &fv["mounts"], &at("mounts"));
            curve(&v.total, &fv["total"], &at("total"));
            curve(&v.rigid, &fv["rigid"], &at("rigid"));
            curves(&v.theory, &fv["theory"], &at("theory"));
            curve(&v.modes, &fv["modes"], &at("modes"));
            close(
                &[v.rpm_range.0, v.rpm_range.1],
                &flat(&fv["rpm_range"]),
                &at("rpm range"),
            );
            close(&[v.y_range.0, v.y_range.1], &flat(&fv["y_range"]), &at("y range"));
            text(&v.note, &fv["note"], &at("note"));
        }
    }
    assert_eq!(seen, 13);
}

#[test]
fn the_live_runs_panels_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let t = state(&case["inputs"]["state"]);
        let mut live = LiveMounts::new(t.layout(), t.drive(), CAPACITY);
        for step in case["inputs"]["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "hold" => live.hold(&flat(&step[1])),
                "speed" => live.set_speed(number(&step[1]), number(&step[2])),
                "release" => live
                    .release(step[1].as_u64().unwrap() as usize, number(&step[2]))
                    .unwrap(),
                s => panic!("no step {s}"),
            }
        }
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        let fb = free_body(&live, None);
        let want = &out["free_body"];
        let forces = want["forces"].as_array().unwrap();
        assert_eq!(fb.forces.len(), forces.len(), "{name}: forces");
        for (a, v) in fb
            .forces
            .iter()
            .chain([&fb.net])
            .zip(forces.iter().chain([&want["net"]]))
        {
            text(&a.name, &v["name"], &w("name"));
            text(&a.label, &v["label"], &w(&format!("{} label", a.name)));
            text(&a.role, &v["role"], &w(&format!("{} role", a.name)));
            close(&a.at, &flat(&v["at"]), &w(&format!("{} at", a.name)));
            close(&a.vector, &flat(&v["vector"]), &w(&format!("{} vector", a.name)));
        }
        text(&fb.moment, &want["moment"], &w("moment"));
        one(fb.scale, &want["scale"], &w("scale"));
        one(magnification(&live), &out["magnification"], &w("magnification"));
        text(&readout(&live), &out["readout"], &w("readout"));
    }
    assert_eq!(seen, 5);
}
