//! Rigid body on mounts' core and live box against the Python's numbers (`tests/golden/rigid_mounts.json`;
//! `tests/golden.py` says what it holds): each layout's K, modes, elastic centers, closed forms and sweeps; each
//! drive's load, spectrum, live state space and spinning modes; `carry` across masses and sizes; and live runs
//! scripted through ramps, live changes, a hold, a released mode and a reset.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_mounts::{CAPACITY, COLUMNS, LiveMounts, by_speed, col};
use vib_models::rigid_mounts::{
    Body, Drive, Excitation, Layout, Sweep, carry, corner_motion, elastic_centre, live_system, load_in_time,
    participation, plane_centres, spectrum, spinning_modes, stiffness_matrix, sweep, torque_roll_axis,
};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "rigid_mounts.json",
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

/// To a nanometer (the fixture rounds to it); NaN against NaN.
fn nano(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!(
            (f - w).abs() <= 1e-9 || w.is_nan() && f.is_nan(),
            "{what}[{i}]: {f} against {w}"
        );
    }
}

fn v3(v: &Value) -> [f64; 3] {
    let f = flat(v);
    [f[0], f[1], f[2]]
}

pub fn layout(v: &Value) -> Layout {
    let b = &v["body"];
    Layout {
        body: Body {
            mass: number(&b["mass"]),
            length: number(&b["length"]),
            width: number(&b["width"]),
            height: number(&b["height"]),
        },
        span: number(&v["span"]),
        track: number(&v["track"]),
        drop: number(&v["drop"]),
        offset: number(&v["offset"]),
        tilt: number(&v["tilt"]),
        stiffness: number(&v["stiffness"]),
        shear_ratio: number(&v["shear_ratio"]),
        zeta: number(&v["zeta"]),
    }
}

pub fn drive(v: &Value) -> Drive {
    let kind = v["kind"].as_str().unwrap();
    Drive {
        kind: *Excitation::ALL.iter().find(|e| e.name() == kind).unwrap(),
        rpm: number(&v["rpm"]),
        unbalance: number(&v["unbalance"]),
        at: v3(&v["at"]),
        torque: number(&v["torque"]),
        order: v["order"].as_u64().unwrap() as u32,
        crank: number(&v["crank"]),
        spin_inertia: number(&v["spin_inertia"]),
    }
}

fn names(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn each_layout_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("layout: ") {
            continue;
        }
        seen += 1;
        let l = layout(&case["inputs"]["layout"]);
        let q = flat(&case["inputs"]["q"]);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        let mounts = l.mounts();
        close(&stiffness_matrix(&mounts, [0.0; 3]).data, &flat(&out["K"]), &w("K"));
        close(
            &stiffness_matrix(&mounts, [0.02, -0.01, 0.05]).data,
            &flat(&out["K_about"]),
            &w("K_about"),
        );
        let m = l.modes().unwrap();
        close(&m.frequencies, &flat(&out["frequencies"]), &w("frequencies"));
        close(&m.shapes.data, &flat(&out["shapes"]), &w("shapes"));
        close(&m.energy.data, &flat(&out["energy"]), &w("energy"));
        assert_eq!(
            (0..6).map(|j| m.name(j)).collect::<Vec<_>>(),
            names(&out["names"]),
            "{name}"
        );
        let dominant: Vec<f64> = (0..6).map(|j| m.dominant(j) as f64).collect();
        close(&dominant, &flat(&out["dominant"]), &w("dominant"));
        // the centers kept to a nanometer, and the coupling left to 10⁻⁹ (the fixture's)
        let (point, left) = elastic_centre(&mounts);
        nano(&point, &flat(&out["elastic_centre"]["point"]), &w("elastic center"));
        nano(&[left], &[number(&out["elastic_centre"]["left"])], &w("left"));
        let (roll, (px, pz)) = plane_centres(&mounts);
        nano(&[roll], &[number(&out["plane_centres"]["roll"])], &w("roll plane"));
        nano(&[px, pz], &flat(&out["plane_centres"]["pitch"]), &w("pitch plane"));
        one(l.roll_centre(), &out["roll_centre"], &w("roll_centre"));
        one(l.focus_tilt(), &out["focus_tilt"], &w("focus_tilt"));
        one(l.beta(), &out["beta"], &w("beta"));
        for which in Sweep::ALL {
            let s = &out["sweeps"][which.name()];
            let (freqs, dom) = sweep(&l, which, &flat(&s["values"])).unwrap();
            close(&freqs.concat(), &flat(&s["frequencies"]), &w(which.name()));
            let dom: Vec<f64> = dom.concat().iter().map(|d| *d as f64).collect();
            close(&dom, &flat(&s["dominant"]), &w(&format!("{} dominant", which.name())));
        }
        one(corner_motion(&l.body, &q), &out["corner_motion"], &w("corner_motion"));
        close(
            &torque_roll_axis(&l.body, [0.8, 0.0, 0.6]),
            &flat(&out["torque_roll_axis"]),
            &w("torque_roll_axis"),
        );
    }
    assert_eq!(seen, 6);
}

#[test]
fn each_drive_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("drive: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let (l, d) = (layout(&i["layout"]), drive(&i["drive"]));
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        one(d.frequency(None), &out["frequency"], &w("frequency"));
        let load = d.load(None);
        close(&load.map(|x| x.re), &flat(&out["load"]["re"]), &w("load re"));
        close(&load.map(|x| x.im), &flat(&out["load"]["im"]), &w("load im"));
        close(&d.gyroscopic(None).data, &flat(&out["gyroscopic"]), &w("G"));
        let sp = spectrum(&l, number(&i["loss"]), &d, &flat(&i["rpm"]));
        close(
            &sp.mounts.concat(),
            &flat(&out["spectrum"]["mounts"]),
            &w("spectrum mounts"),
        );
        close(&sp.total, &flat(&out["spectrum"]["total"]), &w("spectrum total"));
        close(&sp.applied, &flat(&out["spectrum"]["applied"]), &w("spectrum applied"));
        close(
            &participation(&l.modes().unwrap(), &load),
            &flat(&out["participation"]),
            &w("participation"),
        );
        let live = live_system(&l, &d, d.rpm);
        close(&live.a.data, &flat(&out["live_system"]["A"]), &w("A"));
        close(&live.b.data, &flat(&out["live_system"]["B"]), &w("B"));
        close(&live.d.data, &flat(&out["live_system"]["D"]), &w("D"));
        let spin = spinning_modes(&l, &d, d.rpm).unwrap();
        let s = &out["spinning"];
        close(&spin.frequencies, &flat(&s["frequencies"]), &w("spinning frequencies"));
        // the Python's states are 12 × 6, a column a mode
        let re: Vec<f64> = (0..12)
            .flat_map(|r| spin.states.iter().map(move |st| st[r].re))
            .collect();
        let im: Vec<f64> = (0..12)
            .flat_map(|r| spin.states.iter().map(move |st| st[r].im))
            .collect();
        close(&re, &flat(&s["states"]["re"]), &w("spinning states re"));
        close(&im, &flat(&s["states"]["im"]), &w("spinning states im"));
        close(&spin.energy.data, &flat(&s["energy"]), &w("spinning energy"));
        assert_eq!(
            (0..6).map(|j| spin.name(j)).collect::<Vec<_>>(),
            names(&s["names"]),
            "{name}"
        );
        let loads: Vec<f64> = [(150.0, 0.0, 0.0), (160.0, 1.3, 40.0), (171.0, 2.9, -25.0)]
            .iter()
            .flat_map(|(w, p, a)| load_in_time(&d, *w, *p, *a))
            .collect();
        close(&loads, &flat(&out["loads_in_time"]), &w("loads_in_time"));
    }
    assert_eq!(seen, 8);
}

#[test]
fn carry_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("carry: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let z = carry(&layout(&i["old"]), &layout(&i["new"]), &flat(&i["z"]));
        close(&z, &flat(&case["outputs"]["z"]), name);
    }
    assert_eq!(seen, 5);
}

fn run(case: &Value) -> LiveMounts {
    let i = &case["inputs"];
    let mut live = LiveMounts::new(layout(&i["layout"]), drive(&i["drive"]), CAPACITY);
    for step in i["script"].as_array().unwrap() {
        if let Some(n) = step.as_u64() {
            for _ in 0..n {
                live.advance(1.0 / 60.0);
            }
            continue;
        }
        match step[0].as_str().unwrap() {
            "layout" => live.set_layout(layout(&step[1])),
            "drive" => live.set_drive(drive(&step[1])),
            "speed" => live.set_speed(number(&step[1]), number(&step[2])),
            "hold" => live.hold(&flat(&step[1])),
            "let_go" => live.let_go(),
            "release" => live
                .release(step[1].as_u64().unwrap() as usize, number(&step[2]))
                .unwrap(),
            "reset" => live.reset(),
            s => panic!("no step {s}"),
        }
    }
    live
}

#[test]
fn the_live_runs_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let mut live = run(case);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");

        let rec = &out["record"];
        let every = rec["every"].as_u64().unwrap() as usize;
        let t: Vec<f64> = live.record.t.iter().copied().step_by(every).collect();
        close(&t, &flat(&rec["t"]), &w("record t"));
        let rows = rec["columns"].as_array().unwrap();
        assert_eq!(rows.len(), t.len(), "{name}: rows");
        // a group of columns at a time (the translations, the rotations, the forces): a column still by symmetry
        // is round-off, held to the scale of its kind
        for group in [0..3, 3..6, 6..11, 11..12, 12..13] {
            let found: Vec<f64> = live
                .record
                .rows
                .iter()
                .step_by(every)
                .flat_map(|r| r[group.clone()].to_vec())
                .collect();
            let want: Vec<f64> = rows
                .iter()
                .flat_map(|r| group.clone().map(|c| number(&r[c])).collect::<Vec<_>>())
                .collect();
            close(&found, &want, &w(&format!("record {}", COLUMNS[group.start])));
        }

        let b = &out["books"];
        let step = live.step_size();
        for (k, v) in [
            ("t", live.t),
            ("omega", live.omega),
            ("phase", live.phase),
            ("target", live.target),
            ("rate", live.rate),
            ("changed_at", live.changed_at),
            ("step_size", step),
        ] {
            one(v, &b[k], &w(k));
        }
        close(&live.z, &flat(&b["z"]), &w("z"));
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
        close(&live.load(), &flat(&b["load"]), &w("load"));
        close(
            &live.mount_forces().concat(),
            &flat(&b["mount_forces"]),
            &w("mount forces"),
        );
        assert_eq!(live.ramping(), b["ramping"].as_bool().unwrap(), "{name}: ramping");
        assert_eq!(live.held, b["held"].as_bool().unwrap(), "{name}: held");

        let column = |c: &str| -> Vec<f64> { live.record.rows.iter().map(|r| r[col(c)]).collect() };
        let (rpm, peak) = by_speed(&column("speed"), &column("phase"), &column("floor"));
        close(&rpm, &flat(&out["by_speed"]["rpm"]), &w("by_speed rpm"));
        close(&peak, &flat(&out["by_speed"]["peak"]), &w("by_speed peak"));
    }
    assert_eq!(seen, 6);
}
