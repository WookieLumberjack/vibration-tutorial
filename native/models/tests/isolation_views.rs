//! Vibration isolation's views against the Python's (`tests/golden/isolation_views.json`; `tests/golden.py` says
//! what it holds): each trial's isolator; each state's readouts, design notes, chart, sweep and both built tabs
//! from made-up points and turns; and live runs as the page makes them, the dwells landed on the Transmissibility
//! tab and the turns built on the Floor force tab.

use crate::helpers::{fixture, flat_nan, near, near_nan, number, quoted};
use faer::c64;
use serde_json::Value;
use vib_models::isolation::{Isolator, Mount};
use vib_models::isolation_trials::{IsolationTrial, Start};
use vib_models::isolation_views::{
    Chart, ForceView, Key, TView, chart, design_note, force_view, mount_info, steady_note, sweep_speeds, t_view,
};
use vib_models::live_isolation::{CAPACITY, LiveIsolation, Shaking, by_speed, col, dwell};
use vib_models::plot::Curve;
use vib_models::recorder::{Point, Recorder};

const RTOL: f64 = 1e-6;

fn text(found: &str, want: &Value, what: &str) {
    assert_eq!(found, want.as_str().unwrap(), "{what}");
}

fn shaking(v: &Value) -> Shaking {
    if v.as_u64().unwrap() == 0 {
        Shaking::Machine
    } else {
        Shaking::Floor
    }
}

fn isolator(v: &Value) -> Isolator {
    Isolator {
        mass: number(&v["mass"]),
        rpm: number(&v["rpm"]),
        unbalance: number(&v["unbalance"]),
        deflection: number(&v["deflection"]),
        zeta: number(&v["zeta"]),
        mount: Mount::from_name(v["mount"].as_str().unwrap()).unwrap(),
        stiffness_ratio: number(&v["stiffness_ratio"]),
        stage_mass: number(&v["stage_mass"]),
        block: number(&v["block"]),
    }
}

fn state(v: &Value) -> IsolationTrial {
    IsolationTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap_or_default().into(), // a fixture leaves a trial's note out (#950 decision 12)
        deflection_mm: number(&v["deflection_mm"]),
        zeta: number(&v["zeta"]),
        mount: Mount::from_name(v["mount"].as_str().unwrap()).unwrap(),
        stiffness_ratio: number(&v["stiffness_ratio"]),
        stage_mass: number(&v["stage_mass"]),
        block: number(&v["block"]),
        rpm: number(&v["rpm"]),
        ramp: number(&v["ramp"]),
        tab: v["tab"].as_u64().unwrap() as usize,
        mass: number(&v["mass"]),
        unbalance: number(&v["unbalance"]),
        shaking: shaking(&v["shaking"]),
        target: number(&v["target"]),
        theory: v["theory"].as_bool().unwrap(),
        start: match v["start"].as_u64() {
            None => None,
            Some(0) => Some(Start::Run),
            Some(_) => Some(Start::RunUp),
        },
    }
}

fn curve(found: &Curve, want: &Value, what: &str) {
    near_nan(&format!("{what} x"), &found.x, &want["x"], RTOL);
    near_nan(&format!("{what} y"), &found.y, &want["y"], RTOL);
}

fn same_t(found: &TView, want: &Value, what: &str) {
    curve(&found.machine, &want["machine"], &format!("{what}: machine"));
    curve(&found.floor, &want["floor"], &format!("{what}: floor"));
    curve(&found.earlier, &want["earlier"], &format!("{what}: earlier"));
    curve(&found.isolator, &want["isolator"], &format!("{what}: isolator"));
    let family = want["family"].as_array().unwrap();
    assert_eq!(found.family.len(), family.len(), "{what}: family");
    for (c, w) in found.family.iter().zip(family) {
        curve(c, w, &format!("{what}: family"));
    }
    near(&format!("{what}: speed"), &[found.speed], &want["speed"], RTOL);
    text(&found.note, &want["note"], &format!("{what}: note"));
}

fn same_force(found: &ForceView, want: &Value, what: &str) {
    curve(&found.built, &want["built"], &format!("{what}: built"));
    curve(&found.rigid, &want["rigid"], &format!("{what}: rigid"));
    curve(&found.theory, &want["theory"], &format!("{what}: theory"));
    near_nan(
        &format!("{what}: range"),
        &[found.rpm_range.0, found.rpm_range.1],
        &want["rpm_range"],
        RTOL,
    );
    text(&found.title, &want["title"], &format!("{what}: title"));
    text(&found.unit, &want["unit"], &format!("{what}: unit"));
    text(&found.names.0, &want["names"][0], &format!("{what}: names"));
    text(&found.names.1, &want["names"][1], &format!("{what}: names"));
    text(&found.note, &want["note"], &format!("{what}: note"));
}

fn same_chart(found: &Chart, want: &Value, what: &str) {
    let levels = want["levels"].as_array().unwrap();
    assert_eq!(found.levels.len(), levels.len(), "{what}: levels");
    for (c, w) in found.levels.iter().zip(levels) {
        curve(c, w, &format!("{what}: level"));
    }
    curve(&found.now, &want["now"], &format!("{what}: now"));
    near_nan(
        &format!("{what}: range"),
        &[found.rpm_range.0, found.rpm_range.1],
        &want["rpm_range"],
        RTOL,
    );
    text(&found.note, &want["note"], &format!("{what}: note"));
}

#[test]
fn each_trials_isolator_is_the_pythons() {
    let f = fixture("isolation_views.json");
    for t in f["trials"].as_array().unwrap() {
        let s = state(&t["setup"]);
        let (found, want) = (s.isolator(), isolator(&t["isolator"]));
        assert_eq!(found, want, "{}", s.name);
    }
    assert_eq!(
        IsolationTrial::default(),
        state(&f["cases"]["opening"]["inputs"]["state"])
    );
}

#[test]
fn each_states_views_are_the_pythons() {
    let f = fixture("isolation_views.json");
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let s = state(&i["state"]);
        let iso = s.isolator();
        let points: Vec<Point<Key>> = i["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| Point {
                freq_hz: number(&p[0]),
                response: c64::new(number(&p[1]), number(&p[2])),
                key: (isolator(&p[3]), shaking(&p[4])),
            })
            .collect();
        let (rpm, peaks) = (flat_nan(&i["rpm"]), flat_nan(&i["peaks"]));
        let out = &case["outputs"];
        text(&mount_info(&iso), &out["mount_info"], &format!("{name}: mount_info"));
        let mut k = 0;
        for t in [0.09, 3.86] {
            for sh in [Shaking::Machine, Shaking::Floor] {
                text(
                    &steady_note(&iso, t, sh),
                    &out["steady_note"][k],
                    &format!("{name}: steady_note"),
                );
                k += 1;
            }
        }
        for (k, x) in [0.9, 0.5, 0.99, 1.0].iter().enumerate() {
            text(
                &design_note(&iso, *x),
                &out["design_note"][k],
                &format!("{name}: design_note"),
            );
        }
        same_chart(&chart(&iso), &out["chart"], &format!("{name}: chart"));
        near_nan(&format!("{name}: sweep"), &sweep_speeds(&s), &out["sweep_speeds"], RTOL);
        for (k, (ps, theory)) in [(&points[..], false), (&points[..], true), (&[][..], false)]
            .into_iter()
            .enumerate()
        {
            same_t(
                &t_view(&s, ps, theory),
                &out["t_view"][k],
                &format!("{name}: t_view {k}"),
            );
        }
        for (k, (r, p, theory)) in [
            (&rpm[..], &peaks[..], false),
            (&rpm[..], &peaks[..], true),
            (&[][..], &[][..], true),
        ]
        .into_iter()
        .enumerate()
        {
            same_force(
                &force_view(&s, r, p, theory),
                &out["force_view"][k],
                &format!("{name}: force_view {k}"),
            );
        }
    }
    assert_eq!(seen, 11);
}

#[test]
fn the_live_views_are_the_pythons() {
    let f = fixture("isolation_views.json");
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let mut s = state(&case["inputs"]["state"]);
        let mut live = LiveIsolation::new(s.isolator(), s.shaking, CAPACITY);
        let mut recorder: Recorder<Key> = Recorder::default();
        let mut checkpoints = case["outputs"]["checkpoints"].as_array().unwrap().iter();
        for step in case["inputs"]["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                    if let Some(m) = dwell(&live) {
                        recorder.land(&m, &(s.key(), live.shaking));
                    }
                }
                let want = checkpoints.next().unwrap();
                let what = format!("{name} at {}", live.t);
                near(&format!("{what}: t"), &[live.t], &want["t"], RTOL);
                assert_eq!(
                    recorder.points.len() as u64,
                    want["landed"].as_u64().unwrap(),
                    "{what}: landed"
                );
                same_t(&t_view(&s, &recorder.points, true), &want["t_view"], &what);
                let column = if live.shaking == Shaking::Machine { "floor" } else { "x" };
                let rows = &live.record.rows;
                let speed: Vec<f64> = rows.iter().map(|r| r[col("speed")]).collect();
                let phase: Vec<f64> = rows.iter().map(|r| r[col("phase")]).collect();
                let y: Vec<f64> = rows.iter().map(|r| r[col(column)]).collect();
                let (rpm, peaks) = by_speed(&speed, &phase, &y);
                same_force(&force_view(&s, &rpm, &peaks, true), &want["force_view"], &what);
                continue;
            }
            match step[0].as_str().unwrap() {
                "set" => {
                    s.deflection_mm = number(&step[1]["deflection_mm"]);
                    live.set_isolator(s.isolator());
                }
                "speed" => {
                    live.set_speed(number(&step[1]), number(&step[2]));
                    s.rpm = number(&step[1]);
                }
                "shake" => {
                    live.set_shaking(shaking(&step[1]));
                    s.shaking = shaking(&step[1]);
                }
                other => panic!("no step {other}"),
            }
        }
        assert!(checkpoints.next().is_none(), "{name}: checkpoints left");
    }
    assert_eq!(seen, 2);
}

#[test]
fn the_worked_example_is_the_defaults() {
    // the notes' worked example, on the page's defaults (tied in Rust, #1073 RST-2)
    let iso = Isolator::default();
    assert_eq!(
        (iso.deflection, iso.zeta),
        (quoted("isolation", "0.005"), quoted("isolation", "0.05"))
    );
    assert!((iso.natural_hz() - quoted("isolation", "7.048")).abs() < 5e-4);
    assert!((iso.damping() - quoted("isolation", "442.9")).abs() < 0.05);
}
