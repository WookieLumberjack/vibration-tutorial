//! The Rotor measurements model against the Python's numbers (`tests/golden/rotor_measurements_model.json`;
//! `tests/golden.py`'s `rotor_measurements_model` says what it holds).

use crate::builder_plain;

use builder_plain::{close, fixture, flat, number, rotor};
use faer::c64;
use serde_json::Value;
use vib_models::rotor_builder::{Rotor, assemble};
use vib_models::rotor_measurements::{self as rm, Bow, Kind, Runout, Sensor};

fn cases() -> Value {
    fixture("rotor_measurements_model")["cases"].clone()
}

/// A complex array, any shape, flattened: its real parts then its imaginary parts.
fn complex_flat(v: &Value) -> Vec<f64> {
    let mut out = flat(&v["re"]);
    out.extend(flat(&v["im"]));
    out
}

fn split(z: &[c64]) -> Vec<f64> {
    z.iter().map(|z| z.re).chain(z.iter().map(|z| z.im)).collect()
}

fn split_rows(z: &[Vec<c64>]) -> Vec<f64> {
    let all: Vec<c64> = z.iter().flatten().copied().collect();
    split(&all)
}

fn kind(v: &Value) -> Kind {
    match v.as_str().unwrap() {
        "probe" => Kind::Probe,
        "velocity" => Kind::Velocity,
        k => panic!("a sensor of kind {k}"),
    }
}

fn sensor(v: &Value) -> Sensor {
    Sensor {
        kind: kind(&v["kind"]),
        bearing: number(&v["bearing"]) as usize,
        angle: number(&v["angle"]),
        z: number(&v["z"]),
    }
}

fn same_sensors(found: &[Sensor], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many");
    for (f, w) in found.iter().zip(want) {
        let s = sensor(w);
        assert_eq!((f.kind, f.bearing), (s.kind, s.bearing), "{what}");
        close(&[f.angle, f.z], &[s.angle, s.z], what);
        assert_eq!(f.label(), w["label"].as_str().unwrap(), "{what}: a label");
    }
}

#[test]
fn the_angles_are_labeled_as_the_python_does() {
    let c = cases();
    for (a, l) in flat(&c["labels"]["angles"])
        .iter()
        .zip(c["labels"]["labels"].as_array().unwrap())
    {
        assert_eq!(rm::angle_label(*a), l.as_str().unwrap(), "{a}°");
    }
}

#[test]
fn each_rotor_is_measured_as_the_python_measures_it() {
    let c = cases();
    for name in ["opening", "one mode", "one mode, pushed"] {
        let w = &c[name];
        let r: Rotor = rotor(&w["rotor"]);
        let assembly = assemble(&r).unwrap();
        let chosen = rm::sensors(&r, &[], rm::PROBE_INBOARD);
        same_sensors(&chosen, &w["layouts"]["opening"], &format!("{name}: the sensors"));
        same_sensors(
            &rm::sensors(&r, &[rm::XY], -0.05),
            &w["layouts"]["xy, outboard"],
            &format!("{name}: a pair set, outboard"),
        );
        same_sensors(
            &rm::sensors(&r, &[], 5.0),
            &w["layouts"]["past the middle"],
            &format!("{name}: past the middle"),
        );
        let rows: Vec<f64> = rm::rows(&r, &chosen).concat();
        close(&rows, &flat(&w["rows"]), &format!("{name}: the rows"));

        let bow = Bow {
            size: number(&w["bow"]["size"]),
            angle: number(&w["bow"]["angle"]),
        };
        let push = number(&w["push"]);
        close(
            &split(&rm::bow_shape(&r, bow)),
            &complex_flat(&w["bow shape"]),
            &format!("{name}: the bow"),
        );
        close(
            &split(&rm::bow_load(&assembly, bow)),
            &complex_flat(&w["bow load"]),
            &format!("{name}: the bow's load"),
        );
        close(
            &split(&rm::push_load(&r, push)),
            &complex_flat(&w["push load"]),
            &format!("{name}: a constant force"),
        );

        let rpm = flat(&w["rpm"]);
        let v = rm::steady_vectors(&assembly, &chosen, &rpm, bow, push);
        close(
            &split_rows(&v),
            &complex_flat(&w["steady"]),
            &format!("{name}: the steady vectors"),
        );
        close(
            &split_rows(&rm::integrate(&v, &rpm)),
            &complex_flat(&w["integrated"]),
            &format!("{name}: integrated"),
        );
        close(
            &split_rows(&rm::compensate(&v, &v[0])),
            &complex_flat(&w["compensated"]),
            &format!("{name}: compensated"),
        );

        let compat = rm::compatibility(&r, number(&w["top"]));
        let want = &w["compatibility"];
        assert!(compat.error.is_none() && want["error"].is_null(), "{name}: worked out");
        assert_eq!(compat.bearings, want["bearings"].as_bool().unwrap(), "{name}");
        assert_eq!(compat.ok(), want["ok"].as_bool().unwrap(), "{name}: ok");
        assert_eq!(compat.onset.is_none(), want["onset"].is_null(), "{name}: the onset");
        let criticals: Vec<f64> = compat.criticals.iter().map(|c| c.rpm).collect();
        close(&criticals, &flat(&want["criticals"]), &format!("{name}: the criticals"));
        close(
            &[compat.slow_roll],
            &[number(&want["slow roll"])],
            &format!("{name}: slow roll"),
        );
    }
}

#[test]
fn a_rotor_without_bearings_cant_be_measured() {
    let r = Rotor::default();
    let compat = rm::compatibility(&r, 3000.0);
    assert!(!compat.bearings && !compat.ok());
}

#[test]
fn the_runout_reads_as_the_pythons() {
    let w = &cases()["runout"];
    let runout = Runout {
        size: number(&w["runout"]["size"]),
        angle: number(&w["runout"]["angle"]),
        scratch: number(&w["runout"]["scratch"]),
    };
    let betas = flat(&w["betas"]);
    let readings: Vec<f64> = betas.iter().map(|b| runout.reading(*b)).collect();
    close(&readings, &flat(&w["readings"]), "the readings");
    let phis = flat(&w["phis"]);
    for (k, s) in w["sensors"].as_array().unwrap().iter().enumerate() {
        let s = sensor(s);
        let at: Vec<f64> = phis.iter().map(|p| runout.at(&s, *p)).collect();
        close(&at, &flat(&w["at"][k]), &format!("sensor {k}: at"));
        let v = runout.vector(&s);
        let want = &w["vectors"][k];
        close(
            &[v.re, v.im],
            &[number(&want["re"]), number(&want["im"])],
            &format!("sensor {k}: its 1X"),
        );
    }
}

#[test]
fn both_trackers_read_as_the_pythons() {
    let w = &cases()["tracking"];
    let sig = &w["signal"];
    let (t, phase, omega) = (flat(&sig["t"]), flat(&sig["phase"]), flat(&sig["omega"]));
    let s: Vec<Vec<f64>> = sig["s"].as_array().unwrap().iter().map(flat).collect();
    let chunks: Vec<(usize, usize)> = w["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (number(&c[0]) as usize, number(&c[1]) as usize))
        .collect();

    let mut revs = rm::Revolutions::new(2);
    let mut found = Vec::new();
    for (a, b) in &chunks {
        found.extend(revs.feed(&phase[*a..*b], &omega[*a..*b], &s[*a..*b]));
    }
    let speeds: Vec<f64> = found.iter().map(|(w, _)| *w).collect();
    close(&speeds, &flat(&w["revolutions"]["speeds"]), "the revolutions' speeds");
    let vectors: Vec<Vec<c64>> = found.into_iter().map(|(_, v)| v).collect();
    close(
        &split_rows(&vectors),
        &complex_flat(&w["revolutions"]["vectors"]),
        "the revolutions' vectors",
    );

    let band = &w["band"];
    let start: Vec<c64> = flat(&band["start"]["re"])
        .into_iter()
        .zip(flat(&band["start"]["im"]))
        .map(|(re, im)| c64::new(re, im))
        .collect();
    let mut filter = rm::BandFilter::new(number(&band["settling"]), &start, omega[0], phase[0]);
    close(
        &[filter.tau, filter.bandwidth()],
        &[number(&band["tau"]), number(&band["bandwidth"])],
        "the filter's τ and bandwidth",
    );
    let mut read = Vec::new();
    for (a, b) in &chunks {
        read.extend(filter.feed(&t[*a..*b], &phase[*a..*b], &omega[*a..*b], &s[*a..*b]));
    }
    let speeds: Vec<f64> = read.iter().map(|(w, _)| *w).collect();
    close(&speeds, &flat(&band["speeds"]), "the filter's speeds");
    let vectors: Vec<Vec<c64>> = read.into_iter().map(|(_, v)| v).collect();
    close(
        &split_rows(&vectors),
        &complex_flat(&band["vectors"]),
        "the filter's vectors",
    );
    close(&[rm::band_width(0.5)], &[number(&w["band width"])], "the band's width");
}

#[test]
fn a_single_mode_is_tuned_as_the_pythons() {
    let w = &cases()["single mode"];
    let one = rm::one_mode(3000.0, 0.02, true);
    let bearings: Vec<f64> = one.bearings.iter().flat_map(|b| [b.kxx, b.cxx]).collect();
    close(&bearings, &flat(&w["bearings"]), "its bearings");
    close(&[one.discs[0].unbalance], &[number(&w["unbalance"])], "its unbalance");
    close(
        &[rm::push_size(&one, 0.02)],
        &[number(&w["push size"])],
        "its constant force",
    );
}
