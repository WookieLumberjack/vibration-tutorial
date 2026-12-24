//! The Rotor measurements page's live run against the Python's (`tests/golden/rotor_measurements_live.json`;
//! `tests/golden.py`'s `rotor_measurements_live` says what it holds). The Python drew the app's generator's noise,
//! so the raw readings are compared too.

mod builder_plain;

use builder_plain::{close, fixture, flat, number, rotor};
use faer::c64;
use serde_json::Value;
use vib_models::live_measurement::{LiveMeasurement, Setup, Stage};
use vib_models::rotor_measurements::{Bow, Runout};

/// The Python's `MEASUREMENT_ADVANCE`.
const ADVANCE: f64 = 0.75;

fn setup(v: &Value) -> Setup {
    Setup {
        angles: v["angles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| (number(&a[0]), number(&a[1])))
            .collect(),
        distance: number(&v["distance"]),
        bow: Bow {
            size: number(&v["bow"]["size"]),
            angle: number(&v["bow"]["angle"]),
        },
        push: number(&v["push"]),
        runout: Runout {
            size: number(&v["runout"]["size"]),
            angle: number(&v["runout"]["angle"]),
            scratch: number(&v["runout"]["scratch"]),
        },
        probe_noise: number(&v["probe_noise"]),
        velocity_noise: number(&v["velocity_noise"]),
        settling: number(&v["settling"]),
        accel: number(&v["accel"]),
        decel: number(&v["decel"]),
        seed: v["seed"].as_u64().unwrap(),
    }
}

/// [revolution][sensor] as the fixture's complex array, real parts then imaginary.
fn split(rows: &[Vec<c64>]) -> Vec<f64> {
    let mut out: Vec<f64> = rows.iter().flatten().map(|z| z.re).collect();
    out.extend(rows.iter().flatten().map(|z| z.im));
    out
}

fn complex_flat(v: &Value) -> Vec<f64> {
    let mut out = flat(&v["re"]);
    out.extend(flat(&v["im"]));
    out
}

#[test]
fn every_run_is_measured_as_the_python_measures_it() {
    let cases = fixture("rotor_measurements_live")["cases"].clone();
    for (name, case) in cases.as_object().unwrap() {
        let inputs = &case["inputs"];
        let mut run = LiveMeasurement::new(
            rotor(&inputs["rotor"]),
            number(&inputs["top"]),
            number(&inputs["slow"]),
            setup(&inputs["setup"]),
        )
        .unwrap();
        let labels: Vec<String> = run.sensors.iter().map(|s| s.label()).collect();
        let want: Vec<String> = case["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect();
        assert_eq!(labels, want, "{name}: the sensors");
        let want_steps: Vec<usize> = flat(&case["steps"]).iter().map(|x| *x as usize).collect();
        let want_stages: Vec<&str> = case["stages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        let (mut steps, mut stages) = (vec![], vec![]);
        for _ in &want_steps {
            steps.push(run.advance(ADVANCE));
            stages.push(run.stage.key());
        }
        assert_eq!(stages, want_stages, "{name}: the stages");
        assert_eq!(steps, want_steps, "{name}: the steps");
        assert!(run.finished(), "{name}: finished");
        close(
            &[run.live.t(), run.live.rpm()],
            &[number(&case["t"]), number(&case["rpm"])],
            name,
        );

        let legs = case["legs"].as_array().unwrap();
        assert_eq!(run.legs.len(), legs.len(), "{name}: the legs");
        for (g, w) in run.legs.iter().zip(legs) {
            let what = format!("{name}, {}", g.stage.key());
            assert_eq!(g.stage.key(), w["stage"].as_str().unwrap(), "{what}");
            close(&[g.rate], &[number(&w["rate"])], &format!("{what}: rate"));
            close(&g.dft_rpm, &flat(&w["dft rpm"]), &format!("{what}: DFT rpm"));
            close(&split(&g.dft), &complex_flat(&w["dft"]), &format!("{what}: DFT"));
            close(&g.band_rpm, &flat(&w["band rpm"]), &format!("{what}: band rpm"));
            close(&split(&g.band), &complex_flat(&w["band"]), &format!("{what}: band"));
        }
        close(
            &split(&[run.slow_roll()]),
            &complex_flat(&case["slow roll"]),
            &format!("{name}: the slow-roll vector"),
        );

        let raw = &case["raw"];
        let n = raw["length"].as_u64().unwrap() as usize;
        assert_eq!(run.raw.len(), n, "{name}: raw samples");
        let rows = [0, n / 2, n - 1];
        close(
            &rows.map(|i| run.raw.t[i]),
            &flat(&raw["t"]),
            &format!("{name}: raw times"),
        );
        for (key, i) in ["first", "middle", "last"].iter().zip(rows) {
            close(run.raw.row(i), &flat(&raw[*key]), &format!("{name}: raw {key}"));
        }
        let last = run.live.record.len() - 1;
        close(
            run.live.record.row(last),
            &flat(&case["record last"]),
            &format!("{name}: the record's last row"),
        );
    }
}

#[test]
fn a_quiet_slow_roll_reads_the_runout_and_the_bow() {
    // the bow held exactly in the basis and the steady start: the slow-roll vector is the steady vector there
    let cases = fixture("rotor_measurements_live")["cases"].clone();
    let inputs = &cases["bowed, runout, quiet"]["inputs"];
    let mut run = LiveMeasurement::new(
        rotor(&inputs["rotor"]),
        number(&inputs["top"]),
        number(&inputs["slow"]),
        setup(&inputs["setup"]),
    )
    .unwrap();
    while run.stage == Stage::SlowRoll {
        run.advance(ADVANCE);
    }
    let steady = vib_models::rotor_measurements::steady_vectors(
        &run.live.assembly,
        &run.sensors,
        &[run.slow / vib_models::rotor_builder::RPM],
        run.setup.bow,
        run.setup.push,
    )[0]
    .clone();
    let want: Vec<c64> = steady.iter().zip(&run.runout_vectors).map(|(a, b)| a + b).collect();
    let scale = want.iter().fold(0.0_f64, |m, z| m.max(z.norm()));
    for (k, (got, want)) in run.slow_roll().iter().zip(&want).enumerate() {
        assert!((got - want).norm() < 1e-3 * scale, "sensor {k}: {got} against {want}");
    }
}
