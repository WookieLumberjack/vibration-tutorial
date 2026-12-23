//! Signals & spectra's live run against the Python's (`tests/golden/live_signals.json`; `tests/golden.py` says what it
//! holds): each script's steps (settle, hit, the body, sensor, force and acquisition changed as it runs, reset), and
//! after each the clock, the states, the books, the trace and samples, the analyzer and the truths; then the
//! accelerances, a blow's spectrum and the random force's PSD.
//!
//! The noise isn't NumPy's (`live_signals`' module), so the random force and the measurement noise are checked here by
//! their statistics: the force's RMS and its averaged PSD against `random_psd`, and the noise's RMS on a quiet body.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::live_signals::{
    Acquisition, Body, Channel, Drive, Excitation, LiveSignals, Sensor, accelerance, accelerances, blow_spectrum,
    random_psd, steps_a_sample,
};
use vib_models::signals::{FILTER_POLES, FILTER_RATIO, Window, anti_alias};
use vib_models::stepping::Stepper;

/// A run is thousands of exact steps: each the Python's to round-off, their sum drifts further.
const MOTION: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_signals.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => vec![],
        _ => vec![number(v)],
    }
}

fn complex(v: &Value) -> Vec<c64> {
    if let Value::Array(a) = v {
        // a list of complex numbers, each {re, im}
        return a.iter().map(|z| c64::new(number(&z["re"]), number(&z["im"]))).collect();
    }
    let (re, im) = (flat(&v["re"]), flat(&v["im"]));
    re.into_iter().zip(im).map(|(r, i)| c64::new(r, i)).collect()
}

/// Each of `got` within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w} (of {scale})"
        );
    }
}

fn close_c(what: &str, got: &[c64], want: &[c64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    // to the largest of `want`: a blow's spectrum has notches where only cancellation is left
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.norm()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn body(v: &Value) -> Body {
    Body {
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
    }
}

fn sensor(v: &Value) -> Sensor {
    Sensor {
        mass: number(&v["mass"]),
        hz: number(&v["hz"]),
        zeta: number(&v["zeta"]),
    }
}

/// `e` with the fields `v` names.
fn excitation(mut e: Excitation, v: &Value) -> Excitation {
    for (k, x) in v.as_object().unwrap() {
        match k.as_str() {
            "drive" => e.drive = Drive::from_name(x.as_str().unwrap()).unwrap(),
            "f1" => e.f1 = number(x),
            "force1" => e.force1 = number(x),
            "f2" => e.f2 = number(x),
            "force2" => e.force2 = number(x),
            "sweep" => e.sweep = number(x),
            "random" => e.random = number(x),
            "hammer" => e.hammer = number(x),
            "tip" => e.tip = number(x),
            "auto_hit" => e.auto_hit = x.as_bool().unwrap(),
            _ => panic!("an excitation's field: {k}"),
        }
    }
    e
}

fn acquisition(mut a: Acquisition, v: &Value) -> Acquisition {
    for (k, x) in v.as_object().unwrap() {
        match k.as_str() {
            "fs" => a.fs = number(x),
            "filtered" => a.filtered = x.as_bool().unwrap(),
            "noise" => a.noise = number(x),
            "block" => a.block = x.as_u64().unwrap() as usize,
            "window" => a.window = Window::from_name(x.as_str().unwrap()).unwrap(),
            "overlap" => a.overlap = number(x),
            "averages" => a.averages = x.as_u64().unwrap() as usize,
            "channel" => a.channel = Channel::from_name(x.as_str().unwrap()).unwrap(),
            _ => panic!("an acquisition's field: {k}"),
        }
    }
    a
}

fn check(what: &str, live: &LiveSignals, want: &Value, steps: Option<usize>) {
    if let Some(n) = steps {
        assert_eq!(n as f64, number(&want["steps"]), "{what}: steps");
    }
    close(&format!("{what}: t"), &[live.t], &[number(&want["t"])], 1e-9);
    assert_eq!(live.steps_a_sample() as f64, number(&want["K"]), "{what}: K");
    close(&format!("{what}: h"), &[live.step_size()], &[number(&want["h"])], 1e-9);
    // the body's and sensor's states and the tones' generators, each group to its own size
    let x = flat(&want["x"]);
    for (name, range) in [("body", 0..2), ("sensor", 2..4), ("tones", 20..24)] {
        close(&format!("{what}: x {name}"), &live.x[range.clone()], &x[range], MOTION);
    }
    // The filters' states are in controller form, each the last's derivative: they span powers of the corner
    // (2.5 kHz), and the higher derivatives round off far past what they pass. What they pass is compared: each
    // filter's output, c·x, to the size of the readings.
    let (_, _, c) = anti_alias(live.acquisition.fs, FILTER_POLES, FILTER_RATIO);
    let pass = |x: &[f64], from: usize| c.iter().zip(&x[from..]).map(|(c, x)| c * x).sum::<f64>();
    let got = [pass(&live.x, 4), pass(&live.x, 12)];
    let wanted = [pass(&x, 4), pass(&x, 12)];
    let readings = flat(&want["trace_last"]);
    let scale = wanted
        .iter()
        .chain(readings.iter().skip(2))
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (k, (g, w)) in got.iter().zip(wanted).enumerate() {
        assert!(
            (g - w).abs() <= MOTION * scale + 1e-15,
            "{what}: filter {k} passes {g}, the Python's {w} (of {scale})"
        );
    }
    close(
        &format!("{what}: energy"),
        &[live.energy()],
        &[number(&want["energy"])],
        MOTION,
    );
    let jumps = want["jumps"].as_array().unwrap();
    assert_eq!(live.jumps.len(), jumps.len(), "{what}: jumps");
    for (j, w) in live.jumps.iter().zip(jumps) {
        assert_eq!(j.cause, w[2].as_str().unwrap(), "{what}: a jump's cause");
        close(
            &format!("{what}: jump"),
            &[j.t, j.energy],
            &[number(&w[0]), number(&w[1])],
            MOTION,
        );
    }
    assert_eq!(live.trace.len() as f64, number(&want["trace"]), "{what}: trace rows");
    assert_eq!(live.samples.len() as f64, number(&want["samples"]), "{what}: samples");
    if !live.trace.is_empty() {
        let last = live.trace.row(live.trace.len() - 1);
        let w = flat(&want["trace_last"]);
        close(&format!("{what}: trace's motion"), &last[..2], &w[..2], MOTION);
        close(&format!("{what}: trace's readings"), &last[2..], &w[2..], MOTION);
    }
    if !live.samples.is_empty() {
        let last = live.samples.row(live.samples.len() - 1);
        close(
            &format!("{what}: last sample"),
            last,
            &flat(&want["samples_last"]),
            MOTION,
        );
    }
    assert_eq!(live.blocks as f64, number(&want["blocks"]), "{what}: blocks");
    assert_eq!(live.averaged() as f64, number(&want["averaged"]), "{what}: averaged");
    match live.spectrum() {
        None => assert!(want["amplitude"].is_null(), "{what}: a spectrum"),
        Some(s) => {
            close(
                &format!("{what}: amplitude"),
                &s.amplitude,
                &flat(&want["amplitude"]),
                MOTION,
            );
            close(&format!("{what}: psd"), &s.psd, &flat(&want["psd"]), 10.0 * MOTION);
        }
    }
    let (times, _, rows) = live.spectrogram();
    close(&format!("{what}: history"), &times, &flat(&want["history"]), 1e-9);
    if let Some(first) = rows.first() {
        close(
            &format!("{what}: history's first"),
            first,
            &flat(&want["history_first"]),
            MOTION,
        );
    }
    let (ft, fx) = live.filling();
    let filling = want["filling"].as_array().unwrap();
    assert_eq!(ft.len() as f64, number(&filling[0]), "{what}: filling");
    if let (Some(t), Some(x)) = (ft.last(), fx.last()) {
        close(
            &format!("{what}: filling's last t"),
            &[*t],
            &[number(&filling[1])],
            1e-9,
        );
        // a sample is a reading at an instant: to the motion's size, which is the trace's
        let scale = flat(&want["trace_last"]).iter().fold(1e-300f64, |m, v| m.max(v.abs()));
        let w = number(&filling[2]);
        assert!(
            (x - w).abs() <= 1e3 * MOTION * scale.max(w.abs()),
            "{what}: filling's last {x}, the Python's {w}"
        );
    }
    close(
        &format!("{what}: next sample"),
        &[live.next_sample()],
        &[number(&want["next_sample"])],
        1e-9,
    );
    let blows: Vec<f64> = live.blows.iter().copied().collect();
    close(&format!("{what}: blows"), &blows, &flat(&want["blows"]), 1e-9);
    let truth: Vec<f64> = live
        .tone_truth()
        .iter()
        .flat_map(|u| [u.hz, u.acceleration, u.force])
        .collect();
    close(&format!("{what}: truth"), &truth, &flat(&want["truth"]), 1e-7);
}

#[test]
fn the_scripts_step_as_the_pythons() {
    let f = fixture();
    for (name, case) in f["runs"].as_object().unwrap() {
        let mut live = LiveSignals::new(
            body(&case["body"]),
            sensor(&case["sensor"]),
            excitation(Excitation::default(), &case["excitation"]),
            acquisition(Acquisition::default(), &case["acquisition"]),
            1,
        );
        let steps = case["steps"].as_array().unwrap();
        check(&format!("{name} new"), &live, &steps[0], None);
        for (i, op) in case["script"].as_array().unwrap().iter().enumerate() {
            let mut n = None;
            match op[0].as_str().unwrap() {
                "advance" => n = Some(live.advance(number(&op[1]))),
                "hit" => live.hit(),
                "settle" => live.settle(),
                "body" => live.set_body(Body {
                    mass: number(&op[1]),
                    stiffness: number(&op[2]),
                    damping: number(&op[3]),
                }),
                "sensor" => live.set_sensor(Sensor {
                    mass: number(&op[1]),
                    hz: number(&op[2]),
                    zeta: number(&op[3]),
                }),
                "excitation" => live.set_excitation(excitation(live.excitation, &op[1])),
                "acquisition" => live.set_acquisition(acquisition(live.acquisition, &op[1])),
                "reset" => live.reset(),
                other => panic!("an op: {other}"),
            }
            check(&format!("{name} step {} {op}", i + 1), &live, &steps[i + 1], n);
        }
    }
}

#[test]
fn the_truths_the_spectra_are_read_against() {
    let f = fixture();
    let hz = flat(&f["hz"]);
    let bodies = [
        ("default", Body::default(), Sensor::default()),
        (
            "heavy sensor",
            Body::tuned(200.0, 0.01, 0.1),
            Sensor {
                mass: 0.05,
                ..Sensor::default()
            },
        ),
    ];
    for (name, b, s) in bodies {
        close_c(
            &format!("{name}: accelerances"),
            &accelerances(&b, &s, &hz),
            &complex(&f["accelerances"][name]),
            1e-7,
        );
        let one: Vec<c64> = [30.0, 200.0, 1000.0].iter().map(|&h| accelerance(&b, &s, h)).collect();
        close_c(
            &format!("{name}: accelerance"),
            &one,
            &complex(&f["accelerance"][name]),
            1e-7,
        );
    }
    for (tip, want) in f["blow"].as_object().unwrap() {
        close_c(
            &format!("blow {tip}"),
            &blow_spectrum(100.0, tip.parse().unwrap(), &hz),
            &complex(want),
            1e-7,
        );
    }
    close("random psd", &random_psd(1.5, &hz), &flat(&f["random_psd"]), 1e-7);
    for c in f["steps_a_sample"].as_array().unwrap() {
        let c = flat(c);
        let e = Excitation {
            f1: c[0],
            f2: c[1],
            tip: c[2],
            ..Excitation::default()
        };
        let a = Acquisition {
            fs: c[3],
            ..Acquisition::default()
        };
        assert_eq!(steps_a_sample(&e, &a) as f64, c[4], "steps_a_sample {c:?}");
    }
}

#[test]
fn the_random_force_has_its_rms_and_psd() {
    let e = Excitation {
        drive: Drive::Noise,
        random: 2.0,
        ..Excitation::default()
    };
    // filtered: the force is white to about 2.6 kHz, and sampled bare at 2048 Hz it would fold back into the band
    let a = Acquisition {
        fs: 2048.0,
        block: 512,
        averages: 200,
        channel: Channel::Force,
        ..Acquisition::default()
    };
    let mut live = LiveSignals::new(Body::default(), Sensor::default(), e, a, 7);
    for _ in 0..60 {
        live.advance(0.5);
    }
    let force = live.trace.column(3, 0); // the analog force, every step
    let rms = (force.iter().map(|f| f * f).sum::<f64>() / force.len() as f64).sqrt();
    assert!((rms - 2.0).abs() < 0.05, "the random force's RMS {rms}, set to 2 N");
    let s = live.spectrum().expect("blocks");
    assert_eq!(s.blocks, 200);
    let truth = random_psd(2.0, &s.freqs);
    // 200 blocks average each line to about ±7 %: the band's mean (the filter's passband) to about 1 %
    let (lo, hi) = (10, 100); // 40 … 400 Hz
    let ratio: f64 = (lo..hi).map(|i| s.psd[i] / truth[i]).sum::<f64>() / (hi - lo) as f64;
    assert!((ratio - 1.0).abs() < 0.03, "the PSD reads {ratio} of the truth");
}

#[test]
fn the_measurement_noise_has_its_rms() {
    let e = Excitation {
        drive: Drive::None,
        ..Excitation::default()
    };
    let a = Acquisition {
        noise: 0.3,
        ..Acquisition::default()
    };
    let mut live = LiveSignals::new(Body::default(), Sensor::default(), e, a, 3);
    for _ in 0..20 {
        live.advance(0.5);
    }
    let acc = live.samples.column(0, 0);
    let rms = (acc.iter().map(|a| a * a).sum::<f64>() / acc.len() as f64).sqrt();
    assert!((rms - 0.3).abs() < 0.01, "the noise's RMS {rms}, set to 0.3");
    let mean = acc.iter().sum::<f64>() / acc.len() as f64;
    assert!(mean.abs() < 0.01, "the noise's mean {mean}");
    // the same seed draws the same run
    let mut again = LiveSignals::new(Body::default(), Sensor::default(), e, a, 3);
    for _ in 0..20 {
        again.advance(0.5);
    }
    assert_eq!(again.samples.column(0, 0), acc);
}
