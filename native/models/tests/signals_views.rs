//! Signals & spectra's views against the Python's (`tests/golden/signals_views.json`; `tests/golden.py` says what it
//! holds): each state's texts and tabs, and its run at rest, early and late (the block filling, the spectrum, the
//! forces, the readout, the spectrogram), and the opening's run changed as it runs.
//!
//! A noisy run (a random force, measurement noise) draws the app's own numbers, not NumPy's (`live_signals`' module):
//! its samples, spectrum, forces and spectrogram are compared by what doesn't depend on the draws (the clock, the
//! spans, the truths, the tones, the readout, the spectrogram's shape and note).

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_signals::{Channel, Drive, LiveSignals};
use vib_models::plot::Curve;
use vib_models::signals::Window;
use vib_models::signals_views::{
    self as view, Scale, SignalsState, Start, acquisition_note, configure, free_body, info, live, natural_hz, readout,
    sensor_view, spectrogram_view, spectrum_view, time_view, windows_view, zeta,
};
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
        "signals_views.json",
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

/// A curve as the fixture keeps it: every kth point (`thin`).
fn thin(what: &str, c: &Curve, want: &Value, rtol: f64) {
    let n = c.x.len();
    assert_eq!(n as f64, number(&want["n"]), "{what}: points");
    let k = (n / 40).max(1);
    let pick = |v: &[f64]| v.iter().step_by(k).copied().collect::<Vec<f64>>();
    close(&format!("{what}: x"), &pick(&c.x), &flat(&want["x"]), 1e-9);
    // to the whole curve's largest: the points kept may miss its peaks (a tone's line) and be round-off
    let scale = c.y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in pick(&c.y).iter().zip(flat(&want["y"])).enumerate() {
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}: y[{i}]: {g}, the Python's {w} (of {scale})"
        );
    }
}

fn whole(what: &str, c: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}: x"), &c.x, &flat(&want["x"]), 1e-9);
    close(&format!("{what}: y"), &c.y, &flat(&want["y"]), rtol);
}

fn state(v: &Value) -> SignalsState {
    let f = |k: &str| number(&v[k]);
    let name = |k: &str| v[k].as_str().unwrap_or_else(|| panic!("{k}: a name"));
    SignalsState {
        mass: f("mass"),
        stiffness: f("stiffness"),
        damping: f("damping"),
        sensor_mass: f("sensor_mass"),
        sensor_hz: f("sensor_hz"),
        sensor_zeta: f("sensor_zeta"),
        drive: match name("drive") {
            "NONE" => Drive::None,
            "TONES" => Drive::Tones,
            "CHIRP" => Drive::Chirp,
            "NOISE" => Drive::Noise,
            other => panic!("a drive: {other}"),
        },
        f1: f("f1"),
        force1: f("force1"),
        f2: f("f2"),
        force2: f("force2"),
        sweep: f("sweep"),
        random: f("random"),
        hammer: f("hammer"),
        tip: f("tip"),
        auto_hit: v["auto_hit"].as_bool().unwrap(),
        fs: f("fs"),
        filtered: v["filtered"].as_bool().unwrap(),
        noise: f("noise"),
        block: v["block"].as_u64().unwrap() as usize,
        window: match name("window") {
            "RECTANGULAR" => Window::Rectangular,
            "HANN" => Window::Hann,
            "FLAT_TOP" => Window::FlatTop,
            other => panic!("a window: {other}"),
        },
        overlap: f("overlap"),
        averages: v["averages"].as_u64().unwrap() as usize,
        channel: match name("channel") {
            "ACCELERATION" => Channel::Acceleration,
            "FORCE" => Channel::Force,
            other => panic!("a channel: {other}"),
        },
        scale: match name("scale") {
            "AMPLITUDE" => Scale::Amplitude,
            "PSD" => Scale::Psd,
            other => panic!("a scale: {other}"),
        },
        zoom: v["zoom"].as_bool().unwrap(),
        tab: v["tab"].as_u64().unwrap() as usize,
        start: match v["start"].as_str() {
            Some("SETTLED") => Some(Start::Settled),
            Some("RUN") => Some(Start::Run),
            None => None,
            Some(other) => panic!("a start: {other}"),
        },
    }
}

fn views(what: &str, run: &LiveSignals, st: &SignalsState, want: &Value, noisy: bool) {
    close(&format!("{what}: t"), &[run.t], &[number(&want["t"])], 1e-9);
    let (tv, w) = (time_view(run, st), &want["time"]);
    close(
        &format!("{what}: span"),
        &[tv.span.0, tv.span.1],
        &flat(&w["span"]),
        1e-9,
    );
    assert_eq!(tv.dots, w["dots"].as_bool().unwrap(), "{what}: dots");
    assert_eq!(tv.label, w["label"].as_str().unwrap(), "{what}: label");
    assert_eq!(tv.units, w["units"].as_str().unwrap(), "{what}: units");
    close(&format!("{what}: blows"), &tv.blows.x, &flat(&w["blows"]), 1e-9);
    if noisy {
        assert_eq!(
            tv.analog.x.len() as f64,
            number(&w["analog"]["n"]),
            "{what}: analog points"
        );
        assert_eq!(tv.samples.x.len() as f64, number(&w["samples"]["n"]), "{what}: samples");
    } else {
        thin(&format!("{what}: analog"), &tv.analog, &w["analog"], MOTION);
        thin(&format!("{what}: samples"), &tv.samples, &w["samples"], MOTION);
        thin(&format!("{what}: upper"), &tv.upper, &w["upper"], MOTION);
        thin(&format!("{what}: lower"), &tv.lower, &w["lower"], MOTION);
        close(&format!("{what}: peak"), &[tv.peak], &[number(&w["peak"])], MOTION);
    }

    let (sv, w) = (spectrum_view(run, st), &want["spectrum"]);
    whole(&format!("{what}: tones"), &sv.tones, &w["tones"], 1e-7);
    thin(&format!("{what}: truth"), &sv.truth, &w["truth"], 1e-7);
    whole(&format!("{what}: noise"), &sv.noise, &w["noise"], 1e-9);
    match sv.band {
        None => assert!(w["band"].is_null(), "{what}: band"),
        Some((a, b)) => close(&format!("{what}: band"), &[a, b], &flat(&w["band"]), 1e-9),
    }
    close(
        &format!("{what}: nyquist"),
        &[sv.nyquist],
        &[number(&w["nyquist"])],
        1e-9,
    );
    assert_eq!(sv.label, w["label"].as_str().unwrap(), "{what}: spectrum's label");
    assert_eq!(sv.units, w["units"].as_str().unwrap(), "{what}: spectrum's units");
    if noisy {
        assert_eq!(sv.spectrum.x.len() as f64, number(&w["spectrum"]["n"]), "{what}: lines");
    } else {
        thin(&format!("{what}: spectrum"), &sv.spectrum, &w["spectrum"], 1e-6);
        assert_eq!(sv.note, w["note"].as_str().unwrap(), "{what}: spectrum's note");
        let range = flat(&w["y_range"]);
        assert!(
            (sv.y_range.1 - range[1]).abs() < 1e-6,
            "{what}: y range's top {:?} {range:?}",
            sv.y_range
        );
        // the bottom is the weakest line's, or 10⁻⁷ of the top: a line at round-off reads its own way
        assert!(
            (sv.y_range.0 - range[0]).abs() < 0.05,
            "{what}: y range's bottom {:?} {range:?}",
            sv.y_range
        );
    }

    if !noisy {
        let (fb, w) = (free_body(run, None), &want["free_body"]);
        let arrows = w["arrows"].as_array().unwrap();
        // beside the largest force, or the drive's size (the fixture writes what's under 1e-9 of it as 0)
        let largest = arrows
            .iter()
            .fold(number(&w["net"]).abs(), |m, a| m.max(number(&a[1]).abs()))
            .max(st.force1)
            .max(st.force2)
            .max(st.random);
        assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
        for (a, want) in fb.arrows.iter().zip(arrows) {
            assert_eq!(a.name, want[0].as_str().unwrap(), "{what}: an arrow");
            assert_eq!(a.role, want[2].as_str().unwrap(), "{what}: its role");
            assert_eq!(a.symbol, want[3].as_str().unwrap(), "{what}: its symbol");
            let v = number(&want[1]);
            assert!(
                (a.value - v).abs() <= MOTION * largest,
                "{what}: {} {}, the Python's {v}",
                a.name,
                a.value
            );
            if v.abs() > 1e-6 * largest {
                assert_eq!(a.label, want[4].as_str().unwrap(), "{what}: {}'s label", a.name);
            }
        }
        assert!(
            (fb.net.value - number(&w["net"])).abs() <= MOTION * largest,
            "{what}: net"
        );
        close(
            &format!("{what}: arrows' scale"),
            &[fb.scale],
            &[number(&w["scale"])],
            MOTION,
        );
    }

    assert_eq!(readout(run, st), want["readout"].as_str().unwrap(), "{what}: readout");

    let (gv, w) = (spectrogram_view(run, st), &want["spectrogram"]);
    let shape = [gv.image.len(), gv.image.first().map_or(0, Vec::len)];
    assert_eq!(
        shape.map(|s| s as f64).to_vec(),
        flat(&w["shape"]),
        "{what}: spectrogram's shape"
    );
    assert_eq!(gv.note, w["note"].as_str().unwrap(), "{what}: spectrogram's note");
    close(
        &format!("{what}: nyquist"),
        &[gv.nyquist],
        &[number(&w["nyquist"])],
        1e-9,
    );
    close(
        &format!("{what}: rect"),
        &[gv.rect.0, gv.rect.1, gv.rect.2, gv.rect.3],
        &flat(&w["rect"]),
        1e-9,
    );
    if !noisy && !gv.image.is_empty() {
        let (kr, kc) = ((shape[0] / 30).max(1), (shape[1] / 10).max(1));
        let got: Vec<f64> = gv
            .image
            .iter()
            .step_by(kr)
            .flat_map(|row| row.iter().step_by(kc).copied())
            .collect();
        let want = flat(&w["image"]);
        assert_eq!(got.len(), want.len(), "{what}: spectrogram's points");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-4, "{what}: spectrogram [{i}] {g}, the Python's {w}");
        }
    }
}

#[test]
fn every_state_shows_as_the_pythons() {
    let f = fixture();
    let frame = number(&f["frame"]);
    let (early, most) = (number(&f["early"]) as usize, number(&f["most"]) as usize);
    for (name, case) in f["cases"].as_object().unwrap() {
        let st = state(&case["inputs"]["state"]);
        let hits: Vec<usize> = flat(&case["inputs"]["hits"]).iter().map(|h| *h as usize).collect();
        let out = &case["outputs"];
        let noisy = out["noisy"].as_bool().unwrap();
        assert_eq!(info(&st), out["info"].as_str().unwrap(), "{name}: info");
        assert_eq!(
            acquisition_note(&st),
            out["acquisition_note"].as_str().unwrap(),
            "{name}: note"
        );
        close(
            &format!("{name}: natural_hz"),
            &[natural_hz(&st, false), natural_hz(&st, true)],
            &flat(&out["natural_hz"]),
            1e-9,
        );
        close(&format!("{name}: zeta"), &[zeta(&st)], &[number(&out["zeta"])], 1e-9);

        let wv = windows_view(&st);
        assert_eq!(wv.current as f64, number(&out["windows"]["current"]), "{name}: window");
        assert_eq!(
            wv.note,
            out["windows"]["note"].as_str().unwrap(),
            "{name}: window's note"
        );
        for (i, (c, w)) in wv
            .shapes
            .iter()
            .zip(out["windows"]["shapes"].as_array().unwrap())
            .enumerate()
        {
            thin(&format!("{name}: window {i}"), c, w, 1e-9);
        }
        assert_eq!(wv.kernels.len(), 3, "{name}: kernels");

        let (sn, w) = (sensor_view(&st), &out["sensor"]);
        thin(
            &format!("{name}: accelerometer"),
            &sn.accelerometer,
            &w["accelerometer"],
            1e-9,
        );
        thin(
            &format!("{name}: seismometer"),
            &sn.seismometer,
            &w["seismometer"],
            1e-9,
        );
        thin(&format!("{name}: lag"), &sn.lag, &w["lag"], 1e-9);
        whole(&format!("{name}: sensor's tones"), &sn.tones, &w["tones"], 1e-9);
        assert_eq!(sn.note, w["note"].as_str().unwrap(), "{name}: sensor's note");

        let mut run = live(&st);
        views(&format!("{name} at rest"), &run, &st, &out["at rest"], noisy);
        let mut ran = 0;
        while ran < early {
            if hits.contains(&ran) {
                run.hit();
            }
            run.advance(frame);
            ran += 1;
        }
        views(&format!("{name} early"), &run, &st, &out["early"], noisy);
        while ran < most && run.history.len() < 2 {
            if hits.contains(&ran) {
                run.hit();
            }
            run.advance(frame);
            ran += 1;
        }
        assert_eq!(ran as f64, number(&out["frames"]), "{name}: frames");
        views(&format!("{name} late"), &run, &st, &out["late"], noisy);
        if let Some(moved) = out.get("configured") {
            let st = state(&moved["state"]);
            configure(&mut run, &st);
            for _ in 0..40 {
                run.advance(frame);
            }
            views(&format!("{name} configured"), &run, &st, moved, noisy);
        }
    }
}

#[test]
fn a_windows_properties_are_kept_once_worked_out() {
    let a = view::props(Window::FlatTop, 2048);
    let b = view::props(Window::FlatTop, 2048);
    assert_eq!(a, b);
    assert!(
        (view::enbw(Window::Hann, 1024) - 1.5).abs() < 1e-9,
        "Hann's ENBW is 1.5 lines"
    );
}
