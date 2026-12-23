//! Forcing an oscillator's views against the Python's (`tests/golden/forcing_views.json`; `tests/golden.py` says
//! what it holds): each state's info, wave frequency, Pulse spectrum from made-up peaks and Harmonics tab from
//! made-up harmonics; and live runs as the page makes them, at each checkpoint the drive note, the Convolution tab,
//! the Harmonics tab and the Pulse spectrum from the peaks landed.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::forcing_trials::{ForcingTrial, Start};
use vib_models::forcing_views::{
    ConvView, HarmonicsView, PulseView, conv_view, drive_note, harmonics_view, info, pulse_view, stems,
};
use vib_models::live_forcing::{CAPACITY, Harmonics, LiveForcing, PulsePeak, convolution, harmonics, pulse_peak};
use vib_models::periodic::Wave;
use vib_models::plot::Curve;
use vib_models::transient::PulseKind;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "forcing_views.json",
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

fn curve(found: &Curve, want: &Value, what: &str) {
    close(&found.x, &flat(&want["x"]), &format!("{what} x"));
    close(&found.y, &flat(&want["y"]), &format!("{what} y"));
}

fn text(found: &str, want: &Value, what: &str) {
    assert_eq!(found, want.as_str().unwrap(), "{what}");
}

fn state(v: &Value) -> ForcingTrial {
    ForcingTrial {
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        kind: PulseKind::from_name(v["kind"].as_str().unwrap()).unwrap(),
        amplitude: number(&v["amplitude"]),
        duration: number(&v["duration"]),
        wave: Wave::from_name(v["wave"].as_str().unwrap()).unwrap(),
        wave_amplitude: number(&v["wave_amplitude"]),
        freq_hz: number(&v["freq_hz"]),
        duty: number(&v["duty"]),
        harmonics: v["harmonics"].as_u64().unwrap() as usize,
        tune: v["tune"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        theory: v["theory"].as_bool().unwrap(),
        start: match v["start"].as_u64() {
            None => None,
            Some(0) => Some(Start::Apply),
            Some(_) => Some(Start::Wave),
        },
        ..ForcingTrial::default()
    }
}

fn same_pulse(found: &PulseView, want: &Value, what: &str) {
    for (k, c) in &found.points {
        curve(c, &want["points"][k.name()], &format!("{what} {}", k.name()));
    }
    let lines = want["theory"].as_object().unwrap();
    assert_eq!(found.theory.len(), lines.len(), "{what}: theory");
    for (k, c) in &found.theory {
        curve(c, &want["theory"][k.name()], &format!("{what} theory {}", k.name()));
    }
    text(&found.note, &want["note"], &format!("{what} note"));
}

fn same_harmonics(found: &HarmonicsView, want: &Value, what: &str) {
    for (name, c) in [
        ("force", &found.force),
        ("response", &found.response),
        ("force_series", &found.force_series),
        ("response_series", &found.response_series),
        ("receptance", &found.receptance),
    ] {
        curve(c, &want[name], &format!("{what} {name}"));
    }
    close(
        &[found.natural_hz],
        &[number(&want["natural_hz"])],
        &format!("{what} f_n"),
    );
    text(&found.note, &want["note"], &format!("{what} note"));
}

fn same_conv(found: &ConvView, want: &Value, what: &str) {
    for (name, c) in [
        ("force", &found.force),
        ("h", &found.h),
        ("product", &found.product),
        ("hits", &found.hits),
    ] {
        curve(c, &want[name], &format!("{what} {name}"));
    }
    close(&[found.at], &[number(&want["at"])], &format!("{what} at"));
    text(&found.note, &want["note"], &format!("{what} note"));
}

/// The Python's made-up peaks and harmonics (`forcing_views` in `tests/golden.py`).
fn made_up_peaks(zeta: f64) -> Vec<PulsePeak> {
    let p = |kind, ratio, peak, zeta| PulsePeak {
        kind,
        ratio,
        peak,
        zeta,
    };
    vec![
        p(PulseKind::Rectangle, 0.3, 1.6, zeta),
        p(PulseKind::HalfSine, 0.8, 1.65, zeta),
        p(PulseKind::Ramp, 2.75, 1.06, zeta),
        p(PulseKind::Rectangle, 0.5, 1.9, zeta + 0.1),
        p(PulseKind::Rectangle, 1.2, 1.85, zeta),
    ]
}

fn made_up_harmonics(s: &ForcingTrial, steady: bool) -> Harmonics {
    let wave = s.forcing();
    let force = wave
        .coefficients(s.harmonics)
        .iter()
        .map(|c| c * c64::new(1.0, 0.01))
        .collect();
    let response = (0..=s.harmonics)
        .map(|j| c64::from_polar(0.002 / (1.0 + j as f64), -0.3 * j as f64))
        .collect();
    Harmonics {
        freq_hz: wave.freq_hz,
        force,
        response,
        steady,
    }
}

#[test]
fn each_states_views_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let s = state(&case["inputs"]["state"]);
        let out = &case["outputs"];
        let osc = s.oscillator();
        let wave = s.forcing();
        let w = |k: &str| format!("{name}: {k}");
        text(&info(&osc), &out["info"], &w("info"));
        close(&[s.wave_hz()], &[number(&out["wave_hz"])], &w("wave_hz"));
        let peaks = made_up_peaks(osc.zeta());
        let pv = out["pulse_view"].as_array().unwrap();
        same_pulse(&pulse_view(&peaks, osc.zeta(), false), &pv[0], &w("pulse_view 0"));
        same_pulse(&pulse_view(&peaks, osc.zeta(), true), &pv[1], &w("pulse_view 1"));
        same_pulse(&pulse_view(&[], osc.zeta(), true), &pv[2], &w("pulse_view 2"));
        let (unsteady, steady) = (made_up_harmonics(&s, false), made_up_harmonics(&s, true));
        let hv = out["harmonics_view"].as_array().unwrap();
        for (i, (h, theory)) in [
            (None, false),
            (None, true),
            (Some(&unsteady), true),
            (Some(&steady), false),
            (Some(&steady), true),
        ]
        .into_iter()
        .enumerate()
        {
            same_harmonics(
                &harmonics_view(h, &osc, &wave, s.harmonics, theory),
                &hv[i],
                &w(&format!("harmonics_view {i}")),
            );
        }
        same_conv(&conv_view(None, &osc), &out["conv_view"], &w("conv_view"));
    }
    assert_eq!(seen, 11);
}

#[test]
fn the_live_views_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let mut s = state(&case["inputs"]["state"]);
        let mut live = LiveForcing::new(s.oscillator(), CAPACITY);
        let mut pending = Vec::new();
        let mut landed: Vec<PulsePeak> = Vec::new();
        match s.start {
            Some(Start::Apply) => pending.push(live.apply(s.pulse())),
            Some(Start::Wave) => live.set_wave(Some(s.forcing())),
            None => {}
        }
        let checkpoints = case["outputs"]["checkpoints"].as_array().unwrap();
        let mut at = 0;
        for step in case["inputs"]["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                    pending.retain(|&i| match pulse_peak(&live, &live.pushes[i]) {
                        Some(peak) => {
                            landed.push(peak);
                            false
                        }
                        None => true,
                    });
                }
                let want = &checkpoints[at];
                let w = |k: &str| format!("{name}, checkpoint {at}: {k}");
                close(&[live.t], &[number(&want["t"])], &w("t"));
                text(&drive_note(&live), &want["drive_note"], &w("drive_note"));
                let osc = live.osc;
                same_conv(
                    &conv_view(convolution(&live, None).as_ref(), &osc),
                    &want["conv_view"],
                    &w("conv"),
                );
                same_harmonics(
                    &harmonics_view(
                        harmonics(&live, s.harmonics).as_ref(),
                        &osc,
                        &s.forcing(),
                        s.harmonics,
                        true,
                    ),
                    &want["harmonics_view"],
                    &w("harmonics"),
                );
                same_pulse(&pulse_view(&landed, osc.zeta(), true), &want["pulse_view"], &w("pulse"));
                at += 1;
                continue;
            }
            match step[0].as_str().unwrap() {
                "apply" => pending.push(live.apply(s.pulse())),
                "release" => live.release(),
                "hold" => live.hold(number(&step[1])),
                "set" => {
                    for (k, v) in step[1].as_object().unwrap() {
                        match k.as_str() {
                            "stiffness" => s.stiffness = number(v),
                            other => panic!("no field {other}"),
                        }
                    }
                    live.set_params(s.oscillator());
                }
                other => panic!("no step {other}"),
            }
        }
        assert_eq!(at, checkpoints.len(), "{name}: checkpoints");
    }
    assert_eq!(seen, 6);
}

#[test]
fn stems_rise_from_the_floor() {
    let (x, y) = stems(&[1.0, 2.0], &[0.5, -0.25], 0.0);
    assert_eq!(x, vec![1.0, 1.0, 2.0, 2.0]);
    assert_eq!(y, vec![0.0, 0.5, 0.0, -0.25]);
}
