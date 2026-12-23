//! Signals & spectra's core against the Python's numbers (`tests/golden/signals.json`; `tests/golden.py` says what
//! it holds): the windows, their properties and spectra about a line, where tones fold, the samples blocks take,
//! records' averaged spectra and the lines tones read on, a seismic sensor's readings and usable band, mass loading
//! and the anti-alias filter.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::signals::{
    FILTER_POLES, FILTER_RATIO, WINDOWS, Window, anti_alias, apparent, base_excited, blocks_needed, kernel,
    mass_loaded, nearest_line_reading, spectrum, usable_band, window, window_props,
};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "signals.json",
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
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want` (the fixture keeps 10 significant digits).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else if w.is_finite() {
            assert!(
                (g - w).abs() <= rtol * scale.max(1e-300),
                "{what}[{i}]: {g}, the Python's {w}"
            );
        } else {
            assert_eq!(g, w, "{what}[{i}]");
        }
    }
}

fn named(name: &str) -> Window {
    Window::from_name(name).unwrap_or_else(|| panic!("a window: {name}"))
}

#[test]
fn the_windows_and_their_properties() {
    let f = fixture();
    for w in WINDOWS {
        for (n, want) in f["windows"][w.name()].as_object().unwrap() {
            close(
                &format!("{} {n}", w.name()),
                &window(w, n.parse().unwrap()),
                &flat(want),
                RTOL,
            );
        }
        for (n, want) in f["props"][w.name()].as_object().unwrap() {
            let p = window_props(w, n.parse().unwrap());
            let what = format!("{} props {n}", w.name());
            let got = [p.coherent_gain, p.enbw, p.scalloping_db, p.main_lobe];
            let keys = ["coherent_gain", "enbw", "scalloping_db", "main_lobe"];
            for (g, k) in got.iter().zip(keys) {
                close(&format!("{what} {k}"), &[*g], &[number(&want[k])], RTOL);
            }
            // the highest sidelobe is a maximum over a padded spectrum: its level to a hundredth of a dB
            let side = number(&want["sidelobe_db"]);
            assert!(
                (p.sidelobe_db - side).abs() < 1e-6,
                "{what}: sidelobe {}, the Python's {side}",
                p.sidelobe_db
            );
        }
        let (bins, level) = kernel(w, 12.0, 256, 64);
        close(
            &format!("{} kernel bins", w.name()),
            &bins,
            &flat(&f["kernels"][w.name()]["bins"]),
            RTOL,
        );
        // the floor (−240 dB) is round-off's: compare the levels above −200 dB
        let want = flat(&f["kernels"][w.name()]["level"]);
        for (i, (g, w)) in level.iter().zip(&want).enumerate() {
            if *w > -200.0 {
                assert!((g - w).abs() < 1e-6, "kernel level [{i}]: {g}, the Python's {w}");
            }
        }
    }
}

#[test]
fn folding_and_blocks() {
    let f = fixture();
    for c in f["apparent"].as_array().unwrap() {
        let c = flat(c);
        close("apparent", &[apparent(c[0], c[1])], &[c[2]], RTOL);
    }
    for c in f["blocks_needed"].as_array().unwrap() {
        let c = flat(c);
        assert_eq!(
            blocks_needed(c[0] as usize, c[1] as usize, c[2]) as f64,
            c[3],
            "blocks_needed {c:?}"
        );
    }
}

#[test]
fn the_averaged_spectra_and_the_lines_tones_read_on() {
    let f = fixture();
    for case in f["spectra"].as_array().unwrap() {
        let x = flat(&f["records"][case["record"].as_str().unwrap()]);
        let (fs, block) = (number(&case["fs"]), case["block"].as_u64().unwrap() as usize);
        let what = format!("{} at {block} ({})", case["record"], case["window"]);
        let spec = spectrum(
            &x,
            fs,
            block,
            named(case["window"].as_str().unwrap()),
            number(&case["overlap"]),
        )
        .expect("a block");
        assert_eq!(spec.blocks as f64, number(&case["blocks"]), "{what}: blocks");
        close(&format!("{what}: df"), &[spec.df], &[number(&case["df"])], RTOL);
        close(&format!("{what}: freqs"), &spec.freqs, &flat(&case["freqs"]), RTOL);
        // the record is kept to 10 digits: the spectra are its to about that of their largest line
        close(
            &format!("{what}: amplitude"),
            &spec.amplitude,
            &flat(&case["amplitude"]),
            1e-8,
        );
        close(&format!("{what}: psd"), &spec.psd, &flat(&case["psd"]), 1e-8);
        for r in case["reads"].as_array().unwrap() {
            let r = flat(r);
            let (at, reads) = nearest_line_reading(&spec, apparent(r[0], fs));
            close(&format!("{what}: {} Hz's line", r[0]), &[at], &[r[1]], RTOL);
            let top = spec.amplitude.iter().fold(0.0f64, |m, v| m.max(*v));
            assert!(
                (reads - r[2]).abs() <= 1e-8 * top,
                "{what}: {} Hz reads {reads}, the Python's {}",
                r[0],
                r[2]
            );
        }
    }
    assert!(
        spectrum(&[0.0; 10], 100.0, 16, Window::Hann, 0.0).is_none(),
        "shorter than a block"
    );
}

#[test]
fn transducers_and_the_filter() {
    let f = fixture();
    for (z, want) in f["base_excited"].as_object().unwrap() {
        let zeta: f64 = z.parse().unwrap();
        let rs = flat(&want["r"]);
        let got: Vec<(f64, f64, f64)> = rs.iter().map(|&r| base_excited(r, zeta)).collect();
        close(
            &format!("ζ {z}: acc"),
            &got.iter().map(|g| g.0).collect::<Vec<_>>(),
            &flat(&want["acc"]),
            RTOL,
        );
        close(
            &format!("ζ {z}: seis"),
            &got.iter().map(|g| g.1).collect::<Vec<_>>(),
            &flat(&want["seis"]),
            RTOL,
        );
        close(
            &format!("ζ {z}: lag"),
            &got.iter().map(|g| g.2).collect::<Vec<_>>(),
            &flat(&want["lag"]),
            RTOL,
        );
    }
    for c in f["usable_band"].as_array().unwrap() {
        let c = c.as_array().unwrap();
        let (zeta, tol, acc) = (number(&c[0]), number(&c[1]), c[2].as_bool().unwrap());
        close(
            &format!("usable band ζ {zeta} ± {tol} {acc}"),
            &[usable_band(zeta, tol, acc)],
            &[number(&c[3])],
            RTOL,
        );
    }
    for c in f["mass_loaded"].as_array().unwrap() {
        let c = flat(c);
        close("mass_loaded", &[mass_loaded(c[0], c[1], c[2])], &[c[3]], RTOL);
    }
    for (fs, want) in f["anti_alias"].as_object().unwrap() {
        let (a, b, c) = anti_alias(fs.parse().unwrap(), FILTER_POLES, FILTER_RATIO);
        close(&format!("{fs} Hz filter A"), &a.data, &flat(&want["A"]), RTOL);
        close(&format!("{fs} Hz filter b"), &b, &flat(&want["b"]), RTOL);
        close(&format!("{fs} Hz filter c"), &c, &flat(&want["c"]), RTOL);
    }
}
