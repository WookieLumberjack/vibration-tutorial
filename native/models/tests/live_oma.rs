//! Operational modal analysis's live run against the Python's (`tests/golden/live_oma.json`; `tests/golden.py`'s
//! `live_oma` says what it holds): with NumPy's draws replayed (the kth normal √2 sin(1.3 (k + o) + 0.4), o 0 for the
//! knots' stream and 1000 + 7919 marks for a record's noise), every script steps as the Python's: the clock through a
//! change of sample rate, the books, the record's ends, the spectra and the exact cross-spectra.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_oma::{Ambient, LiveOma, OmaDraws, OmaProcessing};
use vib_models::noise::Normal;
use vib_models::oma::Colour;

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_oma.json",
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

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// The Python's draws replayed (`tests/golden.py`'s `_KeyedReplay`).
struct Replay(f64);

impl Normal for Replay {
    fn normal(&mut self) -> f64 {
        self.0 += 1.0;
        2f64.sqrt() * (1.3 * self.0 + 0.4).sin()
    }
}

struct Replayed;

impl OmaDraws for Replayed {
    fn knots(&mut self, _seed: u64) -> Box<dyn Normal> {
        Box::new(Replay(0.0))
    }

    fn noise(&mut self, _seed: u64, marks: usize) -> Box<dyn Normal> {
        Box::new(Replay(1000.0 + 7919.0 * marks as f64))
    }
}

fn chain(v: &Value) -> ChainSystem {
    ChainSystem::new(
        flat(&v["masses"]),
        flat(&v["stiffness"]),
        flat(&v["damping"]),
        vec![0.0; flat(&v["masses"]).len()],
        1.0,
    )
    .unwrap()
}

fn ambient(v: &Value) -> Ambient {
    Ambient {
        at: v["at"].as_u64().map(|a| a as usize),
        colour: match v["colour"].as_str().unwrap() {
            "LOW_PASS" => Colour::LowPass,
            _ => Colour::White,
        },
        corner_hz: number(&v["corner_hz"]),
        level: number(&v["level"]),
        machine_hz: number(&v["machine_hz"]),
        machine_force: number(&v["machine_force"]),
        sensors: v["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_u64().unwrap() as usize)
            .collect(),
        duration: number(&v["duration"]),
    }
}

fn processing(v: &Value) -> OmaProcessing {
    OmaProcessing {
        block: v["block"].as_u64().unwrap() as usize,
        noise: number(&v["noise"]),
    }
}

fn check(name: &str, k: usize, live: &mut LiveOma, want: &Value) {
    let what = |s: &str| format!("{name}, checkpoint {k}: {s}");
    close(&what("t"), &[live.t], &[number(&want["t"])], RTOL);
    close(&what("fs"), &[live.fs], &[number(&want["fs"])], RTOL);
    close(&what("h"), &[live.h], &[number(&want["h"])], RTOL);
    assert_eq!(
        live.records as u64,
        want["records"].as_u64().unwrap(),
        "{}",
        what("records")
    );
    close(&what("edits"), &live.edits, &flat(&want["edits"]), RTOL);
    close(
        &what("changed at"),
        &[live.changed_at],
        &[number(&want["changed_at"])],
        RTOL,
    );
    close(
        &what("settling"),
        &[live.settling()],
        &[number(&want["settling"])],
        1e-6,
    );
    close(&what("filled"), &[live.filled()], &[number(&want["filled"])], RTOL);
    assert_eq!(
        live.y.len() as u64,
        want["samples"].as_u64().unwrap(),
        "{}",
        what("samples")
    );
    assert_eq!(
        live.wanted() as u64,
        want["wanted"].as_u64().unwrap(),
        "{}",
        what("wanted")
    );
    assert_eq!(
        live.blocks_wanted() as u64,
        want["blocks_wanted"].as_u64().unwrap(),
        "{}",
        what("blocks wanted")
    );
    let ends = |rows: &[Vec<f64>], tail: bool| -> Vec<f64> {
        let take = 4.min(rows.len());
        let part = if tail {
            &rows[rows.len() - take..]
        } else {
            &rows[..take]
        };
        part.iter().flatten().copied().collect()
    };
    close(
        &what("the record's head"),
        &ends(&live.y, false),
        &flat(&want["y_head"]),
        RTOL,
    );
    close(
        &what("the record's tail"),
        &ends(&live.y, true),
        &flat(&want["y_tail"]),
        RTOL,
    );
    close(
        &what("the noise's head"),
        &ends(&live.unit_noise, false),
        &flat(&want["noise_head"]),
        RTOL,
    );
    close(
        &what("the noise's tail"),
        &ends(&live.unit_noise, true),
        &flat(&want["noise_tail"]),
        RTOL,
    );
    close(
        &what("measured"),
        &ends(&live.measured(), true),
        &flat(&want["measured_tail"]),
        RTOL,
    );
    let cols = live.record.columns;
    let rows = live.record.y.len() / cols;
    close(
        &what("the trace's tail"),
        &live.record.y[(rows - 3) * cols..],
        &flat(&want["record_tail"]),
        RTOL,
    );
    close(&what("z"), &live.z, &flat(&want["z"]), RTOL);
    close(&what("accel"), &live.accel, &flat(&want["accel"]), RTOL);
    close(&what("forces"), &live.forces, &flat(&want["forces"]), RTOL);
    close(
        &what("lines across"),
        &live.lines_across(),
        &flat(&want["lines_across"]),
        RTOL,
    );
    let sp = live.spectra();
    match (&sp, want.get("blocks")) {
        (None, None) => {}
        (Some(sp), Some(blocks)) => {
            assert_eq!(sp.blocks as u64, blocks.as_u64().unwrap(), "{}", what("blocks"));
            let n = sp.n;
            let lines = sp.freqs.len();
            let diag: Vec<f64> = (0..lines)
                .flat_map(|l| (0..n).map(move |i| (l, i)))
                .map(|(l, i)| sp.at(l, i, i).re)
                .collect();
            close(&what("G's diagonal"), &diag, &flat(&want["G_diag"]), 1e-8);
            let g: Vec<f64> = (0..lines)
                .map(|l| sp.at(l, 0, n - 1).re)
                .chain((0..lines).map(|l| sp.at(l, 0, n - 1).im))
                .collect();
            close(&what("G₀ₙ"), &g, &flat(&want["G_01"]), 1e-8);
        }
        _ => panic!("{}: spectra on one side only", what("")),
    }
}

#[test]
fn every_script_runs_as_the_pythons() {
    let data = fixture();
    let frame = number(&data["frame"]);
    for (name, case) in data["cases"].as_object().unwrap() {
        let inputs = &case["inputs"];
        let mut live = LiveOma::with_draws(
            &chain(&inputs["chain"]),
            ambient(&inputs["ambient"]),
            processing(&inputs["processing"]),
            5,
            Box::new(Replayed),
        )
        .unwrap();
        let wants = case["outputs"]["checkpoints"].as_array().unwrap();
        let mut k = 0;
        for action in inputs["actions"].as_array().unwrap() {
            match action[0].as_str().unwrap() {
                "run" => {
                    let frames = (number(&action[1]) / frame).round() as usize;
                    for _ in 0..frames {
                        live.advance(frame, usize::MAX);
                    }
                    check(name, k, &mut live, &wants[k]);
                    k += 1;
                }
                "system" => live.set_system(&chain(&action[1])).unwrap(),
                "ambient" => live.set_ambient(&ambient(&action[1])).unwrap(),
                "processing" => live.set_processing(processing(&action[1])),
                _ => live.restart(),
            }
        }
        assert_eq!(k, wants.len(), "{name}: every checkpoint");
        let at = flat(&case["outputs"]["truth_at"]);
        for (g, want) in live.truth(&at).iter().zip(case["outputs"]["truth"].as_array().unwrap()) {
            let joint: Vec<f64> = g.iter().map(|v| v.re).chain(g.iter().map(|v| v.im)).collect();
            close(&format!("{name}: the exact cross-spectra"), &joint, &flat(want), 1e-9);
        }
    }
}

#[test]
fn the_own_draws_build_the_spectra_up() {
    let chain = ChainSystem::uniform(3, 1.0, 400.0, 2.0).unwrap();
    let ambient = Ambient {
        duration: 200.0,
        ..Ambient::default()
    };
    let mut live = LiveOma::new(
        &chain,
        ambient,
        OmaProcessing {
            block: 512,
            noise: 0.02,
        },
        1,
    )
    .unwrap();
    assert!(live.settling() > 0.0, "it waits for the chain to settle");
    while !live.done() {
        live.advance(10.0, usize::MAX);
    }
    let sp = live.spectra().expect("blocks in");
    assert_eq!(sp.blocks, live.blocks_wanted());
    // FDD's peaks land on the exact modes, within each one's half-power width
    let result = vib_models::oma::fdd(&sp);
    let peaks = vib_models::oma::pick_peaks(&result, (0.0, 0.4 * live.fs), 4);
    let df = sp.freqs[1];
    for m in &live.result.modes {
        let f = m.fn_hz();
        assert!(
            peaks
                .iter()
                .any(|&l| (sp.freqs[l] - f).abs() <= (2.0 * df).max(m.zeta_modal * f)),
            "a peak by the mode at {f} Hz: {peaks:?}"
        );
    }
}
