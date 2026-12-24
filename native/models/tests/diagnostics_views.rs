//! Machinery diagnostics' views against the Python's (`tests/golden/diagnostics_views.json`; `tests/golden.py`'s
//! `diagnostics_views`): each trial started as the page starts it, its casing's draws replayed, every panel read
//! after `DIAG_FRAMES` frames.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::diagnostics::{BearingFault, Draws, GearFault};
use vib_models::diagnostics_trials::{DiagnosticsTrial, RAMP, TRIP};
use vib_models::diagnostics_views::{MapImage, STRIP_S, body, gear_bearing, readout, run_up, shaft, strip};
use vib_models::live_machine::{LiveMachine, ShaftFault};

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "diagnostics_views.json",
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
        Value::Null => Vec::new(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want`, NaN for NaN.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn every<T: Copy>(v: &[T], k: usize) -> Vec<T> {
    v.iter().step_by(k).copied().collect()
}

/// `tests/golden.py`'s `_Replay`.
#[derive(Default)]
struct Replay {
    u: u64,
    n: u64,
}

impl Draws for Replay {
    fn uniform(&mut self) -> f64 {
        self.u += 1;
        (self.u as f64 * 0.6180339887498949) % 1.0
    }
    fn normal(&mut self) -> f64 {
        self.n += 1;
        2f64.sqrt() * (1.3 * self.n as f64 + 0.4).sin()
    }
}

fn trial(v: &Value) -> DiagnosticsTrial {
    let f = |k: &str| number(&v[k]);
    let s = |k: &str| v[k].as_str().unwrap().to_string();
    DiagnosticsTrial {
        name: s("name"),
        note: s("note"),
        rpm: f("rpm"),
        teeth: f("teeth") as u32,
        gear: match v["gear"].as_str().unwrap() {
            "NONE" => GearFault::None,
            "ECCENTRIC" => GearFault::Eccentric,
            _ => GearFault::Crack,
        },
        bearing: match v["bearing"].as_str().unwrap() {
            "NONE" => BearingFault::None,
            "OUTER" => BearingFault::Outer,
            "INNER" => BearingFault::Inner,
            _ => BearingFault::Ball,
        },
        shaft: match v["shaft"].as_str().unwrap() {
            "NONE" => ShaftFault::None,
            "CRACK" => ShaftFault::Crack,
            "RUB" => ShaftFault::Rub,
            _ => ShaftFault::Morton,
        },
        noise: f("noise"),
        run_to: f("run_to"),
        run_s: f("run_s"),
        run: v["run"].as_bool().unwrap(),
        low: f("low"),
        high: f("high"),
        resonance: f("resonance"),
        mode: f("mode"),
        tab: f("tab") as usize,
        view: f("view") as usize,
        playback: f("playback") as usize,
    }
}

fn map(what: &str, got: &Option<MapImage>, want: &Value) {
    match (got, want) {
        (None, Value::Null) => {}
        (Some(m), w) if !w.is_null() => {
            close(&format!("{what}'s speeds"), &[m.rpm.0, m.rpm.1], &flat(&w["rpm"]), 1e-9);
            close(
                &format!("{what}'s axis"),
                &[m.axis.0, m.axis.1],
                &flat(&w["axis"]),
                1e-9,
            );
            let db: Vec<f64> = m.db.iter().step_by(4).flat_map(|row| every(row, 8)).collect();
            close(what, &db, &flat(&w["db"]), 1e-6);
        }
        _ => panic!("{what}: drawn on one side only"),
    }
}

#[test]
fn every_trials_panels_are_the_pythons() {
    let g = fixture();
    for (name, case) in g["cases"].as_object().unwrap() {
        let t = trial(&case["inputs"]["trial"]);
        let mut m = LiveMachine::new(t.shaft, t.casing(), 0.0).unwrap();
        m.live.trip = Some(TRIP);
        m.set_ramp(RAMP);
        m.start(None, t.rpm).unwrap();
        m.set_draws(Box::new(Replay::default()));
        if t.run {
            m.queue_run_up(t.run_to, t.run_s);
        }
        for _ in 0..number(&case["inputs"]["frames"]) as usize {
            m.advance(1.0 / 60.0).unwrap();
        }
        let out = &case["outputs"];
        let at = |what: &str| format!("{name}: {what}");
        close(&at("t"), &[m.t()], &[number(&out["t"])], 1e-9);
        for (key, view) in [("body", body(&m, None)), ("body then", body(&m, Some(m.t() - 0.1)))] {
            let w = &out[key];
            let got = [
                view.pinion,
                view.wheel,
                view.cage,
                view.flash,
                view.knock,
                view.acceleration,
                view.whirl.0,
                view.whirl.1,
                view.crack_open,
                view.hot,
            ];
            close(&at(key), &got, &flat(&w["numbers"]), 1e-7);
            close(
                &at(&format!("{key}'s defect")),
                &view.defect.into_iter().collect::<Vec<_>>(),
                &flat(&w["defect"]),
                1e-9,
            );
            let counts = [view.teeth, view.wheel_teeth, view.balls].map(f64::from);
            close(&at(&format!("{key}'s counts")), &counts, &flat(&w["counts"]), 0.0);
        }
        let st = strip(&m, STRIP_S);
        let want = flat(&out["strip"]);
        assert_eq!(st.t.len(), want[0] as usize, "{name}: the strip");
        close(&at("the strip"), &every(&st.x, 20), &want[1..], 1e-7);
        let ru = run_up(&m);
        let w = &out["run_up"];
        map(&at("the frequency map"), &ru.frequency, &w["frequency"]);
        map(&at("the order map"), &ru.order, &w["order"]);
        let tracks: Vec<f64> = [ru.rpm.clone(), ru.one.clone(), ru.two.clone()].concat();
        close(&at("the tracks"), &tracks, &flat(&w["tracks"]), 1e-7);
        let steady: Vec<f64> = [
            every(&ru.steady_rpm, 10),
            every(&ru.steady_one, 10),
            every(&ru.steady_two, 10),
        ]
        .concat();
        close(&at("the steady curves"), &steady, &flat(&w["steady"]), 1e-9);
        close(&at("the mode"), &[ru.mode_hz], &flat(&w["mode_hz"]), 0.0);
        assert_eq!(ru.note, w["note"].as_str().unwrap(), "{name}: the run-up's note");
        for view in 0..3 {
            let gv = gear_bearing(&m, t.band(), view);
            let w = &out["gear"][view.to_string()];
            let at = |what: &str| format!("{name}, view {view}: {what}");
            assert_eq!(gv.ready, w["ready"].as_bool().unwrap(), "{}", at("ready"));
            let f = flat(&w["freqs"]);
            assert_eq!(gv.freqs.len(), f[0] as usize, "{}", at("the lines"));
            close(&at("the first line"), &gv.freqs[..gv.freqs.len().min(1)], &f[1..], 1e-9);
            close(
                &at("the spectrum"),
                &every(&gv.amplitude, 5),
                &flat(&w["amplitude"]),
                1e-7,
            );
            close(&at("the mesh"), &gv.mesh, &flat(&w["mesh"]), 1e-9);
            close(
                &at("the sidebands"),
                &[gv.side_f.clone(), gv.side_a.clone()].concat(),
                &flat(&w["side"]),
                1e-7,
            );
            let c = flat(&w["cepstrum"]);
            assert_eq!(gv.quefrency.len(), c[0] as usize, "{}", at("the quefrencies"));
            close(&at("the cepstrum"), &every(&gv.cepstrum, 5), &c[1..], 1e-6);
            close(&at("the rahmonics"), &gv.rahmonics, &flat(&w["rahmonics"]), 1e-9);
            close(
                &at("the mesh's period"),
                &[gv.mesh_period],
                &flat(&w["mesh_period"]),
                1e-9,
            );
            let env = [every(&gv.env_f, 3), every(&gv.env_a, 3)].concat();
            close(&at("the envelope"), &env, &flat(&w["env"]), 1e-7);
            let lines = [gv.defect_lines.clone(), gv.env_side_f.clone(), gv.env_side_a.clone()].concat();
            close(&at("the defect's lines"), &lines, &flat(&w["lines"]), 1e-7);
            close(&at("the kurtosis"), &[gv.kurtosis], &flat(&w["kurtosis"]), 1e-7);
            assert_eq!(gv.note, w["note"].as_str().unwrap(), "{}", at("the note"));
        }
        let sh = shaft(&m);
        let w = &out["shaft"];
        close(
            &at("the orbit"),
            &[every(&sh.orbit_x, 5), every(&sh.orbit_y, 5)].concat(),
            &flat(&w["orbit"]),
            1e-6,
        );
        close(
            &at("the trend"),
            &[sh.trend_re.clone(), sh.trend_im.clone()].concat(),
            &flat(&w["trend"]),
            1e-6,
        );
        let orders = [
            sh.rpm.clone(),
            sh.orders[0].clone(),
            sh.orders[1].clone(),
            sh.orders[2].clone(),
        ]
        .concat();
        close(&at("the orders"), &orders, &flat(&w["orders"]), 1e-6);
        assert_eq!(sh.note, w["note"].as_str().unwrap(), "{name}: the shaft's note");
        assert_eq!(readout(&m), out["readout"].as_str().unwrap(), "{name}: the readout");
    }
}
