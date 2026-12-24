//! Machinery diagnostics' casing against the Python's numbers (`tests/golden/diagnostics.json`; `tests/golden.py`
//! says what it holds): the bearing's defect frequencies, the gear's modulation, the casing's filters and steady
//! 1X/2X, a record's spectra, envelope, cepstrum and kurtosis, a run-up's maps, the casing stepper's live runs (the
//! Python's draws replayed) and the decimator.

use std::f64::consts::TAU;
use std::path::PathBuf;

use serde_json::Value;
use vib_models::diagnostics::{
    BEARING_FAULTS, Bearing, BearingFault, Casing, CasingStepper, Decimator, Draws, FS, GEAR_FAULTS, GearFault, KNOCK,
    PER_REV, REVS, RUN_FS, RunRecord, amplitude_spectrum, band_pass, cepstrum, envelope, envelope_spectrum,
    frequency_map, gear_modulation, kurtosis, line_amplitude, mode_filter, order_map, order_track, resample_by_angle,
    ring_filter, sidebands,
};

use vib_models::live_machine::{LiveMachine, SHAFT_FAULTS, SIGNAL_S, ShaftFault};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "diagnostics.json",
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
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn gear(name: &str) -> GearFault {
    match name {
        "NONE" => GearFault::None,
        "ECCENTRIC" => GearFault::Eccentric,
        "CRACK" => GearFault::Crack,
        _ => panic!("gear fault {name}"),
    }
}

fn bearing_fault(name: &str) -> BearingFault {
    match name {
        "NONE" => BearingFault::None,
        "OUTER" => BearingFault::Outer,
        "INNER" => BearingFault::Inner,
        "BALL" => BearingFault::Ball,
        _ => panic!("bearing fault {name}"),
    }
}

fn casing(v: &Value) -> Casing {
    let f = |k: &str| number(&v[k]);
    let b = &v["bearing"];
    Casing {
        teeth: f("teeth") as u32,
        gear: gear(v["gear"].as_str().unwrap()),
        gear_severity: f("gear_severity"),
        bearing_fault: bearing_fault(v["bearing_fault"].as_str().unwrap()),
        impact: f("impact"),
        bearing: Bearing {
            balls: number(&b["balls"]) as u32,
            ball: number(&b["ball"]),
            pitch: number(&b["pitch"]),
            contact_deg: number(&b["contact_deg"]),
        },
        resonance: f("resonance"),
        zeta: f("zeta"),
        slip: f("slip"),
        noise: f("noise"),
        mode: f("mode"),
        mode_zeta: f("mode_zeta"),
        unbalance: f("unbalance"),
        misalignment: f("misalignment"),
    }
}

/// `tests/golden.py`'s `_Replay`: the kth uniform the fractional part of k φ⁻¹, the kth normal √2 sin(1.3 k + 0.4).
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

/// `tests/golden.py`'s `_diag_signal`.
fn signal(n: usize, fs: f64) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let t = k as f64 / fs;
            let mut x = (TAU * 1000.0 * t).cos() * (1.0 + 0.5 * (TAU * 30.0 * t).cos())
                + 0.3 * (TAU * 4100.0 * t + 0.2).sin()
                + 0.1 * (1.3 * k as f64 + 0.4).sin().powi(3);
            if k % 683 == 0 {
                x += 2.0;
            }
            x
        })
        .collect()
}

/// `tests/golden.py`'s `_diag_record`.
fn record() -> RunRecord {
    let n = (3.0 * RUN_FS).round() as usize;
    let t: Vec<f64> = (0..n).map(|k| k as f64 / RUN_FS).collect();
    let theta: Vec<f64> = t.iter().map(|t| TAU * (5.0 * t + 2.5 * t * t)).collect();
    let x = t
        .iter()
        .zip(&theta)
        .map(|(t, th)| (3.0 * th).cos() + 0.5 * (27.0 * th + 0.3).cos() + 0.2 * (TAU * 60.0 * t).sin())
        .collect();
    RunRecord {
        speed: t.iter().map(|t| 5.0 + 5.0 * t).collect(),
        t,
        x,
        theta,
        fs: RUN_FS,
    }
}

#[test]
fn the_bearing_and_the_casing_are_the_pythons() {
    let g = fixture();
    for deg in [0.0, 15.0] {
        let f = Bearing {
            contact_deg: deg,
            ..Bearing::default()
        }
        .frequencies(30.0);
        let want = &g["bearing"]["outputs"][format!("{deg:.1}")];
        close(
            &format!("frequencies at {deg}°"),
            &[f.ftf, f.bpfo, f.bpfi, f.bsf],
            &[
                number(&want["FTF"]),
                number(&want["BPFO"]),
                number(&want["BPFI"]),
                number(&want["BSF"]),
            ],
            RTOL,
        );
    }
    let c = &g["casing"];
    let thetas = flat(&c["inputs"]["thetas"]);
    let speeds = flat(&c["inputs"]["speeds"]);
    let out = &c["outputs"];
    for fault in GEAR_FAULTS {
        let name = match fault {
            GearFault::None => "NONE",
            GearFault::Eccentric => "ECCENTRIC",
            GearFault::Crack => "CRACK",
        };
        let m = Casing {
            gear: fault,
            ..Casing::default()
        };
        let (amp, phase): (Vec<f64>, Vec<f64>) = thetas.iter().map(|&t| gear_modulation(&m, t)).unzip();
        let got: Vec<f64> = amp.into_iter().chain(phase).collect();
        close(&format!("{name}'s modulation"), &got, &flat(&out["gear"][name]), RTOL);
    }
    for fault in BEARING_FAULTS {
        let name = match fault {
            BearingFault::None => "NONE",
            BearingFault::Outer => "OUTER",
            BearingFault::Inner => "INNER",
            BearingFault::Ball => "BALL",
        };
        let m = Casing {
            bearing_fault: fault,
            ..Casing::default()
        };
        close(
            &format!("{name}'s ratios"),
            &[m.defect_ratio(), m.modulation_ratio()],
            &flat(&out["ratios"][name]),
            RTOL,
        );
    }
    let m = Casing::default();
    for (order, want) in [1, 2].iter().zip(out["steady"].as_array().unwrap()) {
        let got: Vec<f64> = speeds.iter().map(|&s| m.steady(*order, s)).collect();
        close(&format!("the steady {order}X"), &got, &flat(want), RTOL);
    }
    close("the mesh", &m.mesh(29.95), &flat(&out["mesh"]), RTOL);
    let (b, a) = ring_filter(3000.0, 0.05, FS);
    let want = &out["ring"];
    close("the ring's b", &b, &flat(&want[0]), RTOL);
    close("the ring's a", &a, &flat(&want[1]), RTOL);
    let (b, a) = mode_filter(40.0, 0.03, FS);
    let want = &out["mode"];
    close("the mode's b", &b, &flat(&want[0]), 1e-8);
    close("the mode's a", &a, &flat(&want[1]), 1e-9);
}

#[test]
fn a_records_readings_are_the_pythons() {
    let g = fixture();
    let c = &g["signal"];
    let n = number(&c["inputs"]["n"]) as usize;
    let block = number(&c["inputs"]["block"]) as usize;
    let x = signal(n, FS);
    let out = &c["outputs"];
    let amp = amplitude_spectrum(&x, FS, block).unwrap();
    close("the amplitude spectrum", &amp.amplitude, &flat(&out["amplitude"]), RTOL);
    let band = (800.0, 1200.0);
    let e: Vec<f64> = envelope(&x, FS, band).into_iter().step_by(20).collect();
    close("the envelope", &e, &flat(&out["envelope"]), 1e-8);
    let es = envelope_spectrum(&x, FS, band, block).unwrap();
    close(
        "the envelope spectrum",
        &es.amplitude,
        &flat(&out["envelope spectrum"]),
        1e-8,
    );
    let (q, c) = cepstrum(&x, FS, block).unwrap();
    let got: Vec<f64> = std::iter::once(q[q.len() - 1]).chain(c).collect();
    let want = flat(&out["cepstrum"]);
    close("the last quefrency", &got[..1], &want[..1], RTOL);
    close("the cepstrum", &got[1..], &want[1..], 1e-8);
    close("the kurtosis", &[kurtosis(&x)], &[number(&out["kurtosis"])], RTOL);
    let bp: Vec<f64> = band_pass(&x, FS, (3000.0, 5000.0)).into_iter().step_by(20).collect();
    close("the band pass", &bp, &flat(&out["band pass"]), 1e-8);
    let lines: Vec<f64> = [1000.0, 1030.0, 4100.0, 2.5]
        .iter()
        .map(|&f| line_amplitude(&amp.freqs, &amp.amplitude, f))
        .collect();
    close("the lines", &lines, &flat(&out["lines"]), RTOL);
    let (_, side) = sidebands(&amp.freqs, &amp.amplitude, 1000.0, 30.0, 3);
    close("the sidebands", &side, &flat(&out["sidebands"]), RTOL);
}

#[test]
fn a_run_ups_maps_are_the_pythons() {
    let g = fixture();
    let out = &g["run-up"]["outputs"];
    let rec = record();
    let (angles, y) = resample_by_angle(&rec, PER_REV);
    let want = flat(&out["angles"]);
    assert_eq!(angles.len(), want[0] as usize, "the angles");
    close("the last angle", &angles[angles.len() - 1..], &want[1..], RTOL);
    let y: Vec<f64> = y.into_iter().step_by(4).collect();
    close("the record at the angles", &y, &flat(&out["resampled"]), 1e-8);
    let om = order_map(&rec, PER_REV, REVS);
    let fm = frequency_map(&rec, 512);
    for (name, m) in [("order map", &om), ("frequency map", &fm)] {
        let want = &out[name];
        close(&format!("the {name}'s speeds"), &m.speed, &flat(&want["speed"]), RTOL);
        close(&format!("the {name}'s axis"), &m.axis, &flat(&want["axis"]), RTOL);
        let got: Vec<f64> = m.amplitude.iter().flatten().copied().collect();
        close(&format!("the {name}"), &got, &flat(&want["amplitude"]), 1e-8);
    }
    for (order, want) in [3.0, 27.0].iter().zip(out["tracks"].as_array().unwrap()) {
        close(
            &format!("order {order}'s track"),
            &order_track(&om, *order),
            &flat(want),
            1e-8,
        );
    }
}

#[test]
fn the_casings_live_runs_are_the_pythons() {
    let g = fixture();
    const CHUNK: usize = 37;
    for name in [
        "outer race at 30 Hz",
        "inner race, eccentric pinion, ramping",
        "ball, cracked tooth, changed",
    ] {
        let c = &g[name];
        let inp = &c["inputs"];
        let (w0, alpha) = (number(&inp["w0"]), number(&inp["alpha"]));
        let mut st = CasingStepper::with_draws(casing(&inp["casing"]), FS, Box::new(Replay::default()));
        let (mut t_all, mut x, mut theta, mut speed, mut impacts) = (vec![], vec![], vec![], vec![], vec![]);
        let mut last = 0.0;
        for chunk in 0..number(&inp["chunks"]) as usize {
            if let Some(events) = inp["events"].get(chunk.to_string()) {
                for ev in events.as_array().unwrap() {
                    if ev.as_str() == Some("knock") {
                        st.knock(KNOCK);
                    } else {
                        st.set_casing(casing(ev), last);
                    }
                }
            }
            let t: Vec<f64> = (0..CHUNK).map(|k| (chunk * CHUNK + 1 + k) as f64 * 1e-3).collect();
            let phase: Vec<f64> = t.iter().map(|t| w0 * t + alpha * t * t / 2.0).collect();
            let omega: Vec<f64> = t.iter().map(|t| w0 + alpha * t).collect();
            let s = st.feed(&t, &phase, &omega);
            t_all.extend(s.t);
            x.extend(s.x);
            theta.extend(s.theta);
            speed.extend(s.speed);
            impacts.extend(s.impacts);
            last = phase[CHUNK - 1];
        }
        let out = &c["outputs"];
        assert_eq!(t_all.len(), number(&out["samples"]) as usize, "{name}: samples");
        close(
            &format!("{name}: the ends"),
            &[t_all[0], t_all[t_all.len() - 1]],
            &flat(&out["t_ends"]),
            RTOL,
        );
        close(&format!("{name}: the impacts"), &impacts, &flat(&out["impacts"]), RTOL);
        close(&format!("{name}: x"), &x, &flat(&out["x"]), 1e-8);
        let every = |v: &[f64]| v.iter().step_by(16).copied().collect::<Vec<_>>();
        close(&format!("{name}: θ"), &every(&theta), &flat(&out["theta"]), RTOL);
        close(
            &format!("{name}: the speed"),
            &every(&speed),
            &flat(&out["speed"]),
            RTOL,
        );
        close(
            &format!("{name}: the next impact"),
            &[st.next],
            &[number(&out["next"])],
            RTOL,
        );
    }
}

#[test]
fn the_decimator_is_the_pythons() {
    let g = fixture();
    let c = &g["decimator"];
    let x = signal(20480, FS);
    let mut dec = Decimator::default();
    let (mut keep, mut values, mut at) = (vec![], vec![], 0);
    for n in flat(&c["inputs"]["pieces"]) {
        let n = n as usize;
        let (k, v) = dec.feed(&x[at..at + n]);
        keep.extend(k.iter().map(|k| (k + at) as f64));
        values.extend(v);
        at += n;
    }
    close("the kept samples", &keep, &flat(&c["outputs"]["keep"]), 0.0);
    close("their values", &values, &flat(&c["outputs"]["values"]), 1e-8);
}

fn live_fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_machine.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn shaft_fault(name: &str) -> ShaftFault {
    *SHAFT_FAULTS
        .iter()
        .find(|f| format!("{f:?}").to_uppercase() == name)
        .unwrap_or_else(|| panic!("shaft fault {name}"))
}

/// A complex array as the fixture keeps it, {"re": [...], "im": [...]}, as (re, im) pairs.
fn complex(v: &Value) -> Vec<f64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .flat_map(|(r, i)| [r, i])
        .collect()
}

/// `tests/golden.py`'s `live_machine`: the machine run by each script, its casing's draws replayed, read as the
/// page reads it.
#[test]
fn the_live_machine_is_the_pythons() {
    let g = live_fixture();
    for (name, case) in g.as_object().unwrap() {
        let inp = &case["inputs"];
        let mut m = LiveMachine::new(
            shaft_fault(inp["fault"].as_str().unwrap()),
            casing(&inp["casing"]),
            number(&inp["rpm"]),
        )
        .unwrap();
        m.set_draws(Box::new(Replay::default()));
        for step in inp["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    m.advance(1.0 / 60.0).unwrap();
                }
                continue;
            }
            let s = step.as_array().unwrap();
            match s[0].as_str().unwrap() {
                "knock" => m.knock(),
                "casing" => m.set_casing(casing(&s[1])),
                "shaft" => m.set_shaft(shaft_fault(s[1].as_str().unwrap())).unwrap(),
                "run-up" => m.run_up(number(&s[1]), number(&s[2])),
                "queue" => m.queue_run_up(number(&s[1]), number(&s[2])),
                other => panic!("step {other}"),
            }
        }
        let out = &case["outputs"];
        let at = |what: &str| format!("{name}: {what}");
        close(
            &at("t, rpm"),
            &[m.t(), m.rpm()],
            &[number(&out["t"]), number(&out["rpm"])],
            RTOL,
        );
        close(
            &at("changed at"),
            &[m.live.changed_at],
            &[number(&out["changed_at"])],
            RTOL,
        );
        close(&at("the marks"), &m.live.edits, &flat(&out["edits"]), 1e-9);
        close(&at("the knocks"), &m.knocks, &flat(&out["knocks"]), 1e-9);
        close(&at("the impacts"), m.impacts(), &flat(&out["impacts"]), 1e-9);
        let (t, x) = m.recent(SIGNAL_S);
        assert_eq!(
            t.len(),
            number(&out["recent"]["n"]) as usize,
            "{name}: the recent record"
        );
        close(&at("its start"), &t[..1], &[number(&out["recent"]["t0"])], RTOL);
        let x: Vec<f64> = x.into_iter().step_by(13).collect();
        close(&at("the casing"), &x, &flat(&out["recent"]["x"]), 1e-7);
        let spec = m.spectrum().expect("a block since the change");
        close(
            &at("its spectrum"),
            &spec.amplitude[..600],
            &flat(&out["spectrum"]),
            1e-7,
        );
        close(
            &at("its kurtosis"),
            &[m.kurtosis(None), m.kurtosis(Some((2000.0, 4000.0)))],
            &flat(&out["kurtosis"]),
            1e-7,
        );
        let rec = m.run_record();
        assert_eq!(
            rec.t.len(),
            number(&out["run"]["n"]) as usize,
            "{name}: the run-up's record"
        );
        let every = |v: &[f64]| v.iter().step_by(8).copied().collect::<Vec<_>>();
        close(&at("the run-up's times"), &every(&rec.t), &flat(&out["run"]["t"]), RTOL);
        close(
            &at("the run-up's record"),
            &every(&rec.x),
            &flat(&out["run"]["x"]),
            1e-7,
        );
        close(
            &at("the run-up's speed"),
            &every(&rec.speed),
            &flat(&out["run"]["speed"]),
            1e-9,
        );
        for direction in ["x", "y", "forward"] {
            let want = &out["trend"][direction];
            let (t, rpm, one) = m.trend(direction);
            close(
                &at(&format!("the {direction} trend's times")),
                &t,
                &flat(&want["t"]),
                1e-9,
            );
            close(
                &at(&format!("the {direction} trend's speeds")),
                &rpm,
                &flat(&want["rpm"]),
                1e-9,
            );
            let got: Vec<f64> = one.iter().flat_map(|z| [z.re, z.im]).collect();
            close(&at(&format!("its {direction} 1X")), &got, &complex(&want["one"]), 1e-6);
        }
        let (t, x, y) = m.orbit(0.5);
        let ten = |v: &[f64]| v.iter().step_by(10).copied().collect::<Vec<_>>();
        close(&at("the orbit's times"), &ten(&t), &flat(&out["orbit"]["t"]), RTOL);
        close(&at("the orbit's x"), &ten(&x), &flat(&out["orbit"]["x"]), 1e-6);
        close(&at("the orbit's y"), &ten(&y), &flat(&out["orbit"]["y"]), 1e-6);
        let angles = out["angles"].as_array().unwrap();
        close(&at("the cage"), &[m.cage_angle(None)], &[number(&angles[0])], 1e-9);
        let defect = m.defect_angle(None);
        match &angles[1] {
            Value::Null => assert!(defect.is_none(), "{name}: no defect"),
            v => close(&at("the defect"), &[defect.unwrap()], &[number(v)], 1e-9),
        }
    }
}
