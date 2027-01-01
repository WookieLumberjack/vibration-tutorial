//! The models against the Python's golden fixtures (`tests/golden/*.json` in the repo, `tests/golden.py` says
//! what they hold): the asymmetric shaft's rotating frame built from the matrices the Python kept, its state
//! matrix, its growth rate on the Python's grid of speeds, and its onset; and the Single oscillator's three live
//! runs (plucked, stiffened and driven; plucked against friction, stick–slip; and with a Zener arm, changed,
//! taken away and put back, then driven), its damping laws matched at f_n on two oscillators, its two scripted
//! sessions (plucked and scrubbed; swept, each look of the recorder's), the sweep's frequencies and the
//! oscillator's closed forms; and the numbers as the pages print them.

use crate::helpers::{golden, number};
use faer::Mat;
use serde_json::Value;
use vib_models::damping_models::{Matched, Model};
use vib_models::live_mass::{COLUMNS, Drive, DriveKind, LiveMass, Params, Record};
use vib_models::oscillator::Oscillator;
use vib_models::recorder::sweep_frequencies;
use vib_models::rotor::RotatingFrame;
use vib_models::sdof::SdofTrial;
use vib_models::sdof_session::SdofSession;
use vib_models::stepping::Stepper;
use vib_models::text;

/// RTOL of the largest in an array, as `tests/golden.py` compares.
const RTOL: f64 = 1e-6;
const RPM: f64 = 60.0 / (2.0 * std::f64::consts::PI);

fn fixture(name: &str) -> Value {
    golden(&format!("{name}.json"))
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(number).collect()
}

fn matrix(v: &Value) -> Mat<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(numbers).collect();
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!(
            (f - w).abs() <= RTOL * scale,
            "{what}[{i}]: {f} against {w} (of {scale})"
        );
    }
}

fn shaft() -> (RotatingFrame, Value) {
    let cases = fixture("asymmetric_shaft")["cases"].clone();
    let i = &cases["rotating frame"]["inputs"];
    let r = RotatingFrame::new(
        matrix(&i["M"]),
        matrix(&i["C"]),
        matrix(&i["K"]),
        matrix(&i["H"]),
        matrix(&i["G"]),
        matrix(&i["J"]),
    )
    .unwrap();
    (r, cases)
}

#[test]
fn the_state_matrix_is_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["rotating frame"];
    let a = r.state_matrix(number(&case["inputs"]["omega"]));
    let want = matrix(&case["outputs"]["A"]);
    let found: Vec<f64> = (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| a[(i, j)])
        .collect();
    let wanted: Vec<f64> = (0..want.nrows())
        .flat_map(|i| (0..want.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| want[(i, j)])
        .collect();
    close(&found, &wanted, "A_r");
}

#[test]
fn the_growth_rate_on_the_pythons_grid_is_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["growth_rate"];
    let found: Vec<f64> = numbers(&case["inputs"]["rpm"])
        .iter()
        .map(|rpm| r.growth_rate(rpm / RPM).unwrap())
        .collect();
    close(&found, &numbers(&case["outputs"]), "growth_rate");
}

#[test]
fn the_onset_and_the_bands_end_are_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["stability_onset"];
    let onset = r
        .onset(number(&case["inputs"]["omega_max"]), 121)
        .unwrap()
        .expect("unstable in the band");
    // Both bisect the damping ratio's crossing to 1e-3 rad/s, from modes found two ways: within 2e-3.
    assert!(
        (onset.omega - number(&case["outputs"]["omega"])).abs() < 2e-3,
        "{onset:?}"
    );
    assert!((onset.end - number(&case["outputs"]["end"])).abs() < 2e-3, "{onset:?}");
}

fn live_params(v: &Value) -> Params {
    Params {
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        friction: number(&v["friction"]),
        static_ratio: number(&v["static_ratio"]),
        arm_stiffness: number(&v["arm_stiffness"]),
        arm_damping: number(&v["arm_damping"]),
    }
}

/// A record held to the Python's: every `every`th row's time and each column to RTOL of the column's largest.
fn held_to(record: &Record, out: &Value, name: &str) {
    let every = out["every"].as_u64().unwrap() as usize;
    let t = numbers(&out["t"]);
    assert_eq!(record.len().div_ceil(every), t.len(), "{name}: the samples recorded");
    let found_t: Vec<f64> = (0..t.len()).map(|i| record.t[i * every]).collect();
    close(&found_t, &t, &format!("{name}: t"));
    let rows: Vec<Vec<f64>> = out["columns"].as_array().unwrap().iter().map(numbers).collect();
    for (c, column) in COLUMNS.iter().enumerate() {
        let want: Vec<f64> = rows.iter().map(|r| r[c]).collect();
        let found: Vec<f64> = (0..t.len()).map(|i| record.rows[i * every][c]).collect();
        close(&found, &want, &format!("{name}: {column}"));
    }
}

/// A live run of the Single oscillator (`tests/golden.py`'s steps), its record held to the Python's: every
/// `every`th row's time and each column to RTOL of the column's largest.
fn live_run(name: &str) -> LiveMass {
    let case = &fixture("sdof")["cases"][name];
    let mut live = LiveMass::new(live_params(&case["inputs"]["params"]), Drive::default(), 1_000_000).unwrap();
    for step in case["inputs"]["steps"].as_array().unwrap() {
        if step == "let_go" {
            live.let_go();
        } else if let Some(x) = step.get("hold") {
            live.hold(number(x));
        } else if let Some(p) = step.get("set_params") {
            live.set_params(live_params(p)).unwrap();
        } else if let Some(d) = step.get("set_drive") {
            live.set_drive(Drive {
                on: d["on"].as_bool().unwrap(),
                kind: if d["kind"] == 0 {
                    DriveKind::Force
                } else {
                    DriveKind::Unbalance
                },
                amplitude: number(&d["amplitude"]),
                freq_hz: number(&d["freq_hz"]),
            });
        } else if let Some(a) = step.get("advance") {
            for _ in 0..step["frames"].as_u64().unwrap() {
                live.advance(number(a));
            }
        } else {
            panic!("unknown step {step}");
        }
    }
    held_to(&live.record, &case["outputs"], name);
    live
}

#[test]
fn the_live_run_is_the_pythons() {
    let live = live_run("live run");
    let edits = numbers(&fixture("sdof")["cases"]["live run"]["outputs"]["edits"]);
    close(live.edits(), &edits, "edits");
}

#[test]
fn the_live_run_against_friction_is_the_pythons() {
    live_run("live run, friction");
}

#[test]
fn the_live_run_with_a_zener_arm_is_the_pythons() {
    let live = live_run("live run, Zener");
    let edits = numbers(&fixture("sdof")["cases"]["live run, Zener"]["outputs"]["edits"]);
    close(live.edits(), &edits, "edits");
}

/// A complex array as the fixtures keep it: `{"re": [...], "im": [...]}`.
fn complex(v: &Value) -> (Vec<f64>, Vec<f64>) {
    (numbers(&v["re"]), numbers(&v["im"]))
}

#[test]
fn the_matched_laws_are_the_pythons() {
    let case = &fixture("sdof")["cases"]["matched laws"];
    let oscillators = case["inputs"]["oscillators"].as_array().unwrap();
    for (o, want) in oscillators.iter().zip(case["outputs"].as_array().unwrap()) {
        let m = Matched::new(
            number(&o["mass"]),
            number(&o["stiffness"]),
            number(&o["zeta"]),
            number(&o["amplitude"]),
            number(&o["relax"]),
        )
        .unwrap();
        let (k0, k1, tau) = m.zener().unwrap();
        close(
            &[m.c(), m.eta(), m.friction()],
            &[number(&want["c"]), number(&want["eta"]), number(&want["friction"])],
            "c, η, F_f",
        );
        close(&[k0, k1, tau], &numbers(&want["zener"]), "zener");
        let stop = m.amplitude() * 3.0;
        let (n, at) = vib_models::damping_models::coulomb_stop(m.stiffness(), m.friction(), stop);
        let want_stop = numbers(&want["coulomb_stop"]);
        assert_eq!(n as f64, want_stop[0], "coulomb_stop's half cycles");
        assert!((at - want_stop[1]).abs() <= 1e-9 * stop, "coulomb_stop: {at}");
        let (omega, freqs, t) = (numbers(&want["omega"]), numbers(&want["freqs"]), numbers(&want["t"]));
        for model in Model::ALL {
            let w = &want[model.name()];
            let what = |s: &str| format!("{}: {s}", model.name());
            let k = m.dynamic_stiffness(model, &omega, None).unwrap();
            let (re, im) = complex(&w["dynamic_stiffness"]);
            close(&k.iter().map(|k| k.re).collect::<Vec<_>>(), &re, &what("K'"));
            close(&k.iter().map(|k| k.im).collect::<Vec<_>>(), &im, &what("K''"));
            close(
                &m.loss_factor(model, &omega, None).unwrap(),
                &numbers(&w["loss_factor"]),
                &what("η"),
            );
            let e = m.energy_per_cycle(model, &omega, None).unwrap();
            close(&e, &numbers(&w["energy_per_cycle"]), &what("energy a cycle"));
            let l = m.hysteresis_loop(model, m.omega_n(), 60, None).unwrap();
            close(&l.x, &numbers(&w["loop"]["x"]), &what("loop x"));
            close(&l.force, &numbers(&w["loop"]["force"]), &what("loop force"));
            close(&l.damping, &numbers(&w["loop"]["damping"]), &what("loop damping"));
            let r = m.receptance(model, &freqs, 1.5).unwrap();
            let (re, im) = complex(&w["receptance"]);
            close(&r.iter().map(|r| r.re).collect::<Vec<_>>(), &re, &what("receptance re"));
            close(&r.iter().map(|r| r.im).collect::<Vec<_>>(), &im, &what("receptance im"));
            let x = m.free_decay(model, 2.0 * m.amplitude(), &t).unwrap();
            close(&x, &numbers(&w["free_decay"]), &what("free decay"));
        }
    }
}

fn kind(v: &Value) -> DriveKind {
    if v == 0 { DriveKind::Force } else { DriveKind::Unbalance }
}

/// An `SdofTrial` as the fixtures keep one (its prediction left to the page).
fn trial(v: &Value) -> SdofTrial {
    let model = match v["model"].as_str().unwrap() {
        "VISCOUS" => Model::Viscous,
        "HYSTERETIC" => Model::Hysteretic,
        "COULOMB" => Model::Coulomb,
        "ZENER" => Model::Zener,
        m => panic!("no law {m}"),
    };
    SdofTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap_or_default().into(), // a fixture leaves a trial's note out (#950 decision 12)
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        model,
        friction_mm: number(&v["friction_mm"]),
        relax: number(&v["relax"]),
        ghost: v["ghost"].as_bool().unwrap(),
        x0_mm: number(&v["x0_mm"]),
        drive: v["drive"].as_bool().unwrap(),
        kind: kind(&v["kind"]),
        amplitude: number(&v["amplitude"]),
        freq_hz: number(&v["freq_hz"]),
        tune: v["tune"].as_bool().unwrap(),
        sweep: v["sweep"].as_bool().unwrap(),
        sweep_from: number(&v["sweep_from"]),
        sweep_to: number(&v["sweep_to"]),
        sweep_points: v["sweep_points"].as_u64().unwrap() as usize,
        damping_only: v["damping_only"].as_bool().unwrap(),
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

fn near(found: f64, want: f64, what: &str) {
    assert!(
        (found - want).abs() <= RTOL * want.abs().max(1e-12),
        "{what}: {found} against {want}"
    );
}

#[test]
fn the_plucked_session_is_the_pythons() {
    let case = &fixture("sdof")["cases"]["session, plucked"];
    let (inputs, out) = (&case["inputs"], &case["outputs"]);
    let frame = 1.0 / 60.0;
    let frames = numbers(&inputs["frames"]);
    let mut s = SdofSession::new().unwrap();
    assert_eq!(s.setup(&trial(&inputs["state"])).unwrap(), out["go"].as_bool().unwrap());
    for _ in 0..frames[0] as usize {
        s.advance(frame);
    }
    s.push(&trial(&inputs["changed"])).unwrap();
    s.handled();
    let x = s.grab();
    near(x, number(&out["grabbed"]), "grabbed");
    s.pull(x + number(&inputs["pull"]));
    s.let_go();
    for _ in 0..frames[1] as usize {
        s.advance(frame);
    }
    near(s.handled_at.unwrap(), number(&out["handled_at"]), "handled_at");
    held_to(&s.live.record, &out["live"], "the mass");
    close(s.live.edits(), &numbers(&out["live"]["edits"]), "edits");
    held_to(&s.ghost.record, &out["ghost"], "the ghost");
    let view = s.scrub(number(&inputs["scrub"]), true);
    let want = &out["scrub"];
    for (found, name) in [(view.x, "x"), (view.v, "v"), (view.f, "f"), (view.swing, "swing")] {
        near(found, number(&want[name]), name);
    }
    near(view.ghost.unwrap(), number(&want["ghost"]), "ghost");
    assert_eq!(view.clock, want["clock"].as_str().unwrap());
}

#[test]
fn the_swept_session_is_the_pythons() {
    let case = &fixture("sdof")["cases"]["session, swept"];
    let (inputs, out) = (&case["inputs"], &case["outputs"]);
    let frame = number(&inputs["frame"]);
    let swept = trial(&inputs["state"]);
    let mut s = SdofSession::new().unwrap();
    s.setup(&swept).unwrap();
    let mut state = SdofTrial {
        freq_hz: s.start_sweep(&swept).unwrap().unwrap(),
        ..swept
    };
    s.push(&state).unwrap();
    let mut looks = Vec::new();
    for frame_no in 0..6000 {
        s.advance(frame);
        let Some(m) = s.measure(&state.key()) else {
            continue;
        };
        looks.push((frame_no, m.next_hz, m.ended));
        if m.ended {
            break;
        }
        state.freq_hz = m.next_hz.unwrap();
        s.push(&state).unwrap();
    }
    let want = out["looks"].as_array().unwrap();
    assert_eq!(looks.len(), want.len(), "the looks that landed");
    for ((frame_no, next, ended), w) in looks.iter().zip(want) {
        assert_eq!(*frame_no as u64, w["frame"].as_u64().unwrap(), "a look's frame");
        assert_eq!(*ended, w["ended"].as_bool().unwrap());
        match next {
            Some(f) => near(*f, number(&w["next_hz"]), "next_hz"),
            None => assert!(w["next_hz"].is_null()),
        }
    }
    let points = out["points"].as_array().unwrap();
    assert_eq!(s.recorder.points.len(), points.len());
    for (p, w) in s.recorder.points.iter().zip(points) {
        near(p.freq_hz, number(&w[0]), "a point's frequency");
        let (re, im) = (number(&w[1]["re"]), number(&w[1]["im"]));
        let scale = re.hypot(im);
        assert!((p.response.re - re).abs() <= 1e-5 * scale && (p.response.im - im).abs() <= 1e-5 * scale);
    }
    near(Stepper::t(&s.live), number(&out["t"]), "t");
}

#[test]
fn the_sweeps_frequencies_are_the_pythons() {
    let case = &fixture("sdof")["cases"]["sweep_frequencies"];
    for (call, want) in case["inputs"]["calls"]
        .as_array()
        .unwrap()
        .iter()
        .zip(case["outputs"].as_array().unwrap())
    {
        let a = numbers(call);
        let found = sweep_frequencies(a[0], a[1], a[2] as usize, a[3], a[4]);
        close(&found, &numbers(want), &format!("sweep_frequencies{a:?}"));
    }
}

#[test]
fn the_oscillators_closed_forms_are_the_pythons() {
    let case = &fixture("sdof")["cases"]["oscillators"];
    let t = numbers(&case["inputs"]["t"]);
    for (o, want) in case["inputs"]["oscillators"]
        .as_array()
        .unwrap()
        .iter()
        .zip(case["outputs"].as_array().unwrap())
    {
        let o = Oscillator::new(number(&o["mass"]), number(&o["stiffness"]), number(&o["damping"])).unwrap();
        let what = format!("{o:?}");
        for (found, name) in [
            (o.natural_hz(), "natural_hz"),
            (o.critical(), "critical"),
            (o.zeta(), "zeta"),
            (o.damped_hz(), "damped_hz"),
            (o.time_constant(), "time_constant"),
            (o.log_decrement(), "log_decrement"),
        ] {
            let w = number(&want[name]);
            if w.is_finite() {
                near(found, w, &format!("{what}: {name}"));
            } else {
                assert_eq!(found, w, "{what}: {name}");
            }
        }
        let (re, im) = complex(&want["poles"]);
        let poles = o.poles();
        close(&poles.map(|p| p.re), &re, &format!("{what}: poles"));
        close(&poles.map(|p| p.im), &im, &format!("{what}: poles"));
        match o.peak_hz() {
            Some(f) => near(f, number(&want["peak_hz"]), "peak_hz"),
            None => assert!(want["peak_hz"].is_null()),
        }
        match o.half_power_hz() {
            Some((lo, hi)) => close(&[lo, hi], &numbers(&want["half_power_hz"]), "half_power_hz"),
            None => assert!(want["half_power_hz"].is_null()),
        }
        let grid = o.frequency_grid(0.05, 5.0, 60);
        close(&grid, &numbers(&want["grid"]), &format!("{what}: grid"));
        let h = o.receptance(&grid);
        let (re, im) = complex(&want["receptance"]);
        close(
            &h.iter().map(|h| h.re).collect::<Vec<_>>(),
            &re,
            &format!("{what}: receptance"),
        );
        close(
            &h.iter().map(|h| h.im).collect::<Vec<_>>(),
            &im,
            &format!("{what}: receptance"),
        );
        let (x, v) = o.free_response(0.01, -0.2, &t);
        let xv = want["free_response"].as_array().unwrap();
        close(&x, &numbers(&xv[0]), &format!("{what}: x"));
        close(&v, &numbers(&xv[1]), &format!("{what}: v"));
    }
}

#[test]
fn numbers_print_as_the_pythons_do() {
    let table = &fixture("text")["cases"]["table"]["outputs"];
    for row in table.as_array().unwrap() {
        let v = number(&row["value"]);
        let strings = |k: &str| -> Vec<String> {
            row[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_string())
                .collect()
        };
        let found: Vec<String> = [1, 2, 3, 4, 6].iter().map(|d| text::number(v, *d)).collect();
        assert_eq!(found, strings("number"), "number({v})");
        assert_eq!(
            text::number_with(v, 3, true, false),
            row["zeros"].as_str().unwrap(),
            "zeros {v}"
        );
        assert_eq!(
            text::number_with(v, 3, false, true),
            row["plus"].as_str().unwrap(),
            "plus {v}"
        );
        let fmts = [
            text::fmt(v, "m"),
            text::fmt_with(v, "N", 4, "M", "µ", false),
            text::fmt_with(v, "Hz", 3, "", "", true),
        ];
        assert_eq!(fmts.to_vec(), strings("fmt"), "fmt({v})");
        assert_eq!(text::plain(v, "dB", 3), row["plain"].as_str().unwrap(), "plain({v})");
        if v.is_finite() {
            let fixed: Vec<String> = [0, 2, 5].iter().map(|d| text::fixed(v, *d)).collect();
            assert_eq!(fixed, strings("fixed"), "fixed({v})");
        }
        assert_eq!(text::entry(v, 1e8, 4), row["entry"].as_str().unwrap(), "entry({v})");
    }
}

#[test]
fn the_transfer_function_is_the_receptance_on_the_axis() {
    // H(s) off the axis, for the notes' s-plane widget: on s = iω it is the receptance, and it blows up at the
    // poles.
    for (m, k, c) in [(1.0, 400.0, 2.0), (2.5, 1.0e4, 80.0), (1.0, 1.0, 3.0)] {
        let o = Oscillator::new(m, k, c).unwrap();
        let f = o.frequency_grid(0.1, 3.0, 25);
        for (f, h) in f.iter().zip(o.receptance(&f)) {
            let t = o.transfer(faer::c64::new(0.0, std::f64::consts::TAU * f));
            assert!((t - h).norm() <= 1e-12 * h.norm(), "{m} {k} {c} at {f} Hz");
        }
        for p in o.poles() {
            let near = o.transfer(p + faer::c64::new(1e-9 * o.omega_n(), 0.0));
            assert!(near.norm() > 1e6 / k, "at the pole {p:?}");
        }
    }
}
