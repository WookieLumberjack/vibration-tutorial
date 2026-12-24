//! The Duffing oscillator's core and live run against the Python's (`tests/golden/duffing.json` and
//! `live_duffing.json`; `tests/golden.py`'s `duffing` and `live_duffing` say what they hold): harmonic balance, the
//! pump's tongue, Floquet, the drive's plan, every preset's run (noise and all: the generator is the Python's), the
//! sweeps' jumps; and the live oscillator scripted through what the reader does, with what its tabs measure.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::duffing::{
    Drive, Duffing, DuffingSimulator, Leg, ResponseCurve, Sweep, amplitudes, floquet_growth, gap_stiffness,
    linear_response, linspace, measured_jump, parametric_amplitudes, parametric_curve, parametric_phase, presets,
    response_curve, steady_phase, tongue_hz,
};
use vib_models::live_duffing::{
    Excitation, LiveDuffing, Mode, ORDERS, Params, backbone, energy_view, free_body, harmonics, pump_point, steady,
};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // thousands of exact steps with Newton, against NumPy's matrix exponential

fn fixture(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Bool(b) => f64::from(u8::from(*b)),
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

/// Each value within `rtol` of the largest finite one of `want`, NaN where it's NaN, infinities alike.
fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    let rtol = rtol.max(FIGURES);
    assert_eq!(got.len(), want.len(), "{what}: length ({got:?} against {want:?})");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if w.is_finite() {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        } else {
            assert!(g.is_nan() && w.is_nan() || g == w, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

/// One value within `rtol` of the Python's, or of `floor` if that's smaller: a state near its zero crossing.
fn near(what: &str, got: f64, want: &Value, rtol: f64, floor: f64) {
    let w = number(want);
    assert!(
        (got - w).abs() <= rtol * w.abs().max(floor),
        "{what}: {got}, the Python's {w}"
    );
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect()
}

fn every(v: &[f64], n: usize) -> Vec<f64> {
    v.iter().step_by(n).copied().collect()
}

fn oscillator(v: &Value) -> Duffing {
    let f = |k: &str| number(&v[k]);
    Duffing {
        mass: f("mass"),
        stiffness: f("stiffness"),
        damping: f("damping"),
        cubic: f("cubic"),
        force: f("force"),
        pump: f("pump"),
        noise: f("noise"),
    }
}

fn check_curve(what: &str, c: &ResponseCurve, want: &Value) {
    let pieces = want["pieces"].as_array().unwrap();
    assert_eq!(c.pieces.len(), pieces.len(), "{what}: pieces");
    for (i, (p, w)) in c.pieces.iter().zip(pieces).enumerate() {
        assert_eq!(p.freq_hz.len() as f64, number(&w["n"]), "{what}.pieces[{i}]: points");
        assert_eq!(p.stable, w["stable"].as_bool().unwrap(), "{what}.pieces[{i}]: stable");
        close(&format!("{what}.pieces[{i}].f"), &every(&p.freq_hz, 7), &w["f"], 1e-8);
        close(&format!("{what}.pieces[{i}].a"), &every(&p.amplitude, 7), &w["a"], 1e-8);
        let last = [p.freq_hz[p.freq_hz.len() - 1], p.amplitude[p.amplitude.len() - 1]];
        close(&format!("{what}.pieces[{i}].last"), &last, &w["last"], 1e-8);
    }
    let folds: Vec<f64> = c
        .folds
        .iter()
        .flat_map(|f| [f.freq_hz, f.amplitude, f.lands_at])
        .collect();
    close(&format!("{what}.folds"), &folds, &want["folds"], 1e-8);
    close(&format!("{what}.tip"), &[c.tip], &want["tip"], 1e-8);
    close(&format!("{what}.peak"), &[c.peak()], &want["peak"], 1e-8);
    let band: Vec<f64> = c.band().map(|(a, b)| vec![a, b]).unwrap_or_default();
    close(&format!("{what}.band"), &band, &want["band"], 1e-8);
}

#[test]
fn oscillators_match_the_python() {
    let case = &fixture("duffing.json")["cases"]["oscillators"];
    let amps = flat(&case["inputs"]["amplitudes"]);
    for (name, want) in case["outputs"].as_object().unwrap() {
        let osc = oscillator(&want["osc"]);
        let scalars = [osc.natural_hz(), osc.zeta(), osc.escape()];
        close(
            &format!("{name}: natural, ζ"),
            &scalars[..2],
            &Value::from(vec![want["natural_hz"].clone(), want["zeta"].clone()]),
            FIGURES,
        );
        close(&format!("{name}: escape"), &scalars[2..], &want["escape"], FIGURES);
        let map = |f: &dyn Fn(f64) -> f64, xs: &[f64]| xs.iter().map(|x| f(*x)).collect::<Vec<f64>>();
        close(
            &format!("{name}: restoring"),
            &map(&|x| osc.restoring(x), &amps),
            &want["restoring"],
            FIGURES,
        );
        close(
            &format!("{name}: potential"),
            &map(&|x| osc.potential(x), &amps),
            &want["potential"],
            FIGURES,
        );
        close(
            &format!("{name}: kappa"),
            &map(&|x| osc.kappa(x), &amps),
            &want["kappa"],
            FIGURES,
        );
        close(
            &format!("{name}: backbone"),
            &map(&|x| osc.backbone_hz(x), &amps),
            &want["backbone_hz"],
            FIGURES,
        );
        let energies = [0.0, 1e-3, 0.05, 2.0];
        close(
            &format!("{name}: amplitude_of"),
            &map(&|e| osc.amplitude_of(e), &energies),
            &want["amplitude_of"],
            FIGURES,
        );
        for s in want["steady"].as_array().unwrap() {
            let f = number(&s["f"]);
            let (a, stable) = amplitudes(&osc, f);
            close(&format!("{name}: amplitudes at {f}"), &a, &s["a"], 1e-8);
            assert_eq!(stable, bools(&s["stable"]), "{name}: stability at {f}");
            let lag: Vec<f64> = a.iter().map(|x| steady_phase(&osc, f, *x)).collect();
            close(&format!("{name}: lags at {f}"), &lag, &s["lag"], 1e-8);
        }
        check_curve(
            &format!("{name}: curve"),
            &response_curve(&osc, 7.0, 200),
            &want["curve"],
        );
        let freqs = flat(&case["inputs"]["freqs"]);
        close(
            &format!("{name}: linear"),
            &linear_response(&osc, &freqs),
            &want["linear"],
            FIGURES,
        );
        let tongue: Vec<f64> = tongue_hz(&osc).map(|(a, b)| vec![a, b]).unwrap_or_default();
        close(&format!("{name}: tongue"), &tongue, &want["tongue"], FIGURES);
        for p in want["parametric"].as_array().unwrap() {
            let f = number(&p["f"]);
            let (a, stable) = parametric_amplitudes(&osc, f);
            close(&format!("{name}: half amplitudes at {f}"), &a, &p["a"], FIGURES);
            assert_eq!(stable, bools(&p["stable"]), "{name}: half stability at {f}");
            let lag: Vec<f64> = a.iter().map(|x| parametric_phase(&osc, f, *x)).collect();
            close(&format!("{name}: half lags at {f}"), &lag, &p["lag"], FIGURES);
        }
        if !want["parametric_curve"].is_null() {
            check_curve(
                &format!("{name}: half curve"),
                &parametric_curve(&osc, 10.0, 200),
                &want["parametric_curve"],
            );
        }
    }
}

fn leg(v: &Value) -> Leg {
    match v.as_str().unwrap() {
        "up" => Leg::Up,
        "down" => Leg::Down,
        _ => Leg::Hold,
    }
}

#[test]
fn the_drive_plans_as_it_advances() {
    let want = &fixture("duffing.json")["cases"]["plan"]["outputs"];
    let make = || {
        let mut d = Drive {
            freq_hz: 3.0,
            start_hz: 2.0,
            end_hz: 6.0,
            sweep_time: 0.37,
            ..Drive::default()
        };
        d.start(Sweep::UpDown);
        d
    };
    let mut drive = make();
    let (legs, dphi, freqs) = drive.plan(0.01, 100);
    let want_legs: Vec<Leg> = want["legs"].as_array().unwrap().iter().map(leg).collect();
    assert_eq!(legs, want_legs);
    close("dphi", &dphi, &want["dphi"], FIGURES);
    close("freqs", &freqs, &want["freqs"], FIGURES);
    let after = [drive.freq_hz, drive.phase, drive.elapsed];
    let want_after = [
        &want["after"]["freq_hz"],
        &want["after"]["phase"],
        &want["after"]["elapsed"],
    ];
    for (g, w) in after.iter().zip(want_after) {
        close("after", &[*g], w, FIGURES);
    }
    assert_eq!(drive.mode, Sweep::Hold);
    let mut stepped = make();
    let advanced: Vec<f64> = (0..100).map(|_| stepped.advance(0.01)).collect();
    close("advance", &advanced, &want["advance"], FIGURES);
}

#[test]
fn every_preset_runs_as_the_python() {
    let want = &fixture("duffing.json")["cases"]["runs"]["outputs"];
    for p in presets() {
        let w = &want[p.name];
        let drive = Drive {
            freq_hz: p.freq_hz,
            start_hz: p.start_hz,
            end_hz: p.end_hz,
            sweep_time: p.sweep_time,
            ..Drive::default()
        };
        let mut sim = DuffingSimulator::new(p.osc, drive);
        sim.drive.start(p.mode);
        let mut cycles = vec![];
        let mut last = None;
        for _ in 0..8 {
            let s = sim.advance(0.5);
            cycles.extend(s.cycles.iter().copied());
            last = Some(s);
        }
        let name = p.name;
        // Ueda's is chaotic: its 4 s are compared looser
        let rtol = if name.starts_with("Chaos") { 1e-5 } else { RUN };
        assert_eq!(sim.escaped, w["escaped"].as_bool().unwrap(), "{name}: escaped");
        close(&format!("{name}: t"), &[sim.t], &w["t"], FIGURES);
        close(&format!("{name}: h"), &[sim.step_size()], &w["h"], FIGURES);
        near(&format!("{name}: x"), sim.x, &w["x"], rtol, 1e-3);
        near(&format!("{name}: v"), sim.v, &w["v"], rtol, 1e-2);
        close(
            &format!("{name}: turned"),
            &[sim.turned, sim.drive.phase, sim.drive.freq_hz],
            &Value::from(vec![w["turned"].clone(), w["phase"].clone(), w["freq_hz"].clone()]),
            FIGURES,
        );
        close(&format!("{name}: energy"), &[sim.energy()], &w["energy"], rtol);
        let s = last.unwrap();
        for (k, got) in [
            ("t", &s.t),
            ("x", &s.x),
            ("v", &s.v),
            ("force", &s.force),
            ("freq_hz", &s.freq_hz),
            ("phase", &s.phase),
        ] {
            let tol = if k == "x" || k == "v" { rtol } else { FIGURES };
            close(&format!("{name}: last.{k}"), &every(got, 9), &w["last"][k], tol);
        }
        let got: Vec<f64> = cycles
            .iter()
            .flat_map(|c| [c.t, c.freq_hz, c.amplitude, c.lag, c.x, c.v, c.half])
            .collect();
        let want_cycles = w["cycles"].as_array().unwrap();
        assert_eq!(cycles.len(), want_cycles.len(), "{name}: cycles");
        for (i, (c, wc)) in got.chunks(7).zip(want_cycles).enumerate() {
            for (j, (g, ww)) in c.iter().zip(flat(wc)).enumerate() {
                // each column on its own scale: a lag is radians, an amplitude meters
                let ok = if ww.is_finite() {
                    (g - ww).abs() <= 1e-6 * ww.abs().max(1e-3)
                } else {
                    g.is_nan() == ww.is_nan()
                };
                assert!(ok, "{name}: cycle {i} column {j}: {g}, the Python's {ww}");
            }
        }
        let legs: Vec<Leg> = w["legs"].as_array().unwrap().iter().map(leg).collect();
        assert_eq!(cycles.iter().map(|c| c.leg).collect::<Vec<_>>(), legs, "{name}: legs");
        if name.starts_with("Escape") {
            // run on to the runaway: the two agree to 1e-12 until the mass nears the hilltop, where the time it
            // lingers by the saddle grows as the log of how near (round-off decides it, even between BLAS kernels),
            // so only that it escaped, and about when, are compared
            while !sim.escaped && sim.t < 200.0 {
                sim.advance(5.0);
            }
            let want: Vec<bool> = w["escaped_in"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_bool().unwrap())
                .collect();
            assert_eq!(
                vec![sim.escaped, 90.0 < sim.t && sim.t < 130.0],
                want,
                "{name}: escaped, and about when"
            );
        }
    }
}

#[test]
fn start_on_puts_it_on_the_branch() {
    let want = &fixture("duffing.json")["cases"]["start_on"]["outputs"];
    let mut sim = DuffingSimulator::new(Duffing::default(), Drive::held(4.0));
    sim.drive.phase = 1.1;
    sim.start_on(0.03, false);
    let mut on = vec![sim.x, sim.v];
    sim.set_system(Duffing {
        force: 0.0,
        pump: 0.3,
        ..Duffing::default()
    });
    sim.start_on(0.02, true);
    on.extend([sim.x, sim.v]);
    close("start_on", &on, want, FIGURES);
}

fn swept(osc: Duffing, lo: f64, hi: f64, time: f64, mode: Sweep) -> Vec<vib_models::duffing::Cycle> {
    let drive = Drive {
        start_hz: lo,
        end_hz: hi,
        sweep_time: time,
        ..Drive::default()
    };
    let mut sim = DuffingSimulator::new(osc, drive);
    sim.drive.start(mode);
    let mut cycles = vec![];
    while sim.t < 2.0 * time - 1e-9 && !sim.escaped {
        cycles.extend(sim.advance(5.0f64.min(2.0 * time - sim.t)).cycles);
    }
    cycles
}

#[test]
fn sweeps_jump_where_the_python_says() {
    let want = &fixture("duffing.json")["cases"]["jumps"]["outputs"];
    let hard = swept(Duffing::default(), 2.0, 6.0, 60.0, Sweep::UpDown);
    let pump = swept(
        Duffing {
            force: 0.0,
            pump: 0.3,
            noise: 1e-2,
            ..Duffing::default()
        },
        5.0,
        8.0,
        60.0,
        Sweep::DownUp,
    );
    close("cycles", &[hard.len() as f64, pump.len() as f64], &want["cycles"], 0.0);
    let jumps = [
        measured_jump(&hard, Leg::Up, 3.0, 1.5, false, 0.0),
        measured_jump(&hard, Leg::Down, 3.0, 1.5, false, 0.0),
    ];
    close("hardening", &jumps.map(|j| j.unwrap()), &want["hardening"], 1e-6);
    let jumps = [
        measured_jump(&pump, Leg::Down, 3.0, 1.5, true, 1e-3),
        measured_jump(&pump, Leg::Up, 3.0, 1.5, true, 1e-3),
    ];
    close("pumped", &jumps.map(|j| j.unwrap()), &want["pumped"], 1e-6);
}

#[test]
fn floquet_and_the_gap_match() {
    let want = &fixture("duffing.json")["cases"]["floquet"]["outputs"];
    let growth = floquet_growth(0.025, &linspace(0.6, 2.6, 9), &[0.0, 0.3, 0.6], 400);
    close("floquet", &growth.concat(), &want["growth"], 1e-8);
    let gap: Vec<f64> = [0.001, 0.002, 0.003, 0.01, 0.1]
        .iter()
        .map(|a| gap_stiffness(500.0, 0.002, *a))
        .collect();
    close("gap", &gap, &want["gap"], FIGURES);
}

// ------------------------------------------------------------------ the live run

fn check(live: &LiveDuffing, want: &Value) {
    let op = want["op"].as_str().unwrap();
    let w = |k: &str| &want[k];
    close(&format!("{op}: t"), &[live.t()], w("t"), FIGURES);
    near(&format!("{op}: x"), live.x(), w("x"), RUN, 1e-3);
    near(&format!("{op}: v"), live.v(), w("v"), RUN, 1e-2);
    close(
        &format!("{op}: phase"),
        &[live.phase(), live.freq_hz()],
        &Value::from(vec![w("phase").clone(), w("freq_hz").clone()]),
        FIGURES,
    );
    assert_eq!(live.sweeping(), w("sweeping").as_bool().unwrap(), "{op}: sweeping");
    assert_eq!(live.escaped(), w("escaped").as_bool().unwrap(), "{op}: escaped");
    near(&format!("{op}: force"), live.force_now(), w("force"), RUN, 1e-2);
    close(&format!("{op}: h"), &[live.sim.step_size()], w("h"), FIGURES);
    close(
        &format!("{op}: changed_at"),
        &[live.changed_at],
        w("changed_at"),
        FIGURES,
    );
    close(&format!("{op}: edits"), &live.edits, w("edits"), FIGURES);
    assert_eq!(live.record.len() as f64, number(w("records")), "{op}: records");
    let last: Vec<f64> = live.record.rows.back().map(|r| r.to_vec()).unwrap_or_default();
    // the row mixes meters and joules: each on its own scale
    let want_last = flat(w("last"));
    assert_eq!(last.len(), want_last.len(), "{op}: last row");
    for (i, (g, ww)) in last.iter().zip(&want_last).enumerate() {
        assert!(
            (g - ww).abs() <= RUN * ww.abs().max(1e-6),
            "{op}: last[{i}]: {g}, the Python's {ww}"
        );
    }
    assert_eq!(live.cycles.len() as f64, number(w("cycles")), "{op}: cycles");
    let lc: Vec<f64> = live
        .cycles
        .last()
        .map(|c| vec![c.amplitude, c.half])
        .unwrap_or_default();
    close(&format!("{op}: last cycle"), &lc, w("last_cycle"), 1e-6);
    match (steady(live), w("steady")) {
        (None, Value::Null) => {}
        (Some(s), want) => close(
            &format!("{op}: steady"),
            &[s.freq_hz, s.amplitude, f64::from(u8::from(s.half))],
            want,
            1e-6,
        ),
        (None, want) => panic!("{op}: no steady point, the Python's {want}"),
    }
    match (pump_point(live), w("pump_point")) {
        (None, Value::Null) => {}
        (Some(p), want) => {
            let want = flat(want);
            assert_eq!(p.grows, want[2] == 1.0, "{op}: grows");
            close(
                &format!("{op}: pump point"),
                &[p.ratio, p.depth],
                &Value::from(want[..2].to_vec()),
                FIGURES,
            );
            assert!(
                p.rate.is_nan() && want[3].is_nan() || (p.rate - want[3]).abs() <= 1e-5 * want[3].abs(),
                "{op}: rate {}, the Python's {}",
                p.rate,
                want[3]
            );
        }
        (None, want) => panic!("{op}: no pump point, the Python's {want}"),
    }
    match (backbone(live), w("backbone")) {
        (None, Value::Null) => {}
        (Some(b), want) => {
            close(&format!("{op}: backbone a"), &b.amplitude, &want["a"], RUN);
            close(&format!("{op}: backbone f"), &b.freq_hz, &want["f"], RUN);
        }
        (None, want) => panic!("{op}: no backbone, the Python's {want}"),
    }
    match (harmonics(live, &ORDERS), w("harmonics")) {
        (None, Value::Null) => {}
        (Some(h), want) => {
            close(&format!("{op}: harmonics"), &h.amplitudes, &want["a"], 1e-6);
            assert_eq!(h.periods as f64, number(&want["periods"]), "{op}: periods");
        }
        (None, want) => panic!("{op}: no harmonics, the Python's {want}"),
    }
    let fb = free_body(live, None);
    let rows = w("free_body").as_array().unwrap();
    assert_eq!(fb.arrows.len() + 1, rows.len(), "{op}: free body rows");
    // each force on the scale of the largest: held, the net is zero to rounding
    let largest = rows.iter().fold(0.0f64, |m, r| m.max(number(&r[1]).abs())).max(1e-300);
    for (a, r) in fb.arrows.iter().chain([&fb.net]).zip(rows) {
        assert_eq!(a.name, r[0].as_str().unwrap(), "{op}: free body");
        let w = number(&r[1]);
        assert!(
            (a.value - w).abs() <= RUN * largest,
            "{op}: {}: {}, the Python's {w}",
            a.name,
            a.value
        );
    }
    close(&format!("{op}: scale"), &[fb.scale], &rows[rows.len() - 1][2], RUN);
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<[f64; 16]> = live.record.rows.iter().copied().collect();
    match (energy_view(&t, &rows), w("energy")) {
        (None, Value::Null) => {}
        (Some(ev), want) => {
            let want = want.as_array().unwrap();
            // each row on the ledger's scale: a driven run's noise row is round-off
            let largest = want
                .iter()
                .filter(|w| w.is_array())
                .fold(0.0f64, |m, w| m.max(number(&w[1]).abs()))
                .max(1e-300);
            for (r, wr) in ev.rows.iter().zip(want) {
                assert_eq!(r.name, wr[0].as_str().unwrap(), "{op}: ledger");
                let w = number(&wr[1]);
                assert!(
                    (r.value - w).abs() <= RUN * largest,
                    "{op}: {}: {}, the Python's {w}",
                    r.name,
                    r.value
                );
            }
            assert_eq!(ev.rows.len() + 1, want.len(), "{op}: ledger rows");
        }
        (None, want) => panic!("{op}: no books, the Python's {want}"),
    }
}

fn run(live: &mut LiveDuffing, seconds: f64, chunk: f64) {
    for _ in 0..(seconds / chunk).round() as usize {
        live.advance(chunk);
    }
}

#[test]
fn a_driven_run_is_the_pythons() {
    let want = fixture("live_duffing.json")["cases"]["drive"]["outputs"].clone();
    let want = want.as_array().unwrap();
    let mut live = LiveDuffing::default();
    let mut at = 0;
    let mut checkpoint = |live: &LiveDuffing| {
        check(live, &want[at]);
        at += 1;
    };
    checkpoint(&live);
    run(&mut live, 20.0, 0.5);
    checkpoint(&live);
    live.set_params(Params {
        mass: 1.3,
        ..live.params
    });
    checkpoint(&live);
    run(&mut live, 3.0, 0.5);
    live.set_params(Params {
        mass: 1.0,
        stiffness: 450.0,
        ..live.params
    });
    checkpoint(&live);
    run(&mut live, 3.0, 0.5);
    live.hold(0.02);
    checkpoint(&live);
    live.advance(1.0);
    live.let_go();
    run(&mut live, 2.0, 0.5);
    checkpoint(&live);
    live.set_params(Params::default());
    live.set_excitation(Excitation {
        freq_hz: 4.0,
        ..live.excitation
    });
    run(&mut live, 25.0, 0.5);
    checkpoint(&live);
    let upper = amplitudes(&live.sim.osc, 4.0).0;
    live.start_on(upper[upper.len() - 1]);
    run(&mut live, 25.0, 0.5);
    checkpoint(&live);
    live.sweep(Sweep::Up, 3.0, 5.0, 10.0);
    run(&mut live, 6.0, 0.5);
    checkpoint(&live);
    run(&mut live, 6.0, 0.5);
    checkpoint(&live);
    live.reset();
    checkpoint(&live);
    assert_eq!(at, want.len());
}

#[test]
fn a_free_swing_is_the_pythons() {
    let want = fixture("live_duffing.json")["cases"]["free"]["outputs"].clone();
    let want = want.as_array().unwrap();
    let mut live = LiveDuffing::new(
        Params::default(),
        Excitation {
            mode: Mode::Free,
            ..Excitation::default()
        },
        200_000,
    );
    live.hold(0.03);
    live.let_go();
    check(&live, &want[0]);
    run(&mut live, 6.0, 0.5);
    check(&live, &want[1]);
    live.set_params(Params {
        cubic: -2e4,
        ..live.params
    });
    run(&mut live, 2.0, 0.5);
    check(&live, &want[2]);
}

#[test]
fn a_pumped_rest_is_the_pythons() {
    let want = fixture("live_duffing.json")["cases"]["pump"]["outputs"].clone();
    let want = want.as_array().unwrap();
    for (i, f) in [6.2, 8.0].into_iter().enumerate() {
        let mut live = LiveDuffing::new(
            Params::default(),
            Excitation {
                mode: Mode::Pump,
                freq_hz: f,
                ..Excitation::default()
            },
            200_000,
        );
        run(&mut live, 30.0, 1.0);
        check(&live, &want[i]);
    }
    let mut live = LiveDuffing::new(
        Params {
            cubic: 0.0,
            ..Params::default()
        },
        Excitation {
            mode: Mode::Pump,
            pump: 0.5,
            freq_hz: 6.37,
            ..Excitation::default()
        },
        200_000,
    );
    while !live.escaped() && live.t() < 120.0 {
        live.advance(2.0);
    }
    check(&live, &want[2]);
}

#[test]
fn the_books_close() {
    // driven, changed as it runs, held: what was put in less what was taken out, with the changes, is what's stored
    let mut live = LiveDuffing::default();
    run(&mut live, 5.0, 0.5);
    live.set_params(Params {
        mass: 1.4,
        ..live.params
    });
    run(&mut live, 3.0, 0.5);
    live.hold(-0.02);
    live.let_go();
    run(&mut live, 3.0, 0.5);
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<[f64; 16]> = live.record.rows.iter().copied().collect();
    let ev = energy_view(&t, &rows).unwrap();
    let largest = ev.rows.iter().fold(0.0f64, |m, r| m.max(r.value.abs()));
    let stored = ev.rows[ev.rows.len() - 1].value;
    let ledger: f64 = ev.rows[..ev.rows.len() - 1].iter().map(|r| r.value).sum();
    assert!((ledger - stored).abs() < 1e-3 * largest, "{ledger} against {stored}");
}
