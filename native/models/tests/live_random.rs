//! Random vibration's live run against the Python's (`tests/golden/live_random.json`; `tests/golden.py` says what it
//! holds): with the knots silenced from a state set by hand, every script steps as the Python's, the books, the trace,
//! the analyzer, the counting and the prediction with it. The knots are the app's own generator's, so a noisy run is
//! checked by what it must make: the exact RMS and PSD, Rice's rates, Gaussian statistics; and the live changes'
//! rules on a noisy run, as `tests/test_live_random.py` checks the Python's.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_random::{LiveRandom, MAX_STEPS, STRETCH, shaped};
use vib_models::random_vibration::{
    Input, LEVELS, Output, Quantity, RandomInput, gaussian_exceedance, peak_pdf, rms_scatter,
};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_random.json",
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
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn chain(v: &Value) -> ChainSystem {
    let masses = flat(&v["masses"]);
    let n = masses.len();
    ChainSystem::new(masses, flat(&v["stiffness"]), flat(&v["damping"]), vec![0.0; n], 1.0).unwrap()
}

fn kind(name: &str) -> Input {
    match name {
        "FORCE_ONE" => Input::ForceOne,
        "FORCE_ALL" => Input::ForceAll,
        _ => Input::Base,
    }
}

fn quantity(name: &str) -> Quantity {
    match name {
        "DISPLACEMENT" => Quantity::Displacement,
        "SPRING" => Quantity::Spring,
        _ => Quantity::Acceleration,
    }
}

fn check(what: &str, live: &LiveRandom, want: &Value, steps: Option<usize>) {
    let w = |k: &str| &want[k];
    match steps {
        Some(n) => assert_eq!(n as f64, number(w("steps")), "{what}: steps"),
        None => assert!(w("steps").is_null(), "{what}: steps"),
    }
    let scalar = |name: &str, got: f64, want: &Value| close(&format!("{what}: {name}"), &[got], &[number(want)], RTOL);
    scalar("t", live.t, w("t"));
    scalar("h", live.step_size(), w("h"));
    scalar("dropped", live.dropped, w("dropped"));
    scalar("started", live.started, w("started"));
    close(&format!("{what}: x"), &live.x, &flat(w("x")), RTOL);
    scalar("energy", live.energy(), w("energy"));
    let jumps = w("jumps").as_array().unwrap();
    assert_eq!(live.jumps.len(), jumps.len(), "{what}: jumps");
    for (j, want) in live.jumps.iter().zip(jumps) {
        scalar("a jump's t", j.t, &want[0]);
        scalar("a jump's energy", j.energy, &want[1]);
        assert_eq!(j.cause, want[2].as_str().unwrap());
    }
    assert_eq!(live.trace.len() as f64, number(w("trace")), "{what}: the trace");
    if !live.trace.is_empty() {
        close(
            &format!("{what}: the trace's last"),
            live.trace.row(live.trace.len() - 1),
            &flat(w("trace_last")),
            RTOL,
        );
    }
    assert_eq!(live.block as f64, number(w("block")), "{what}: block");
    scalar("fs", live.fs(), w("fs"));
    assert_eq!(live.blocks as f64, number(w("blocks")), "{what}: blocks");
    scalar("filled", live.filled(), w("filled"));
    match live.spectrum() {
        Some(s) => close(&format!("{what}: PSD"), &s.psd, &flat(w("psd")), RTOL),
        None => assert!(w("psd").is_null(), "{what}: a spectrum"),
    }
    scalar("rms", live.rms(), w("rms"));
    let history = w("rms_history");
    assert_eq!(
        live.rms_history.len() as f64,
        number(&history[0]),
        "{what}: the running RMS"
    );
    if let Some((t, r)) = live.rms_history.back() {
        close(
            &format!("{what}: the running RMS's last"),
            &[*t, *r],
            &flat(&history[1]),
            RTOL,
        );
    }
    let st = live.statistics();
    let ws = w("statistics");
    for (name, got) in [
        ("duration", st.duration),
        ("rms", st.rms),
        ("skewness", st.skewness),
        ("kurtosis", st.kurtosis),
        ("nu0", st.nu0),
        ("nu_peak", st.nu_peak),
    ] {
        scalar(name, got, &ws[name]);
    }
    assert_eq!(st.steps as f64, number(&ws["steps"]), "{what}: counted steps");
    assert_eq!(st.peaks as f64, number(&ws["peaks"]), "{what}: peaks");
    close(
        &format!("{what}: exceedance"),
        &st.exceedance,
        &flat(&ws["exceedance"]),
        RTOL,
    );
    close(&format!("{what}: density"), &st.density, &flat(&ws["density"]), RTOL);
    close(
        &format!("{what}: peak density"),
        &st.peak_density,
        &flat(&ws["peak_density"]),
        RTOL,
    );
    close(&format!("{what}: maxima"), &st.maxima, &flat(&ws["maxima"]), RTOL);
    let p = flat(w("prediction"));
    scalar("the exact RMS", live.prediction.rms(), &Value::from(p[0]));
    scalar("Miles' RMS", live.prediction.miles_rms(), &Value::from(p[1]));
    let r = live.rice;
    close(
        &format!("{what}: Rice"),
        &[r.sigma, r.nu0, r.nu_peak, r.delta],
        &flat(w("rice")),
        RTOL,
    );
    let (forces, base) = live.acting();
    let acting = w("acting");
    close(&format!("{what}: forces"), &forces, &flat(&acting[0]), RTOL);
    assert_eq!(base, number(&acting[1]), "{what}: the base's acceleration");
}

#[test]
fn the_scripts_step_as_the_pythons() {
    let fx = fixture();
    for (name, script) in fx["scripts"].as_object().unwrap() {
        let setup = &script["setup"];
        let i = &setup["input"];
        let inp = RandomInput {
            kind: kind(i["kind"].as_str().unwrap()),
            level: number(&i["level"]),
            f_lo: number(&i["f_lo"]),
            f_hi: number(&i["f_hi"]),
            mass: i["mass"].as_u64().unwrap() as usize,
            ..RandomInput::default()
        };
        let block = setup.get("block").map(|b| b.as_u64().unwrap() as usize);
        let stretch = setup.get("stretch").map_or(STRETCH, number);
        let mut live = LiveRandom::new(&chain(&script["chain"]), Some(inp), None, block, stretch, 1);
        let x0 = flat(&script["x0"]);
        live.x[..x0.len()].copy_from_slice(&x0);
        live.knots.rms = 0.0;
        let checkpoints = script["checkpoints"].as_array().unwrap();
        check(&format!("{name}, new"), &live, &checkpoints[0], None);
        for (k, want) in checkpoints[1..].iter().enumerate() {
            let op = want["op"].as_array().unwrap();
            let mut n = None;
            match op[0].as_str().unwrap() {
                "advance" => {
                    let most = op.get(2).map_or(MAX_STEPS, |m| m.as_u64().unwrap() as usize);
                    n = Some(live.advance(number(&op[1]), most));
                }
                "output" => live.set_output(&Output {
                    quantity: quantity(op[1].as_str().unwrap()),
                    index: op[2].as_u64().unwrap() as usize,
                }),
                "block" => live.set_block(op[1].as_u64().unwrap() as usize),
                "stretch" => live.set_stretch(number(&op[1])),
                "chain" => {
                    let masses = flat(&op[1]);
                    let n = masses.len();
                    live.set_system(&ChainSystem::new(masses, flat(&op[2]), flat(&op[3]), vec![0.0; n], 1.0).unwrap())
                }
                "input" => live.set_input(&RandomInput {
                    kind: kind(op[1].as_str().unwrap()),
                    level: number(&op[2]),
                    f_lo: number(&op[3]),
                    f_hi: number(&op[4]),
                    mass: op.get(5).map_or(0, |m| m.as_u64().unwrap() as usize),
                    ..RandomInput::default()
                }),
                "settle" => live.settle(),
                "kick" => {
                    let x = flat(&op[1]);
                    live.x[..x.len()].copy_from_slice(&x);
                }
                other => panic!("an op: {other}"),
            }
            live.knots.rms = 0.0; // a reset or a new input draws again: silenced, as the Python's
            check(&format!("{name}, op {} {:?}", k + 1, op[0]), &live, want, n);
        }
    }
}

fn uniform() -> ChainSystem {
    ChainSystem::new(vec![1.0; 4], vec![400.0; 4], vec![2.0; 4], vec![0.0; 4], 1.0).unwrap()
}

const BASE: RandomInput = RandomInput {
    kind: Input::Base,
    level: 0.01,
    f_lo: 0.5,
    f_hi: 10.0,
    mass: 0,
    edges: 0,
    step: 0.0,
};

fn run(live: &mut LiveRandom, seconds: usize) {
    for _ in 0..seconds {
        live.advance(1.0, MAX_STEPS);
    }
}

#[test]
fn a_runs_rms_and_psd_are_the_exact_ones() {
    let force = RandomInput {
        kind: Input::ForceOne,
        level: 1.0,
        f_lo: 0.0,
        mass: 3,
        ..BASE
    };
    for (inp, out) in [
        (
            BASE,
            Output {
                quantity: Quantity::Acceleration,
                index: 3,
            },
        ),
        (
            force,
            Output {
                quantity: Quantity::Spring,
                index: 0,
            },
        ),
    ] {
        let mut live = LiveRandom::new(&uniform(), Some(inp), Some(out), None, STRETCH, 3);
        live.settle();
        run(&mut live, 2000);
        let p = live.prediction.clone();
        let got = live.statistics().rms;
        assert!(
            (got / p.rms() - 1.0).abs() < 3.0 * rms_scatter(&p, 2000.0),
            "{:?}: RMS {got}, the exact {}",
            inp.kind,
            p.rms()
        );
        let s = live.spectrum().expect("blocks");
        assert!(s.blocks >= 10);
        let area: f64 = s.psd.iter().sum::<f64>() * s.df;
        assert!(
            (area.sqrt() / p.rms() - 1.0).abs() < 0.06,
            "{:?}: the PSD's area",
            inp.kind
        );
    }
}

#[test]
fn a_runs_statistics_match_rice() {
    let out = Output {
        quantity: Quantity::Spring,
        index: 0,
    };
    let mut live = LiveRandom::new(&uniform(), Some(BASE), Some(out), None, 20.0, 5);
    live.settle();
    run(&mut live, 3000);
    let (st, r) = (live.statistics(), live.rice);
    let scale = r.sigma / st.rms;
    for (frac, k) in st.exceedance.iter().zip(LEVELS) {
        assert!(
            (frac - gaussian_exceedance(k * scale)).abs() < 0.01 * k,
            "beyond {k}σ: {frac}"
        );
    }
    assert!(
        st.skewness.abs() < 0.1 && (st.kurtosis - 3.0).abs() < 0.25,
        "{} {}",
        st.skewness,
        st.kurtosis
    );
    for (i, d) in st.density.iter().enumerate() {
        let c = 0.5 * (st.bins[i] + st.bins[i + 1]) * scale;
        let gaussian = (-0.5 * c * c).exp() / (2.0 * std::f64::consts::PI).sqrt() * scale;
        assert!((d - gaussian).abs() < 0.04, "density at {c}: {d} against {gaussian}");
    }
    assert!((st.nu0 / r.nu0 - 1.0).abs() < 0.04 && (st.nu_peak / r.nu_peak - 1.0).abs() < 0.06);
    let centers: Vec<f64> = (0..st.peak_density.len())
        .map(|i| 0.5 * (st.peak_bins[i] + st.peak_bins[i + 1]) * scale)
        .collect();
    for (d, want) in st.peak_density.iter().zip(peak_pdf(&centers, r.alpha())) {
        assert!(
            (d - want * scale).abs() < 0.1,
            "peak density {d} against {}",
            want * scale
        );
    }
    assert_eq!(st.maxima.len(), 150);
    let mean = st.maxima.iter().sum::<f64>() / st.maxima.len() as f64 * scale;
    assert!(
        (mean / r.clumped_peak_factor(20.0) - 1.0).abs() < 0.05,
        "the largest: {mean}"
    );
}

#[test]
fn the_same_seed_runs_the_same() {
    let mut a = LiveRandom::new(&uniform(), None, None, None, STRETCH, 9);
    let mut b = LiveRandom::new(&uniform(), None, None, None, STRETCH, 9);
    let mut c = LiveRandom::new(&uniform(), None, None, None, STRETCH, 10);
    for live in [&mut a, &mut b, &mut c] {
        run(live, 5);
    }
    assert_eq!(a.trace.y, b.trace.y);
    assert_ne!(a.trace.y, c.trace.y);
}

#[test]
fn the_live_changes_keep_what_they_must() {
    let mut live = LiveRandom::new(&uniform(), Some(BASE), None, Some(256), STRETCH, 1);
    run(&mut live, 30);
    let n = 4;
    let (x, before, t) = (live.x.clone(), live.energy(), live.t);
    let heavier = ChainSystem::new(
        vec![1.0, 1.0, 1.0, 2.0],
        vec![400.0; 4],
        vec![2.0; 4],
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    live.set_system(&heavier);
    assert!((live.x[2 * n - 1] - x[2 * n - 1] / 2.0).abs() < 1e-15, "m v kept");
    assert_eq!(live.x[..2 * n - 1], x[..2 * n - 1]);
    let jump = live.jumps.last().unwrap().energy;
    assert!((jump - (live.energy() - before)).abs() < 1e-12 && jump < 0.0);
    assert!(live.t == t && live.statistics().steps == 0 && live.blocks == 0);
    live.set_system(&heavier);
    assert_eq!(live.jumps.len(), 1, "no change, nothing booked");

    let x = live.x.clone();
    let stretch = x[0] - x[2 * n];
    let stiffer = ChainSystem::new(
        vec![1.0, 1.0, 1.0, 2.0],
        vec![800.0, 400.0, 400.0, 400.0],
        vec![2.0; 4],
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    live.set_system(&stiffer);
    assert_eq!(live.x, x);
    assert!((live.jumps.last().unwrap().energy - 0.5 * 400.0 * stretch * stretch).abs() < 1e-12);

    run(&mut live, 5);
    let x = live.x.clone();
    live.set_input(&RandomInput {
        level: 0.02,
        f_hi: 8.0,
        ..BASE
    }); // the same filters, new corners
    assert_eq!(live.x, x);
    run(&mut live, 3);
    let xg = live.x[2 * n];
    live.set_input(&RandomInput {
        kind: Input::ForceOne,
        f_lo: 0.0,
        mass: 3,
        level: 1.0,
        ..BASE
    });
    assert!(
        live.x[2 * n] == xg && live.x[2 * n + 1] == 0.0,
        "the base stops where it is"
    );
    run(&mut live, 3);
    assert_eq!(live.x[2 * n], xg);

    assert!(live.blocks > 0 || live.statistics().steps > 0);
    live.set_block(512);
    assert!(
        live.blocks == 0 && live.statistics().steps > 0,
        "the analyzer anew, the statistics kept"
    );
    live.set_stretch(1.0);
    assert!(live.statistics().maxima.is_empty() && live.statistics().steps > 0);

    let three = ChainSystem::new(vec![1.0; 3], vec![400.0; 3], vec![2.0; 3], vec![0.0; 3], 1.0).unwrap();
    live.set_system(&three);
    assert!(live.t == 0.0 && live.n() == 3);
    assert!(
        live.input.mass == 2 && live.output.index == 2,
        "what pointed past the end, at its end"
    );
}

#[test]
fn settled_it_starts_stationary_and_the_rms_is_kept_every_half_second() {
    let mut live = LiveRandom::new(&uniform(), Some(BASE), None, None, STRETCH, 2);
    live.settle();
    assert!(live.t == 0.0 && live.statistics().steps == 0 && live.energy() > 0.0 && live.x[8] == 0.0);
    run(&mut live, 10);
    let t: Vec<f64> = live.rms_history.iter().map(|p| p.0).collect();
    assert_eq!(t.len(), 20);
    for (i, ti) in t.iter().enumerate() {
        assert!((ti - 0.5 * (i + 1) as f64).abs() < 1e-9);
    }
    assert!(shaped(&BASE).checked().is_ok());
    assert!(
        shaped(&RandomInput { f_lo: 0.0, ..BASE }).checked().is_err(),
        "a base shaken down to 0 Hz wanders off"
    );
}
