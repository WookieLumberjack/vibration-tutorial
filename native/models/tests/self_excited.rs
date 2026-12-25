//! Self-excited vibration's core and live run against the Python's (`tests/golden/self_excited.json` and
//! `live_self.json`; `tests/golden.py`'s `self_excited` and `live_self` say what they hold): the belt's friction and
//! onset, galloping's net power and branches, the wing's poles, modes and flutter speed; and each live body scripted
//! through what the reader does, with what its tabs measure.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_self::{
    Body, LiveSelf, N_COLUMNS, Params, amplitude_point, cycles, defaults, energy_view, free_body, onset_point,
};
use vib_models::self_excited::{Belt, Flutter, Galloping, VanDerPol, Viv, force_coefficient, galloping_branches};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // thousands of exact steps, against NumPy's matrix exponential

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

/// A complex array as plain gives it, `{"re": [...], "im": [...]}`.
fn complex_close(what: &str, got: &[faer::c64], want: &Value, rtol: f64) {
    let re: Vec<f64> = got.iter().map(|z| z.re).collect();
    let im: Vec<f64> = got.iter().map(|z| z.im).collect();
    // both parts on the larger part's scale
    let both: Vec<f64> = re.iter().chain(&im).copied().collect();
    let want_both = Value::from([flat(&want["re"]), flat(&want["im"])].concat());
    close(what, &both, &want_both, rtol);
}

// ------------------------------------------------------------------ the core

#[test]
fn the_belt_galloping_and_lock_in() {
    let g = fixture("self_excited.json");
    let c = &g["cases"];
    for v in [0.05, 0.1, 0.2, 0.3] {
        let b = Belt {
            speed: v,
            ..Belt::default()
        };
        let got = [
            b.normal(),
            b.mu(v),
            b.friction(v),
            b.friction(-v),
            b.friction(0.0),
            b.rest(),
            b.slope(),
            b.zeta(),
            b.onset(),
        ];
        close(
            &format!("belt {v}"),
            &got,
            &c["belt"]["outputs"][v.to_string()],
            FIGURES,
        );
    }
    let damped = Belt {
        damping: 40.0,
        ..Belt::default()
    };
    close(
        "belt damped",
        &[damped.onset()],
        &c["belt"]["outputs"]["damped"],
        FIGURES,
    );
    let gal = Galloping::default();
    let w = &c["galloping"]["outputs"];
    close("onset", &[gal.onset()], &w["onset"], FIGURES);
    let force: Vec<f64> = [0.0, 0.05, 0.1, 0.3].iter().map(|a| force_coefficient(*a)).collect();
    close("force", &force, &w["force"], FIGURES);
    for (i, u) in [0.0, 3.0, 6.0, 10.0].iter().enumerate() {
        let net: Vec<f64> = [0.01, 0.05, 0.1].iter().map(|a| gal.net_power(*a, *u)).collect();
        close(&format!("net {u}"), &net, &w["net"][i], FIGURES);
    }
    let speeds: Vec<f64> = (0..24).map(|i| 0.5 + i as f64 * (11.5 / 23.0)).collect();
    let branches = galloping_branches(&gal, &speeds, None);
    let want = w["branches"].as_array().unwrap();
    assert_eq!(branches.len(), want.len(), "branches");
    for (i, (b, wb)) in branches.iter().zip(want).enumerate() {
        assert_eq!(b.stable, wb[0].as_bool().unwrap(), "branch {i}: stable");
        close(&format!("branch {i}"), &b.amplitude, &wb[1], 1e-6);
    }
    let vdp = VanDerPol {
        freq_hz: 1.0,
        eps: 0.2,
        x_ref: 0.01,
    };
    let amps: Vec<f64> = [-0.1, 0.2, 0.5].iter().map(|e| vdp.theory_amplitude(*e)).collect();
    close("vdp", &amps, &c["vdp"]["outputs"], FIGURES);
    close(
        "viv",
        &[Viv::new(0.05, 1.0).lock_in_at()],
        &c["viv"]["outputs"],
        FIGURES,
    );
}

#[test]
fn the_wing_flutters_where_its_modes_meet() {
    let g = fixture("self_excited.json");
    let w = &g["cases"]["flutter"]["outputs"];
    let cases = [
        ("steady", Flutter::default()),
        (
            "quasi",
            Flutter {
                quasi_steady: true,
                ..Flutter::default()
            },
        ),
        (
            "pitch damped",
            Flutter {
                pitch_zeta: Some(0.03),
                e: 0.1,
                ..Flutter::default()
            },
        ),
    ];
    let speeds: Vec<f64> = (0..41).map(|i| i as f64).collect();
    for (name, f) in cases {
        let want = &w[name];
        for (i, u) in [0.0, 10.0, 20.0].iter().enumerate() {
            complex_close(&format!("{name}: poles at {u}"), &f.poles(*u), &want["poles"][i], 1e-9);
        }
        let (fs, zs) = f.modes(&speeds);
        let fs: Vec<f64> = fs.iter().flatten().copied().collect();
        let zs: Vec<f64> = zs.iter().flatten().copied().collect();
        close(&format!("{name}: f"), &fs, &want["f"], 1e-9);
        close(&format!("{name}: zeta"), &zs, &want["zeta"], 1e-8);
        close(
            &format!("{name}: flutter"),
            &[f.flutter_speed(200.0)],
            &want["flutter"],
            1e-9,
        );
        close(
            &format!("{name}: divergence"),
            &[f.divergence_speed()],
            &want["divergence"],
            FIGURES,
        );
    }
}

// ------------------------------------------------------------------ the live run

fn compare(live: &LiveSelf, want: &Value, rtol: f64) {
    let op = want["op"].as_str().unwrap();
    let what = |s: &str| format!("{op}: {s}");
    near(&what("t"), live.t, &want["t"], FIGURES, 1.0);
    close(&what("z"), &live.z, &want["z"], rtol);
    assert_eq!(live.stuck, want["stuck"].as_bool().unwrap(), "{op}: stuck");
    match live.held {
        Some(x) => near(&what("held"), x, &want["held"], FIGURES, 1e-3),
        None => assert!(want["held"].is_null(), "{op}: held"),
    }
    near(&what("h"), live.step_size(), &want["h"], FIGURES, 0.0);
    near(&what("changed_at"), live.changed_at, &want["changed_at"], FIGURES, 1.0);
    close(&what("edits"), &live.edits, &want["edits"], FIGURES);
    assert_eq!(
        live.record.len() as u64,
        want["records"].as_u64().unwrap(),
        "{op}: records"
    );
    let last: Vec<f64> = live.record.rows.back().map(|r| r.to_vec()).unwrap_or_default();
    if !last.is_empty() {
        close(
            &what("last: motion"),
            &last[..6],
            &Value::from(flat(&want["last"])[..6].to_vec()),
            rtol,
        );
        close(
            &what("last: books"),
            &last[6..],
            &Value::from(flat(&want["last"])[6..].to_vec()),
            rtol,
        );
    }
    let cs = cycles(live);
    assert_eq!(cs.len() as u64, want["cycles"].as_u64().unwrap(), "{op}: cycles");
    if let Some(c) = cs.last() {
        close(
            &what("last cycle"),
            &[c.t, c.period, c.amplitude],
            &want["last_cycle"],
            rtol,
        );
    }
    match (onset_point(live), &want["onset"]) {
        (None, Value::Null) => {}
        (Some(o), w) if !w.is_null() => {
            close(&what("onset speed"), &[o.speed], &w[0], FIGURES);
            close(&what("onset f"), &o.freq_hz, &w[1], 1e-6);
            close(&what("onset zeta"), &o.zeta, &w[2], 1e-4);
        }
        (got, w) => panic!("{op}: onset {got:?}, the Python's {w}"),
    }
    match (amplitude_point(live), &want["amplitude"]) {
        (None, Value::Null) => {}
        (Some(a), w) if !w.is_null() => {
            close(&what("amplitude"), &[a.speed, a.amplitude, a.freq_hz], w, rtol);
        }
        (got, w) => panic!("{op}: amplitude {got:?}, the Python's {w}"),
    }
    let fb = free_body(live, None);
    let rows = want["free_body"].as_array().unwrap();
    assert_eq!(fb.arrows.len() + 1, rows.len(), "{op}: the free body's rows");
    for (a, w) in fb.arrows.iter().chain([&fb.net]).zip(rows) {
        assert_eq!(a.name, w[0].as_str().unwrap(), "{op}: a force's name");
    }
    let mut values: Vec<f64> = fb.arrows.iter().chain([&fb.net]).map(|a| a.value).collect();
    values.push(fb.scale);
    let want_values: Vec<f64> = rows
        .iter()
        .map(|r| number(&r[1]))
        .chain([number(&rows[rows.len() - 1][2])])
        .collect();
    close(&what("free body"), &values, &Value::from(want_values), rtol);
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<[f64; N_COLUMNS]> = live.record.rows.iter().copied().collect();
    match (energy_view(&t, &rows), &want["energy"]) {
        (None, Value::Null) => {}
        (Some(ev), w) => {
            let w = w.as_array().unwrap();
            let values: Vec<f64> = ev.rows.iter().map(|r| r.value).collect();
            let want_values: Vec<f64> = w[..w.len() - 1].iter().map(|r| number(&r[1])).collect();
            close(&what("energy"), &values, &Value::from(want_values), rtol);
        }
        (None, w) => panic!("{op}: no energy, the Python's {w}"),
    }
}

fn run(live: &mut LiveSelf, seconds: f64, chunk: f64) {
    for _ in 0..(seconds / chunk).round() as usize {
        live.advance(chunk);
    }
}

#[test]
fn the_belt_sticks_and_slips_as_the_python_does() {
    let g = fixture("live_self.json");
    let out = g["cases"]["belt"]["outputs"].as_array().unwrap();
    let mut live = LiveSelf::default();
    let rest = live.params.rest();
    let check = |live: &LiveSelf, i: usize| compare(live, &out[i], RUN);
    check(&live, 0);
    live.hold(rest + 0.00004);
    live.let_go();
    run(&mut live, 3.0, 0.5);
    check(&live, 1);
    run(&mut live, 20.0, 0.5);
    check(&live, 2);
    live.set_params(Params {
        mass: 1.3,
        ..live.params
    });
    check(&live, 3);
    run(&mut live, 2.0, 0.5);
    live.set_params(Params {
        mass: 1.0,
        stiffness: 500.0,
        ..live.params
    });
    check(&live, 4);
    run(&mut live, 2.0, 0.5);
    live.set_params(Params {
        speed: 0.3,
        ..live.params
    });
    run(&mut live, 15.0, 0.5);
    check(&live, 5);
    live.hold(0.02);
    check(&live, 6);
    live.advance(1.0);
    live.let_go();
    run(&mut live, 2.0, 0.5);
    check(&live, 7);
    live.reset();
    check(&live, 8);
}

#[test]
fn the_section_gallops_as_the_python_does() {
    let g = fixture("live_self.json");
    let out = g["cases"]["gallop"]["outputs"].as_array().unwrap();
    let mut live = LiveSelf::new(defaults(Body::Gallop), 200_000);
    live.hold(0.002);
    live.let_go();
    run(&mut live, 5.0, 0.5);
    compare(&live, &out[0], RUN);
    run(&mut live, 150.0, 0.5);
    compare(&live, &out[1], RUN);
    live.set_params(Params {
        speed: 3.0,
        ..live.params
    });
    run(&mut live, 30.0, 0.5);
    compare(&live, &out[2], RUN);
}

#[test]
fn the_cylinder_locks_in_as_the_python_does() {
    let g = fixture("live_self.json");
    let out = g["cases"]["viv"]["outputs"].as_array().unwrap();
    let mut live = LiveSelf::new(defaults(Body::Viv), 200_000);
    run(&mut live, 30.0, 0.5);
    compare(&live, &out[0], RUN);
    live.set_params(Params {
        speed: 0.4,
        ..live.params
    });
    run(&mut live, 30.0, 0.5);
    compare(&live, &out[1], RUN);
    live.set_params(Params {
        mass: 25.0,
        ..live.params
    });
    compare(&live, &out[2], RUN);
}

#[test]
fn the_wing_flutters_as_the_python_does() {
    let g = fixture("live_self.json");
    let out = g["cases"]["wing"]["outputs"].as_array().unwrap();
    let mut live = LiveSelf::new(defaults(Body::Wing), 200_000);
    live.hold(0.003);
    live.let_go();
    run(&mut live, 3.0, 0.5);
    compare(&live, &out[0], RUN);
    live.set_params(Params {
        speed: 25.0,
        ..live.params
    });
    run(&mut live, 20.0, 0.5);
    compare(&live, &out[1], RUN);
    live.set_params(Params {
        mass: 12.0,
        ..live.params
    });
    compare(&live, &out[2], RUN);
    run(&mut live, 1.0, 0.5);
    live.set_params(Params {
        mass: 9.0,
        x_cg: 0.1,
        ..live.params
    });
    compare(&live, &out[3], RUN);
    run(&mut live, 1.0, 0.5);
    compare(&live, &out[4], RUN);
}
