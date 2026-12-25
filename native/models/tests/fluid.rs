//! Fluid–structure's core and live run against the Python's (`tests/golden/fluid.json` and `live_fluid.json`;
//! `tests/golden.py`'s `fluid` and `live_fluid` say what they hold): added masses open and walled, the flow about a
//! body, a tank's modes, a tuned liquid damper and Den Hartog's tuning; and the live cylinder and tank scripted
//! through what the reader does, with what its tabs measure.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::added_mass::{AIR, Body, Shape, WATER, flow, wet_frequency};
use vib_models::live_fluid::{
    Excitation, Hold, Kind, LiveFluid, Mode, N_COLUMNS, Params, added_point, dwell, energy_view, free_body, ring,
    slosh_point, surface,
};
use vib_models::sloshing::{
    Damper, Structure, Tank, damper_response, den_hartog, effective_mass, loaded_frequency, mass_ratio, peak,
    response_band, rigid_mass, slosh_frequency, slosh_mass, slosh_omega, wavenumber,
};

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
fn added_masses_open_and_walled() {
    let g = fixture("fluid.json");
    let bodies = &g["cases"]["bodies"]["outputs"];
    for shape in [Shape::Sphere, Shape::Cylinder] {
        for (outer, text) in [(f64::INFINITY, "inf"), (0.08, "0.08"), (0.051, "0.051")] {
            let b = Body {
                shape,
                radius: 0.05,
                density: 2700.0,
                fluid: WATER,
                outer,
            };
            let name = format!("{} {text}", if shape == Shape::Sphere { "SPHERE" } else { "CYLINDER" });
            close(
                &name,
                &[b.volume(), b.mass(), b.coefficient(), b.added_mass()],
                &bodies[&name],
                FIGURES,
            );
        }
    }
    let wet = &g["cases"]["wet"]["outputs"];
    close(
        "wet",
        &[wet_frequency(2.0, 10.0, 3.0), wet_frequency(5.0, 1.0, 0.0)],
        wet,
        FIGURES,
    );
}

#[test]
fn the_flow_about_a_body() {
    let g = fixture("fluid.json");
    let case = &g["cases"]["flow"];
    let x = flat(&case["inputs"]["x"]);
    let want = &case["outputs"];
    let walled = Body {
        outer: 0.1,
        ..Body::default()
    };
    let sphere = Body {
        shape: Shape::Sphere,
        ..Body::default()
    };
    for (what, body, w) in [("walled", walled, want), ("sphere", sphere, &want["sphere"])] {
        let f = flow(&body, &x, &x);
        for (name, field) in [
            ("u", &f.u),
            ("v", &f.v),
            ("stream", &f.stream),
            ("contours", &f.contours),
        ] {
            let got: Vec<f64> = field.iter().flatten().copied().collect();
            close(&format!("{what}: {name}"), &got, &w[name], FIGURES);
        }
    }
}

#[test]
fn a_tanks_modes() {
    let g = fixture("fluid.json");
    let want = &g["cases"]["tanks"]["outputs"];
    for (l, h, b, name) in [
        (1.0, 0.5, 1.0, "1.0 0.5 1.0"),
        (2.0, 0.4, 2.0, "2.0 0.4 2.0"),
        (1.0, 0.05, 0.5, "1.0 0.05 0.5"),
        (1.0, 3.0, 1.0, "1.0 3.0 1.0"),
    ] {
        let t = Tank::new(l, h, b);
        let w = &want[name];
        let n = 1..8;
        close(&format!("{name}: liquid"), &[t.liquid_mass()], &w["liquid"], FIGURES);
        close(
            &format!("{name}: k"),
            &n.clone().map(|n| wavenumber(&t, n)).collect::<Vec<_>>(),
            &w["k"],
            FIGURES,
        );
        close(
            &format!("{name}: omega"),
            &n.clone().map(|n| slosh_omega(&t, n)).collect::<Vec<_>>(),
            &w["omega"],
            FIGURES,
        );
        close(&format!("{name}: f1"), &[slosh_frequency(&t, 1)], &w["f1"], FIGURES);
        close(
            &format!("{name}: m"),
            &n.map(|n| slosh_mass(&t, n)).collect::<Vec<_>>(),
            &w["m"],
            FIGURES,
        );
        close(&format!("{name}: rigid"), &[rigid_mass(&t)], &w["rigid"], FIGURES);
        let e = effective_mass(&t, &[0.0, 0.3, 0.6, 2.0], 0.02, 50);
        complex_close(&format!("{name}: effective"), &e, &w["effective"], FIGURES);
    }
}

#[test]
fn a_tuned_liquid_damper() {
    let g = fixture("fluid.json");
    let want = &g["cases"]["dampers"]["outputs"];
    let s = Structure::default();
    for (depth, count, zeta, name) in [
        (0.4, 1, 0.05, "0.4 1 0.05"),
        (0.2, 3, 0.1, "0.2 3 0.1"),
        (0.6, 1, 0.005, "0.6 1 0.005"),
    ] {
        let d = Damper::new(Tank::new(2.0, depth, 2.0), count, zeta);
        let w = &want[name];
        close(&format!("{name}: masses"), &d.masses(), &w["masses"], FIGURES);
        close(&format!("{name}: omegas"), &d.omegas(), &w["omegas"], FIGURES);
        close(
            &format!("{name}: rigid, liquid, mu, loaded"),
            &[d.rigid(), d.liquid(), mass_ratio(&s, &d), loaded_frequency(&s, &d)],
            &Value::from(vec![
                w["rigid"].clone(),
                w["liquid"].clone(),
                w["mu"].clone(),
                w["loaded"].clone(),
            ]),
            FIGURES,
        );
        let f = response_band(&s, 40);
        close(&format!("{name}: band"), &f, &w["band"], FIGURES);
        complex_close(
            &format!("{name}: response"),
            &damper_response(&s, Some(&d), &f),
            &w["response"],
            FIGURES,
        );
        close(
            &format!("{name}: peak"),
            &[peak(&s, Some(&d), 300)],
            &w["peak"],
            FIGURES,
        );
    }
    let alone = &g["cases"]["alone"]["outputs"];
    let f = response_band(&s, 40);
    complex_close("alone", &damper_response(&s, None, &f), &alone["response"], FIGURES);
    close("alone: peak", &[peak(&s, None, 300)], &alone["peak"], FIGURES);
    let dh: Vec<f64> = [0.01, 0.05, 0.2]
        .iter()
        .flat_map(|mu| {
            let (a, b, c) = den_hartog(*mu);
            [a, b, c]
        })
        .collect();
    close("den hartog", &dh, &g["cases"]["den_hartog"]["outputs"], FIGURES);
}

// ------------------------------------------------------------------ the live run

fn check(live: &LiveFluid, want: &Value) {
    let op = want["op"].as_str().unwrap();
    let w = |k: &str| &want[k];
    close(&format!("{op}: t"), &[live.t], w("t"), FIGURES);
    // the state mixes meters and the sloshing masses' displacements: each on the largest's scale, the velocities too
    let n = live.system.n();
    let want_z = flat(w("z"));
    assert_eq!(live.z.len(), want_z.len(), "{op}: state");
    for (part, range) in [("q", 0..n), ("q̇", n..2 * n)] {
        close(
            &format!("{op}: {part}"),
            &live.z[range.clone()],
            &Value::from(want_z[range].to_vec()),
            RUN,
        );
    }
    near(&format!("{op}: x"), live.x(), w("x"), RUN, 1e-4);
    near(&format!("{op}: v"), live.v(), w("v"), RUN, 1e-3);
    near(&format!("{op}: wall"), live.wall(), w("wall"), RUN, 1e-4);
    close(&format!("{op}: heights"), &live.heights(), w("heights"), RUN);
    near(&format!("{op}: force"), live.force_now(), w("force"), RUN, 1e-2);
    near(&format!("{op}: walls"), live.walls_now(), w("walls"), RUN, 1.0);
    close(&format!("{op}: h"), &[live.step_size()], w("h"), FIGURES);
    close(
        &format!("{op}: changed_at"),
        &[live.changed_at],
        w("changed_at"),
        FIGURES,
    );
    close(&format!("{op}: edits"), &live.edits, w("edits"), FIGURES);
    assert_eq!(live.record.len() as f64, number(w("records")), "{op}: records");
    assert_eq!(
        (live.record.len() - live.since_change()) as f64,
        number(w("since")),
        "{op}: since"
    );
    let last: Vec<f64> = live.record.rows.back().map(|r| r.to_vec()).unwrap_or_default();
    let want_last = flat(w("last"));
    assert_eq!(last.len(), want_last.len(), "{op}: last row");
    // the row mixes meters, newtons and joules: each on its own scale, the books on the largest book's
    let book = want_last.iter().skip(8).fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
    for (i, (g, ww)) in last.iter().zip(&want_last).enumerate() {
        let scale = if (8..N_COLUMNS - 1).contains(&i) {
            book
        } else {
            ww.abs().max(1e-6)
        };
        assert!((g - ww).abs() <= RUN * scale, "{op}: last[{i}]: {g}, the Python's {ww}");
    }
    let b = &live.books;
    let books = w("books");
    let got = [
        b.work,
        b.dissipated,
        b.spring_work,
        b.capture_loss,
        b.carried_off,
        b.refill,
        b.released,
    ];
    let names = [
        "work",
        "dissipated",
        "spring_work",
        "capture_loss",
        "carried_off",
        "refill",
        "released",
    ];
    let largest = names
        .iter()
        .fold(0.0f64, |m, k| m.max(number(&books[k]).abs()))
        .max(1e-12);
    for (g, k) in got.iter().zip(names) {
        let ww = number(&books[k]);
        assert!(
            (g - ww).abs() <= RUN * largest,
            "{op}: book {k}: {g}, the Python's {ww}"
        );
    }
    let (kinetic, potential) = live.stored();
    close(&format!("{op}: stored"), &[kinetic, potential], w("stored"), RUN);
    match (ring(live), w("ring")) {
        (None, Value::Null) => {}
        (Some(r), want) => close(&format!("{op}: ring"), &[r.natural_hz, r.zeta], want, 1e-6),
        (None, want) => panic!("{op}: no ring, the Python's {want}"),
    }
    match (added_point(live), w("added")) {
        (None, Value::Null) => {}
        (Some(a), want) => {
            let want = flat(want);
            close(&format!("{op}: added hz"), &[a.natural_hz], &Value::from(want[0]), 1e-6);
            // the added mass is the small difference of two masses: on the dry mass's scale
            let m = live.params.mass();
            assert!(
                (a.added - want[1]).abs() <= 1e-5 * m,
                "{op}: added {}, the Python's {}",
                a.added,
                want[1]
            );
            close(
                &format!("{op}: ratios"),
                &[a.frequency_ratio(), a.density_ratio()],
                &Value::from(vec![want[3], want[4]]),
                1e-6,
            );
        }
        (None, want) => panic!("{op}: no added point, the Python's {want}"),
    }
    match (slosh_point(live), w("slosh")) {
        (None, Value::Null) => {}
        (Some(s), want) => close(&format!("{op}: slosh"), &[s.natural_hz, s.ratio()], want, 1e-6),
        (None, want) => panic!("{op}: no slosh point, the Python's {want}"),
    }
    match (dwell(live), w("dwell")) {
        (None, Value::Null) => {}
        (Some(d), want) => close(&format!("{op}: dwell"), &[d.freq_hz, d.ratio], want, 1e-6),
        (None, want) => panic!("{op}: no dwell, the Python's {want}"),
    }
    let (xs, eta) = surface(&live.params, &live.heights(), 9);
    close(&format!("{op}: surface x"), &xs, &w("surface")[0], FIGURES);
    close(&format!("{op}: surface"), &eta, &w("surface")[1], RUN);
    let fb = free_body(live, None);
    let rows = w("free_body").as_array().unwrap();
    assert_eq!(fb.arrows.len() + 1, rows.len(), "{op}: free body rows");
    let largest = rows.iter().fold(0.0f64, |m, r| m.max(number(&r[1]).abs())).max(1e-300);
    for (a, r) in fb.arrows.iter().chain([&fb.net]).zip(rows) {
        assert_eq!(a.name, r[0].as_str().unwrap(), "{op}: free body");
        let ww = number(&r[1]);
        assert!(
            (a.value - ww).abs() <= RUN * largest,
            "{op}: {}: {}, the Python's {ww}",
            a.name,
            a.value
        );
    }
    close(&format!("{op}: scale"), &[fb.scale], &rows[rows.len() - 1][2], RUN);
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<[f64; N_COLUMNS]> = live.record.rows.iter().copied().collect();
    match (energy_view(&t, &rows), w("energy")) {
        (None, Value::Null) => {}
        (Some(ev), want) => {
            let want = want.as_array().unwrap();
            let largest = want
                .iter()
                .filter(|w| w.is_array())
                .fold(0.0f64, |m, w| m.max(number(&w[1]).abs()))
                .max(1e-300);
            for (r, wr) in ev.rows.iter().zip(want) {
                assert_eq!(r.name, wr[0].as_str().unwrap(), "{op}: ledger");
                let ww = number(&wr[1]);
                assert!(
                    (r.value - ww).abs() <= RUN * largest,
                    "{op}: {}: {}, the Python's {ww}",
                    r.name,
                    r.value
                );
            }
            assert_eq!(ev.rows.len() + 1, want.len(), "{op}: ledger rows");
        }
        (None, want) => panic!("{op}: no books, the Python's {want}"),
    }
}

fn run(live: &mut LiveFluid, seconds: f64, chunk: f64) {
    for _ in 0..(seconds / chunk).round() as usize {
        live.advance(chunk);
    }
}

fn script(name: &str) -> Vec<Value> {
    fixture("live_fluid.json")["cases"][name]["outputs"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn the_cylinder_plucked_changed_and_driven() {
    let want = script("cylinder");
    let mut it = want.iter();
    let mut live = LiveFluid::default();
    check(&live, it.next().unwrap());
    live.hold(Hold::Body, 0.01);
    check(&live, it.next().unwrap());
    live.let_go();
    run(&mut live, 3.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        gap_ratio: 1.5,
        ..live.params
    });
    run(&mut live, 3.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        gap_ratio: f64::INFINITY,
        fluid: AIR,
        ..live.params
    });
    check(&live, it.next().unwrap());
    run(&mut live, 3.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        density: 12000.0,
        stiffness: 2e4,
        ..live.params
    });
    run(&mut live, 2.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        density: 3000.0,
        damping: 20.0,
        ..live.params
    });
    run(&mut live, 2.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_excitation(Excitation {
        mode: Mode::Drive,
        force: 50.0,
        freq_hz: 2.0,
    });
    run(&mut live, 4.0, 0.5);
    check(&live, it.next().unwrap());
    live.reset();
    check(&live, it.next().unwrap());
    assert!(it.next().is_none(), "every step checked");
}

#[test]
fn the_held_tank_sloshing() {
    let want = script("tank held");
    let mut it = want.iter();
    let mut live = LiveFluid::new(
        Params {
            body: Kind::TankHeld,
            ..Params::default()
        },
        Excitation::default(),
        200_000,
    );
    live.hold(Hold::Surface, 0.02);
    check(&live, it.next().unwrap());
    live.let_go();
    run(&mut live, 12.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        depth: 0.2,
        ..live.params
    });
    run(&mut live, 20.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        screens: 0.15,
        breadth: 1.0,
        ..live.params
    });
    run(&mut live, 4.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_excitation(Excitation {
        mode: Mode::Drive,
        ..Excitation::default()
    });
    run(&mut live, 1.0, 0.5);
    check(&live, it.next().unwrap());
    assert!(it.next().is_none(), "every step checked");
}

#[test]
fn the_tank_on_its_structure() {
    let want = script("tank on");
    let mut it = want.iter();
    let mut live = LiveFluid::new(
        Params {
            body: Kind::TankOn,
            ..Params::default()
        },
        Excitation {
            mode: Mode::Drive,
            force: 500.0,
            freq_hz: 0.45,
        },
        200_000,
    );
    run(&mut live, 120.0, 2.0);
    check(&live, it.next().unwrap());
    run(&mut live, 120.0, 2.0);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        structure_mass: 14000.0,
        ..live.params
    });
    run(&mut live, 4.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        structure_mass: 8000.0,
        structure_hz: 0.6,
        depth: 0.3,
        ..live.params
    });
    run(&mut live, 4.0, 0.5);
    check(&live, it.next().unwrap());
    live.hold(Hold::Body, 0.05);
    check(&live, it.next().unwrap());
    live.hold(Hold::Surface, 0.03);
    check(&live, it.next().unwrap());
    live.let_go();
    live.set_excitation(Excitation::default());
    run(&mut live, 20.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        depth: 0.0,
        ..live.params
    });
    run(&mut live, 4.0, 0.5);
    check(&live, it.next().unwrap());
    live.set_params(Params {
        body: Kind::Cylinder,
        ..live.params
    });
    check(&live, it.next().unwrap());
    assert!(it.next().is_none(), "every step checked");
}
