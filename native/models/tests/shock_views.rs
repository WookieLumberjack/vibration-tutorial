//! Shock and earthquakes' state and panels against the Python's (`tests/golden/shock_views.json`; `tests/golden.py`'s
//! `shock_views` says what it holds): the table picture, the free body, the trace, the dots, the readout and the
//! three tabs, through a half-sine's run, the row on a floor of a building on bearings, and an earthquake.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_shock::{LiveShock, MAX_STEPS, Records};
use vib_models::plot::Curve;
use vib_models::seismic::{RULES, building};
use vib_models::shock::Shape;
use vib_models::shock_trials::{ShockState, configure, fire, live, resolve};
use vib_models::shock_views::{
    Spot, TablePicture, building_view, design_view, dots, free_body, readout, spectrum_view, table_picture, trace,
};

const RTOL: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "shock_views.json",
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

/// Each value within `rtol` of the largest of `want` (at least the fixture's 10 figures), NaN where it's NaN.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    let rtol = rtol.max(1e-9);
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

fn one(what: &str, got: f64, want: &Value, rtol: f64) {
    if want.is_null() || want.as_str() == Some("nan") {
        assert!(got.is_nan(), "{what}: {got}, the Python's NaN");
        return;
    }
    close(what, &[got], &[number(want)], rtol);
}

fn curve(what: &str, got: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}: x"), &got.x, &flat(&want["x"]), rtol);
    close(&format!("{what}: y"), &got.y, &flat(&want["y"]), rtol);
}

/// `_sparse`: the length, every `every`th value, the last.
fn sparse(what: &str, got: &[f64], want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.len() as u64, want["n"].as_u64().unwrap(), "{what}: length");
    if got.is_empty() {
        return;
    }
    let mut mine: Vec<f64> = got.iter().step_by(every).copied().collect();
    mine.push(*got.last().unwrap());
    let mut all = flat(&want["every"]);
    all.push(number(&want["last"]));
    close(what, &mine, &all, rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn picture(what: &str, p: &TablePicture, want: &Value) {
    close(
        &format!("{what}: table"),
        &[p.table.0, p.table.1, p.table.2, p.table.3],
        &flat(&want["table"]),
        1e-12,
    );
    curve(&format!("{what}: floors"), &p.floors, &want["floors"], RTOL);
    curve(&format!("{what}: columns"), &p.columns, &want["columns"], RTOL);
    curve(&format!("{what}: reeds"), &p.reeds, &want["reeds"], RTOL);
    curve(&format!("{what}: tips"), &p.tips, &want["tips"], RTOL);
    let reached: Vec<bool> = want["reached"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    assert_eq!(p.reached, reached, "{what}: reached");
    curve(&format!("{what}: picked"), &p.picked, &want["picked"], RTOL);
    curve(&format!("{what}: shelf"), &p.shelf, &want["shelf"], RTOL);
    let spots = want["spots"].as_array().unwrap();
    assert_eq!(p.spots.len(), spots.len(), "{what}: spots");
    for ((kind, i, x, y), w) in p.spots.iter().zip(spots) {
        let name = match kind {
            Spot::Floor => "floor",
            Spot::Reed => "reed",
        };
        assert_eq!(name, w[0].as_str().unwrap(), "{what}: a spot's kind");
        assert_eq!(*i as u64, w[1].as_u64().unwrap(), "{what}: a spot's index");
        close(
            &format!("{what}: a spot"),
            &[*x, *y],
            &[number(&w[2]), number(&w[3])],
            RTOL,
        );
    }
}

fn panels(what: &str, run: &LiveShock, s: &ShockState, want: &Value, all: bool) {
    if !want["t"].is_null() {
        one(&format!("{what}: t"), run.t, &want["t"], 1e-12);
    }
    picture(
        &format!("{what}: picture"),
        &table_picture(run, s.picked, None),
        &want["picture"],
    );
    let d = dots(run, s.picked).unwrap();
    curve(
        &format!("{what}: reached dots"),
        &d.reached,
        &want["dots"]["reached"],
        RTOL,
    );
    curve(
        &format!("{what}: rising dots"),
        &d.rising,
        &want["dots"]["rising"],
        RTOL,
    );
    close(&format!("{what}: modes"), &d.modes, &flat(&want["dots"]["modes"]), 1e-9);
    curve(&format!("{what}: picked dot"), &d.picked, &want["dots"]["picked"], RTOL);
    text(&format!("{what}: readout"), &readout(run, s.picked), &want["readout"]);
    for rule in RULES {
        let want = &want["building"][rule.name()];
        match building_view(run, rule).unwrap() {
            None => assert!(want.is_null(), "{what}: a Building tab before a shot"),
            Some(b) => {
                let w = |k: &str| &want[k];
                close(&format!("{what}: modes' f"), &b.f, &flat(w("f")), 1e-9);
                close(&format!("{what}: mass shares"), &b.share, &flat(w("share")), 1e-8);
                curve(&format!("{what}: run's shears"), &b.run, w("run"), RTOL);
                curve(&format!("{what}: shears by {}", rule.name()), &b.rule, w("rule"), 1e-6);
                for (r, v) in &b.rules {
                    one(
                        &format!("{what}: base shear by {}", r.name()),
                        *v,
                        &w("rules")[r.name()],
                        1e-6,
                    );
                }
                let rows: String = b
                    .rows
                    .iter()
                    .map(|r| {
                        format!(
                            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                            r[0], r[1], r[2], r[3]
                        )
                    })
                    .collect();
                let table = format!(
                    "<table cellpadding=\"3\"><tr><th>Mode</th><th>f</th><th>Mass</th><th>Base shear</th></tr>{rows}</table>"
                );
                text(&format!("{what}: Building table"), &table, w("table"));
                text(&format!("{what}: Building note"), &b.note, w("note"));
            }
        }
    }
    if !all {
        return;
    }
    let fb = free_body(run, s.picked, None);
    let arrows = want["free_body"]["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len());
    for (a, w) in fb.arrows.iter().zip(arrows) {
        assert_eq!(a.name, w[0].as_str().unwrap());
        one(&format!("{what}: {} arrow", a.name), a.value, &w[1], RTOL);
        text(&format!("{what}: {} label", a.name), &a.label, &w[2]);
    }
    one(&format!("{what}: net"), fb.net.value, &want["free_body"]["net"], RTOL);
    one(
        &format!("{what}: arrow scale"),
        fb.scale,
        &want["free_body"]["scale"],
        RTOL,
    );
    let tr = trace(run, s.picked);
    let w = &want["trace"];
    sparse(&format!("{what}: trace t"), &tr.picked.x, &w["t"], 11, 1e-12);
    sparse(&format!("{what}: trace"), &tr.picked.y, &w["picked"], 11, RTOL);
    sparse(&format!("{what}: table's trace"), &tr.table.y, &w["table"], 11, RTOL);
    close(
        &format!("{what}: span"),
        &[tr.span.0, tr.span.1],
        &flat(&w["span"]),
        1e-12,
    );
    one(&format!("{what}: top"), tr.top, &w["top"], RTOL);
    one(&format!("{what}: end"), tr.end, &w["end"], 1e-12);
    match spectrum_view(run).unwrap() {
        None => assert!(want["spectrum"].is_null(), "{what}: a spectrum before a shot"),
        Some(sp) => {
            let w = &want["spectrum"];
            sparse(&format!("{what}: dense f"), &sp.maximax.x, &w["f"], 7, 1e-12);
            sparse(&format!("{what}: maximax"), &sp.maximax.y, &w["maximax"], 7, RTOL);
            sparse(&format!("{what}: primary"), &sp.primary.y, &w["primary"], 7, RTOL);
            sparse(&format!("{what}: residual"), &sp.residual.y, &w["residual"], 7, RTOL);
            sparse(
                &format!("{what}: pseudo-velocity"),
                &sp.pseudo_velocity.y,
                &w["pseudo_velocity"],
                7,
                RTOL,
            );
            one(&format!("{what}: peak"), sp.peak, &w["peak"], 1e-12);
            sparse(&format!("{what}: impulse"), &sp.impulse.y, &w["impulse"], 7, RTOL);
            text(&format!("{what}: spectrum note"), &sp.note, &w["note"]);
        }
    }
}

fn run_to(run: &mut LiveShock, seconds: f64) {
    while run.t - run.changed_at < seconds - 1e-9 {
        run.advance((seconds - (run.t - run.changed_at)).min(0.1), MAX_STEPS);
    }
}

#[test]
fn the_panels_match_the_python() {
    let g = fixture();
    let chain = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    let s = resolve(&ShockState::default(), &chain).unwrap();
    one("duration", s.ms(), &g["resolved"]["duration"], 1e-12);
    assert_eq!(s.mount as u64, g["resolved"]["mount"].as_u64().unwrap());
    let mut run = live(&s, &chain).unwrap();
    close("row", &run.freqs, &flat(&g["freqs"]), 1e-12);
    panels("rest", &run, &s, &g["rest"], true);
    fire(&mut run, &s).unwrap();
    for (name, seconds) in [("during", 0.05), ("after", 1.5), ("long", 6.0)] {
        run_to(&mut run, seconds);
        panels(name, &run, &s, &g[name], true);
    }
    picture(
        "scrubbed",
        &table_picture(&run, 7, Some(run.changed_at + 0.08)),
        &g["scrubbed"],
    );
    let s2 = resolve(
        &ShockState {
            shape: Shape::TerminalPeak,
            mount: 2,
            bearings: true,
            picked: 9,
            q: 25.0,
            ..s.clone()
        },
        &chain,
    )
    .unwrap();
    configure(&mut run, &s2, &chain).unwrap();
    fire(&mut run, &s2).unwrap();
    run_to(&mut run, 2.0);
    let w = &g["floor"];
    close("floor: row", &run.freqs, &flat(&w["freqs"]), 1e-12);
    let b = &run.building;
    close("floor: masses", b.masses(), &flat(&w["system"][0]), 1e-12);
    close("floor: springs", b.stiffness(), &flat(&w["system"][1]), 1e-12);
    close("floor: dampers", b.damping(), &flat(&w["system"][2]), 1e-9);
    panels("floor", &run, &s2, w, true);

    let five = building(5, 1e4, 5e6, 0.05).unwrap();
    let quake = ShockState {
        quake: true,
        pga: 0.25,
        ground: 3,
        record: 2,
        ..ShockState::default()
    }
    .with_system(&five);
    let q = resolve(&quake, &chain).unwrap();
    let mut qrun = live(&q, &chain).unwrap();
    fire(&mut qrun, &q).unwrap();
    run_to(&mut qrun, 4.0);
    let w = &g["quake"];
    close("quake: row", &qrun.freqs, &flat(&w["freqs"]), 1e-12);
    panels("quake", &qrun, &q, w, false);

    let mut records = Records::default();
    for (name, state) in [
        ("C", quake.clone()),
        (
            "A at 15 %",
            ShockState {
                ground: 0,
                zeta_design: 15.0,
                ..quake.clone()
            },
        ),
        (
            "bearings",
            ShockState {
                bearings: true,
                ..quake.clone()
            },
        ),
    ] {
        let d = design_view(&state, &chain, &mut records).unwrap();
        let w = &g["design"][name];
        sparse(&format!("{name}: T"), &d.target.x, &w["T"], 9, 1e-12);
        sparse(&format!("{name}: target"), &d.target.y, &w["target"], 9, 1e-12);
        sparse(&format!("{name}: records' T"), &d.mean.x, &w["mean_T"], 5, 1e-12);
        sparse(&format!("{name}: records' mean"), &d.mean.y, &w["mean"], 5, 1e-7);
        curve(&format!("{name}: modes"), &d.modes, &w["modes"], 1e-8);
        one(&format!("{name}: shear"), d.shear, &w["shear"], 1e-8);
        one(&format!("{name}: drift"), d.drift, &w["drift"], 1e-8);
        text(&format!("{name}: note"), &d.note, &w["note"]);
    }
}
