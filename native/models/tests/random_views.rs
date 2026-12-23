//! Random vibration's views against the Python's (`tests/golden/random_views.json`; `tests/golden.py` says what it
//! holds): each state resolved on the default chain, then its run (the knots silenced from a state set by hand) at
//! two checkpoints, every panel's numbers and texts; and the opening's run changed to a trial as it runs.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_random::{LiveRandom, MAX_STEPS};
use vib_models::plot::Curve;
use vib_models::random_vibration::{Input, Quantity};
use vib_models::random_views::{
    RandomState, analyzer_note, chain_view, configure, info, input_view, live, miles_view, psd_view, readout, resolve,
    rms_view, statistics_view, time_view,
};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "random_views.json",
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

fn one(what: &str, got: f64, want: &Value) {
    close(what, &[got], &[number(want)], RTOL);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap_or_else(|| panic!("{what}: {want}")), "{what}");
}

/// Every kth point, as the fixture keeps them (those under 1e-9 of the largest as 0).
fn thin(what: &str, c: &Curve, want: &Value) {
    let n = c.x.len();
    assert_eq!(n as f64, number(&want["n"]), "{what}: points");
    let k = (n / 40).max(1);
    let top = c.y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let x: Vec<f64> = c.x.iter().step_by(k).copied().collect();
    let y: Vec<f64> =
        c.y.iter()
            .step_by(k)
            .map(|v| if v.abs() < 1e-9 * top { 0.0 } else { *v })
            .collect();
    close(&format!("{what}: x"), &x, &flat(&want["x"]), RTOL);
    // a round-off point may sit just either side of the floor: judged against the curve's largest
    close(&format!("{what}: y"), &y, &flat(&want["y"]), 2e-9);
}

fn state(v: &Value) -> RandomState {
    let opt = |k: &str| if v[k].is_null() { None } else { Some(number(&v[k])) };
    RandomState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: flat(&v["masses"]),
        springs: flat(&v["springs"]),
        dampers: flat(&v["dampers"]),
        kind: match v["kind"].as_str().unwrap() {
            "FORCE_ONE" => Input::ForceOne,
            "FORCE_ALL" => Input::ForceAll,
            _ => Input::Base,
        },
        level: opt("level"),
        f_lo: opt("f_lo"),
        f_hi: opt("f_hi"),
        mass: v["mass"].as_i64().unwrap(),
        quantity: match v["quantity"].as_str().unwrap() {
            "DISPLACEMENT" => Quantity::Displacement,
            "SPRING" => Quantity::Spring,
            _ => Quantity::Acceleration,
        },
        index: v["index"].as_i64().unwrap(),
        block: opt("block").map(|b| b as usize),
        stretch: number(&v["stretch"]),
        speed: number(&v["speed"]),
        tab: v["tab"].as_u64().unwrap() as usize,
        band: if v["band"].is_null() {
            None
        } else {
            Some((number(&v["band"][0]), number(&v["band"][1])))
        },
        block_scale: number(&v["block_scale"]),
        settled: v["settled"].as_bool().unwrap(),
    }
}

fn quiet_run(st: &RandomState) -> LiveRandom {
    let mut run = live(
        &RandomState {
            settled: false,
            ..st.clone()
        },
        1,
    );
    run.knots.rms = 0.0;
    let n = run.n();
    for i in 0..n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        run.x[i] = 0.01 * (i + 1) as f64 * sign;
        run.x[n + i] = 0.05 * sign;
    }
    run
}

fn frames(run: &mut LiveRandom, count: usize, speed: f64, frame: f64) {
    for _ in 0..count {
        run.advance(frame * speed, MAX_STEPS);
    }
}

fn check(what: &str, run: &LiveRandom, want: &Value) {
    one(&format!("{what}: t"), run.t, &want["t"]);
    text(&format!("{what}: info"), &info(run), &want["info"]);
    text(
        &format!("{what}: analyzer"),
        &analyzer_note(run),
        &want["analyzer_note"],
    );
    let cv = chain_view(run);
    let w = &want["chain"];
    close(&format!("{what}: chain x"), &cv.x, &flat(&w["x"]), RTOL);
    for (name, got) in [
        ("ground", cv.ground),
        ("peak", cv.peak),
        ("force", cv.force),
        ("force_scale", cv.force_scale),
    ] {
        one(&format!("{what}: chain {name}"), got, &w[name]);
    }
    let target = number(&w["target"]);
    assert_eq!(cv.target.map_or(-1.0, |t| t as f64), target, "{what}: target");

    let tv = time_view(run);
    let w = &want["time"];
    thin(&format!("{what}: time"), &tv.response, &w["response"]);
    one(&format!("{what}: σ"), tv.sigma, &w["sigma"]);
    close(
        &format!("{what}: span"),
        &[tv.span.0, tv.span.1],
        &flat(&w["span"]),
        RTOL,
    );
    close(&format!("{what}: marks"), &tv.marks, &flat(&w["marks"]), RTOL);
    text(&format!("{what}: label"), &tv.label, &w["label"]);
    text(&format!("{what}: units"), tv.units, &w["units"]);

    let rv = rms_view(run);
    let w = &want["rms"];
    thin(&format!("{what}: rms run"), &rv.run, &w["run"]);
    thin(&format!("{what}: rms upper"), &rv.upper, &w["upper"]);
    thin(&format!("{what}: rms lower"), &rv.lower, &w["lower"]);
    one(&format!("{what}: exact"), rv.exact, &w["exact"]);
    close(
        &format!("{what}: rms span"),
        &[rv.span.0, rv.span.1],
        &flat(&w["span"]),
        RTOL,
    );

    let pv = psd_view(run);
    let w = &want["psd"];
    for (name, c) in [
        ("estimate", &pv.estimate),
        ("exact", &pv.exact),
        ("cumulative_exact", &pv.cumulative_exact),
        ("cumulative_estimate", &pv.cumulative_estimate),
    ] {
        thin(&format!("{what}: psd {name}"), c, &w[name]);
    }
    close(&format!("{what}: modes"), &pv.modes, &flat(&w["modes"]), RTOL);
    one(&format!("{what}: miles"), pv.miles, &w["miles"]);
    one(&format!("{what}: run"), pv.run, &w["run"]);
    close(
        &format!("{what}: x range"),
        &[pv.x_range.0, pv.x_range.1],
        &flat(&w["x_range"]),
        RTOL,
    );
    text(&format!("{what}: psd units"), &pv.units, &w["units"]);
    text(&format!("{what}: psd note"), &pv.note, &w["note"]);

    let iv = input_view(run);
    let w = &want["input"];
    thin(&format!("{what}: input"), &iv.psd, &w["psd"]);
    close(
        &format!("{what}: band"),
        &[iv.band.0, iv.band.1],
        &flat(&w["band"]),
        RTOL,
    );
    text(&format!("{what}: input units"), iv.units, &w["units"]);

    let sv = statistics_view(run);
    let w = &want["statistics"];
    for (name, c) in [
        ("histogram", &sv.histogram),
        ("gaussian", &sv.gaussian),
        ("peaks", &sv.peaks),
        ("rice", &sv.rice),
    ] {
        thin(&format!("{what}: {name}"), c, &w[name]);
    }
    one(&format!("{what}: α"), sv.alpha, &w["alpha"]);
    let rows: Vec<Vec<String>> = sv.rows.iter().map(|r| r.to_vec()).collect();
    let want_rows: Vec<Vec<String>> = w["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap().to_string())
                .collect()
        })
        .collect();
    assert_eq!(rows, want_rows, "{what}: statistics rows");
    text(&format!("{what}: largest"), &sv.largest, &w["largest"]);

    let mv = miles_view(run);
    let w = &want["miles"];
    let rows: Vec<Vec<String>> = mv.rows.iter().map(|r| r.to_vec()).collect();
    let want_rows: Vec<Vec<String>> = w["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap().to_string())
                .collect()
        })
        .collect();
    assert_eq!(rows, want_rows, "{what}: Miles rows");
    text(&format!("{what}: Miles note"), &mv.note, &w["note"]);
    text(&format!("{what}: readout"), &readout(run), &want["readout"]);
}

fn same_resolved(what: &str, got: &RandomState, want: &Value) {
    let w = state(want);
    close(&format!("{what}: masses"), &got.masses, &w.masses, RTOL);
    close(&format!("{what}: springs"), &got.springs, &w.springs, RTOL);
    close(&format!("{what}: dampers"), &got.dampers, &w.dampers, RTOL);
    for (name, g, x) in [
        ("level", got.level, w.level),
        ("f_lo", got.f_lo, w.f_lo),
        ("f_hi", got.f_hi, w.f_hi),
    ] {
        close(&format!("{what}: {name}"), &[g.unwrap()], &[x.unwrap()], RTOL);
    }
    assert_eq!(
        (
            got.kind,
            got.quantity,
            got.mass,
            got.index,
            got.block,
            got.band,
            got.block_scale
        ),
        (w.kind, w.quantity, w.mass, w.index, w.block, w.band, w.block_scale),
        "{what}: resolved"
    );
}

#[test]
fn every_state_resolves_and_shows_as_the_pythons() {
    let fx = fixture();
    let c = &fx["chain"];
    let masses = flat(&c["masses"]);
    let n = masses.len();
    let chain = ChainSystem::new(masses, flat(&c["stiffness"]), flat(&c["damping"]), vec![0.0; n], 1.0).unwrap();
    let frame = number(&fx["frame"]);
    let (early, late) = (number(&fx["early"]) as usize, number(&fx["late"]) as usize);
    let mut checked = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if case.get("state").is_none() {
            continue;
        }
        checked += 1;
        let st = state(&case["state"]);
        let system = st.chain().unwrap_or_else(|| chain.clone());
        let resolved = resolve(&st, &system, None);
        same_resolved(name, &resolved, &case["resolved"]);
        let mut run = quiet_run(&resolved);
        let views = case["views"].as_array().unwrap();
        frames(&mut run, early, st.speed, frame);
        check(&format!("{name}, early"), &run, &views[0]);
        frames(&mut run, late - early, st.speed, frame);
        check(&format!("{name}, late"), &run, &views[1]);
    }
    assert_eq!(checked, 12, "the opening, 8 trials and 3 more");
}

#[test]
fn the_run_changed_to_a_trial_as_it_runs() {
    let fx = fixture();
    let c = &fx["chain"];
    let chain = ChainSystem::new(
        flat(&c["masses"]),
        flat(&c["stiffness"]),
        flat(&c["damping"]),
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    let frame = number(&fx["frame"]);
    let case = &fx["cases"]["the opening, then forces on every mass"];
    let mut run = quiet_run(&resolve(&RandomState::default(), &chain, None));
    frames(&mut run, 60, 1.0, frame);
    let target = state(&case["target"]);
    configure(&mut run, &target);
    run.knots.rms = 0.0;
    frames(&mut run, 60, 1.0, frame);
    check("configured", &run, &case["views"][0]);
}
