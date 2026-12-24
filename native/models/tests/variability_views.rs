//! Variability's state and panels against the Python's (`tests/golden/variability_views.json`; `tests/golden.py`'s
//! `variability_views` says what it holds): the opening's ring and each ring trial resolved and run from rest, every
//! panel; a blade set by hand, a pattern rolled and a sweep started as the ring runs; the opening's chain and each
//! scatter trial's Monte Carlo on the Scatter tab.

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::FreeBody;
use vib_models::live_ring::{LiveRing, MAX_STEPS};
use vib_models::plot::Curve;
use vib_models::variability_trials::{
    TAB_SCATTER, VariabilityState, configure, live, resolve, rolled, scatter, with_blade,
};
use vib_models::variability_views as v;

/// The fixture keeps ten figures; the run's response carries the steps' round-off past them.
const RUN: f64 = 1e-7;

fn read(parts: &[&str]) -> Value {
    let mut path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", ".."].iter().collect();
    path.extend(parts);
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
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: {g}, the Python's {w}");
            continue;
        }
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn curve(what: &str, got: &Curve, want: &Value, rtol: f64) {
    close(&format!("{what}.x"), &got.x, &flat(&want["x"]), rtol);
    close(&format!("{what}.y"), &got.y, &flat(&want["y"]), rtol);
}

fn thinned(what: &str, got: &Curve, want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.x.len() as u64, want["n"].as_u64().unwrap(), "{what}: length");
    let pick = |v: &[f64]| -> Vec<f64> { v.iter().step_by(every).copied().collect() };
    close(&format!("{what}.x"), &pick(&got.x), &flat(&want["x"]), rtol);
    close(&format!("{what}.y"), &pick(&got.y), &flat(&want["y"]), rtol);
}

fn text(what: &str, got: &str, want: &Value) {
    assert_eq!(got, want.as_str().unwrap(), "{what}");
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

/// A state from its plain form (`core/plain.py`'s, as the export writes a trial).
fn state(v: &Value) -> VariabilityState {
    let list = |k: &str| -> Vec<f64> { v[k].as_array().unwrap().iter().map(number).collect() };
    VariabilityState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        count: v["count"].as_u64().unwrap() as usize,
        blades: v["blades"].as_u64().unwrap() as usize,
        coupling: number(&v["coupling"]),
        mistuning: number(&v["mistuning"]),
        seed: v["seed"].as_u64().unwrap(),
        pattern: list("pattern"),
        engine_order: v["engine_order"].as_i64().unwrap(),
        hz: if v["hz"].is_null() {
            None
        } else {
            Some(number(&v["hz"]))
        },
        sweep: v["sweep"].as_bool().unwrap(),
        blade: v["blade"].as_u64().unwrap() as usize,
        mode: v["mode"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        speed: number(&v["speed"]),
    }
}

fn check_free_body(what: &str, fb: &FreeBody, w: &Value) {
    let arrows = w["arrows"].as_array().unwrap();
    assert_eq!(fb.arrows.len(), arrows.len(), "{what}: arrows");
    for (a, wa) in fb
        .arrows
        .iter()
        .chain(std::iter::once(&fb.net))
        .zip(arrows.iter().chain(std::iter::once(&w["net"])))
    {
        assert_eq!(a.name, wa["name"].as_str().unwrap(), "{what}: arrow");
        close(&format!("{what}: {}", a.name), &[a.value], &[number(&wa["value"])], RUN);
        assert_eq!(a.role, wa["role"].as_str().unwrap(), "{what}: {}'s role", a.name);
        assert_eq!(a.symbol, wa["symbol"].as_str().unwrap(), "{what}: {}'s symbol", a.name);
        assert_eq!(a.label, wa["label"].as_str().unwrap(), "{what}: {}'s label", a.name);
    }
    close(&format!("{what}: scale"), &[fb.scale], &[number(&w["scale"])], RUN);
}

fn check_ring(
    what: &str,
    run: &LiveRing,
    s: &VariabilityState,
    w: &Value,
    curves: &mut HashMap<String, (Vec<f64>, Vec<f64>)>,
) {
    let n = run.n();
    close(&format!("{what}: hz"), &[s.freq()], &[number(&w["state"]["hz"])], 1e-12);
    close(
        &format!("{what}: pattern"),
        &s.pattern,
        &flat(&w["state"]["pattern"]),
        1e-12,
    );
    close(&format!("{what}: t"), &[run.t], &[number(&w["t"])], 1e-12);
    for (key, at) in [("picture", None), ("picture_at", Some(1.0))] {
        let p = v::ring_picture(run, 40.0, s.blade, at);
        let wp = &w[key];
        let k = format!("{what}: {key}");
        curve(&format!("{k}.springs"), &p.springs, &wp["springs"], RUN);
        curve(&format!("{k}.couplings"), &p.couplings, &wp["couplings"], RUN);
        curve(&format!("{k}.masses"), &p.masses, &wp["masses"], RUN);
        curve(&format!("{k}.forces"), &p.forces, &wp["forces"], RUN);
        curve(&format!("{k}.picked"), &p.picked, &wp["picked"], RUN);
        close(&format!("{k}.heat"), &p.heat, &flat(&wp["heat"]), RUN);
        let spots = wp["spots"].as_array().unwrap();
        assert_eq!(p.spots.len(), spots.len(), "{k}: spots");
        for (g, ws) in p.spots.iter().zip(spots) {
            assert_eq!(g.0, ws[0].as_str().unwrap(), "{k}: a spot's name");
            assert_eq!(g.1 as u64, ws[1].as_u64().unwrap(), "{k}: a spot's blade");
            close(
                &format!("{k}: a spot"),
                &[g.2, g.3],
                &[number(&ws[2]), number(&ws[3])],
                RUN,
            );
        }
    }
    let fbs = w["free_body"].as_array().unwrap();
    for (j, wf) in [s.blade, (s.blade + 1) % n].into_iter().zip(fbs) {
        check_free_body(
            &format!("{what}: blade {j}'s free body"),
            &v::free_body(run, j, None),
            wf,
        );
    }
    let tr = v::trace(run, s.blade);
    thinned(&format!("{what}: trace"), &tr.picked, &w["trace"]["picked"], 31, RUN);
    close(
        &format!("{what}: trace's numbers"),
        &[tr.tuned, tr.span.0, tr.span.1, tr.top],
        &[
            number(&w["trace"]["tuned"]),
            flat(&w["trace"]["span"])[0],
            flat(&w["trace"]["span"])[1],
            number(&w["trace"]["top"]),
        ],
        RUN,
    );
    let b = v::blades_view(run);
    let wb = &w["blades"];
    curve(&format!("{what}: bars"), &b.bars, &wb["bars"], RUN);
    assert_eq!(b.worst as u64, wb["worst"].as_u64().unwrap(), "{what}: the worst blade");
    assert_eq!(b.sweeping, wb["sweeping"].as_bool().unwrap(), "{what}: sweeping");
    assert_eq!(b.periods as u64, wb["periods"].as_u64().unwrap(), "{what}: periods");
    let error = number(&wb["error"]);
    let (got, want) = if error.is_finite() {
        (b.error, error)
    } else {
        (0.0, 0.0)
    };
    assert!(error.is_finite() == b.error.is_finite(), "{what}: error {}", b.error);
    close(
        &format!("{what}: blades' numbers"),
        &[b.ratio, b.bound, got],
        &[number(&wb["ratio"]), number(&wb["bound"]), want],
        RUN,
    );
    text(&format!("{what}: readout"), &v::readout(run, &b), &w["readout"]);
    let modes = w["modes"].as_array().unwrap();
    let mut chosen: Vec<usize> = vec![s.mode, 2, n];
    chosen.sort_unstable();
    chosen.dedup();
    assert_eq!(chosen.len(), modes.len(), "{what}: modes");
    for (m, wm) in chosen.into_iter().zip(modes) {
        let mv = v::modes_view(&run.ring, &run.deltas, m).unwrap();
        let k = format!("{what}: mode {m}");
        // a shape's entries near 0 (a node) are round-off: held to the shape's scale
        curve(&format!("{k}.tuned"), &mv.tuned, &wm["tuned"], RUN);
        curve(&format!("{k}.mistuned"), &mv.mistuned, &wm["mistuned"], RUN);
        curve(&format!("{k}.pn_tuned"), &mv.pn_tuned, &wm["pn_tuned"], RUN);
        curve(&format!("{k}.pn_mistuned"), &mv.pn_mistuned, &wm["pn_mistuned"], RUN);
        curve(&format!("{k}.now"), &mv.now, &wm["now"], RUN);
        text(&format!("{k}: note"), &mv.note, &wm["note"]);
    }
    let key = format!("{} {} {}", run.ring.blades, run.ring.coupling, run.drive.engine_order);
    let amp = curves
        .entry(key)
        .or_insert_with(|| v::curve(run.ring.blades, run.ring.coupling, run.drive.engine_order))
        .clone();
    let f = v::forced_view(&run.ring, &run.deltas, run.drive.engine_order, &amp);
    let wf = &w["forced"];
    thinned(&format!("{what}: forced's tuned"), &f.tuned, &wf["f"], 23, 1e-8);
    for (j, (c, wc)) in f.blades.iter().zip(wf["blades"].as_array().unwrap()).enumerate() {
        thinned(&format!("{what}: forced blade {j}"), c, wc, 23, 1e-8);
    }
    curve(&format!("{what}: forced's mean"), &f.mean, &wf["mean"], 1e-8);
    curve(&format!("{what}: forced's top"), &f.top, &wf["top"], 1e-8);
    curve(&format!("{what}: forced's now"), &f.now, &wf["now"], 1e-8);
    close(&format!("{what}: bound"), &[f.bound], &[number(&wf["bound"])], 1e-9);
    text(&format!("{what}: forced's note"), &f.note, &wf["note"]);
}

fn check_scatter(what: &str, s: &VariabilityState, system: &ChainSystem, w: &Value) {
    let sc = scatter(s);
    let f = v::frf_grid(system).unwrap();
    let mc = v::chains(system, sc, s.count, &f).unwrap();
    let view = v::chains_view(system, sc, &f, &mc).unwrap();
    // near a lightly damped peak the solve's round-off grows past ten figures
    thinned(&format!("{what}: nominal"), &view.nominal, &w["f"], 17, 1e-7);
    thinned(&format!("{what}: low"), &view.low, &w["low"], 17, 1e-7);
    thinned(&format!("{what}: high"), &view.high, &w["high"], 17, 1e-7);
    for (i, (c, wc)) in view.samples.iter().zip(w["samples"].as_array().unwrap()).enumerate() {
        thinned(&format!("{what}: sample {i}"), c, wc, 17, 1e-7);
    }
    let cells: Vec<String> = view.head.iter().chain(view.rows.iter().flatten()).cloned().collect();
    assert_eq!(cells, strings(&w["cells"]), "{what}: the table");
    text(&format!("{what}: under the table"), &view.peak, &w["peak"]);
    let hs = w["histograms"].as_array().unwrap();
    assert_eq!(view.histograms.len(), hs.len(), "{what}: histograms");
    for (h, wh) in view.histograms.iter().zip(hs) {
        let k = format!("{what}: {}", h.name);
        close(&format!("{k}'s edges"), &h.edges, &flat(&wh["steps"]["x"]), 1e-7);
        close(&format!("{k}'s density"), &h.density, &flat(&wh["steps"]["y"]), 1e-7);
        if wh["normal"]["n"].as_u64().unwrap() > 0 {
            thinned(&format!("{k}'s normal"), &h.normal, &wh["normal"], 13, 1e-7);
        } else {
            assert!(h.normal.is_empty(), "{k}: no normal curve");
        }
        assert_eq!(h.role, wh["role"].as_str().unwrap());
        assert_eq!(h.name, wh["name"].as_str().unwrap());
    }
    close(&format!("{what}: span"), &[view.span], &[number(&w["span"])], 1e-7);
    text(&format!("{what}: note"), &view.note, &w["note"]);
}

#[test]
fn every_panel_matches_the_python() {
    let data = read(&["tests", "golden", "variability_views.json"]);
    let export = read(&["native", "data", "variability_page.json"]);
    let trials: Vec<VariabilityState> = export["trials"].as_array().unwrap().iter().map(state).collect();
    let mut curves = HashMap::new();
    let opening = VariabilityState::default();
    for (i, trial) in std::iter::once(&opening).chain(&trials).enumerate() {
        let name = if trial.name.is_empty() {
            "opening"
        } else {
            trial.name.as_str()
        };
        let s = resolve(trial);
        if (trial.tab == TAB_SCATTER && trial.chain().is_some()) || i == 0 {
            let system = trial
                .chain()
                .unwrap_or_else(|| ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap());
            check_scatter(name, &s, &system, &data["scatters"][name]);
        }
        if trial.tab == TAB_SCATTER && i > 0 {
            continue;
        }
        let mut run = live(&s).unwrap();
        run.advance(6.0, MAX_STEPS);
        check_ring(name, &run, &s, &data["rings"][name], &mut curves);
        if name == "Mistune one blade" {
            let t = resolve(&with_blade(&s, 3, 4.0));
            configure(&mut run, &t).unwrap();
            run.advance(2.0, MAX_STEPS);
            check_ring(
                "a blade set by hand",
                &run,
                &t,
                &data["rings"]["a blade set by hand"],
                &mut curves,
            );
            let t = resolve(&rolled(&VariabilityState { mistuning: 2.0, ..t }));
            configure(&mut run, &t).unwrap();
            run.advance(1.5, MAX_STEPS);
            check_ring("rolled", &run, &t, &data["rings"]["rolled"], &mut curves);
        }
        if i == 0 {
            let t = resolve(&VariabilityState {
                sweep: true,
                ..s.clone()
            });
            configure(&mut run, &t).unwrap();
            run.advance(2.0, MAX_STEPS);
            check_ring(
                "a sweep started",
                &run,
                &t,
                &data["rings"]["a sweep started"],
                &mut curves,
            );
        }
    }
}
