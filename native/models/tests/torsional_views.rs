//! Torsional vibration's views against the Python's numbers (`tests/golden/torsional_views.json`; `tests/golden.py`
//! says what it holds): each trial's train run live as the page starts it, then its state's numbers, the picker,
//! the boxes, the layout, the drawing, the free-body diagrams, the interference diagram, the response, the mode
//! shapes, Holzer's walks, the strip and the readout; the hand; the editing helpers.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::free_body::{Arrow, FreeBody};
use vib_models::live_train::LiveTrain;
use vib_models::torsional::{Disc, DriveTrain, Excitation, Link, Mesh, Shaft};
use vib_models::torsional_startup::{Motor, MotorKind};
use vib_models::torsional_views::{
    self as view, HolzerLog, OrderTrace, TorsionalState, picked_disc, picked_link, twist_scale,
};

const RTOL: f64 = 1e-9;
/// What the live run feeds: a twist or a link's torque cancels the whole turn's angles (`tests/torsional.rs`), so
/// these are held to the run's agreement, not the fixture's digits.
const LIVE: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "torsional_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {v}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert!(
                g.is_nan() == w.is_nan() && (w.is_nan() || g == w),
                "{what}[{i}]: {g}, the Python's {w}"
            );
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// Each of `got` within `tol` of `want`.
fn close_on(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn train(v: &Value) -> DriveTrain {
    let discs = v["discs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            Disc::new(
                d["name"].as_str().unwrap(),
                number(&d["inertia"]),
                number(&d["damping"]),
            )
        })
        .collect();
    let links = v["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            let name = l["name"].as_str().unwrap().to_string();
            if l.get("teeth_in").is_some() {
                Link::Mesh(Mesh {
                    teeth_in: l["teeth_in"].as_u64().unwrap() as u32,
                    teeth_out: l["teeth_out"].as_u64().unwrap() as u32,
                    base_radius: number(&l["base_radius"]),
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    error: number(&l["error"]),
                    name,
                })
            } else {
                Link::Shaft(Shaft {
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    name,
                })
            }
        })
        .collect();
    let excitation = match &v["excitation"] {
        Value::Null => None,
        e => Some(Excitation {
            disc: e["disc"].as_u64().unwrap() as usize,
            harmonics: e["harmonics"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| (number(&h[0]), number(&h[1])))
                .collect(),
            name: e["name"].as_str().unwrap().into(),
        }),
    };
    DriveTrain::new(discs, links, excitation).unwrap()
}

fn motor(v: &Value) -> Motor {
    Motor {
        kind: MotorKind::from_name(v["kind"].as_str().unwrap()).unwrap(),
        line_hz: number(&v["line_hz"]),
        pole_pairs: v["pole_pairs"].as_u64().unwrap() as u32,
        breakdown: number(&v["breakdown"]),
        breakdown_slip: number(&v["breakdown_slip"]),
        transient: number(&v["transient"]),
        time_constant: number(&v["time_constant"]),
        pulsating: number(&v["pulsating"]),
        field: number(&v["field"]),
        field_slip: number(&v["field_slip"]),
    }
}

fn state(v: &Value) -> TorsionalState {
    TorsionalState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        preset: v["preset"].as_str().unwrap().into(),
        train: (!v["train"].is_null()).then(|| train(&v["train"])),
        motor: MotorKind::from_name(v["motor"].as_str().unwrap()).unwrap(),
        rpm: number(&v["rpm"]),
        element: v["element"].as_u64().unwrap() as usize,
        harmonic: v["harmonic"].as_u64().unwrap() as usize,
        playback: v["playback"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        theory: v["theory"].as_bool().unwrap(),
    }
}

fn pair(v: &Value) -> Option<(f64, f64)> {
    (!v.is_null()).then(|| (number(&v[0]), number(&v[1])))
}

fn same_arrow(a: &Arrow, w: &Value, what: &str, rtol: f64) {
    assert_eq!(
        (a.name.as_str(), a.role.as_str(), a.symbol.as_str(), a.unit.as_str()),
        (
            w["name"].as_str().unwrap(),
            w["role"].as_str().unwrap(),
            w["symbol"].as_str().unwrap(),
            w["unit"].as_str().unwrap()
        ),
        "{what}"
    );
    close(&format!("{what} value"), &[a.value], &[number(&w["value"])], rtol);
    // the label prints three figures: compare it where the value isn't on a rounding's edge
    if (a.value - number(&w["value"])).abs() <= 1e-12 * a.value.abs().max(1.0) {
        assert_eq!(a.label, w["label"].as_str().unwrap(), "{what} label");
    }
    assert_eq!(a.at, pair(&w["at"]), "{what} at");
    assert_eq!(a.direction, pair(&w["direction"]), "{what} direction");
    close(&format!("{what} radius"), &[a.radius], &[number(&w["radius"])], RTOL);
}

fn same_body(b: &FreeBody, w: &Value, what: &str) {
    let wa = w["arrows"].as_array().unwrap();
    assert_eq!(b.arrows.len(), wa.len(), "{what} arrows");
    // each torque on the scale of the largest: a link's carries the whole turn's rounding
    let scale = wa
        .iter()
        .map(|a| number(&a["value"]).abs())
        .fold(number(&w["net"]["value"]).abs(), f64::max);
    for (i, (a, x)) in b.arrows.iter().zip(wa).enumerate() {
        same_arrow(a, x, &format!("{what} arrow {i}"), 1.0);
        close_on(
            &format!("{what} arrow {i}"),
            &[a.value],
            &[number(&x["value"])],
            LIVE * scale,
        );
    }
    same_arrow(&b.net, &w["net"], &format!("{what} net"), 1.0);
    close_on(
        &format!("{what} net"),
        &[b.net.value],
        &[number(&w["net"]["value"])],
        LIVE * scale,
    );
    close(&format!("{what} turn"), &[b.turn], &[number(&w["turn"])], LIVE);
    let o = b.outline.as_ref().unwrap();
    let wo = &w["outline"];
    close(&format!("{what} outline"), &o.lines.concat(), &flat(&wo["lines"]), LIVE);
    close(
        &format!("{what} circles"),
        &o.circles.concat(),
        &flat(&wo["circles"]),
        RTOL,
    );
}

fn same_traces(got: &[OrderTrace], want: &Value, what: &str) {
    let w = want.as_array().unwrap();
    assert_eq!(got.len(), w.len(), "{what}");
    for (t, x) in got.iter().zip(w) {
        assert_eq!(t.label, x["label"].as_str().unwrap(), "{what}");
        close(&format!("{what} order"), &[t.order], &[number(&x["order"])], RTOL);
        close(&format!("{what} rpm"), &t.rpm, &flat(&x["rpm"]), RTOL);
        close(&format!("{what} hz"), &t.hz, &flat(&x["hz"]), RTOL);
        close(&format!("{what} swing"), &t.swing, &flat(&x["swing"]), 1e-7);
    }
}

/// Every `every`-th item, and the last (`_thin`).
fn thin(v: &[f64], every: usize) -> Vec<f64> {
    if v.is_empty() {
        return vec![];
    }
    let mut keep: Vec<usize> = (every - 1..v.len()).step_by(every).collect();
    if keep.last() != Some(&(v.len() - 1)) {
        keep.push(v.len() - 1);
    }
    keep.iter().map(|&i| v[i]).collect()
}

fn run(s: &TorsionalState) -> LiveTrain {
    LiveTrain::new(s.drive_train(), s.drive_motor(), s.load(), Some(s.rpm), 60_000)
}

#[test]
fn every_trials_panels_are_the_pythons() {
    let f = fixture();
    for (name, case) in f["cases"].as_object().unwrap() {
        let s = state(&case["state"]);
        let tr = s.drive_train();
        assert_eq!(s.drive_motor(), motor(&case["motor"]), "{name} motor");
        close(
            &format!("{name} speeds"),
            &[s.running_rpm(), s.top_rpm(), s.load()],
            &[
                number(&case["running_rpm"]),
                number(&case["top_rpm"]),
                number(&case["load"]),
            ],
            RTOL,
        );
        let names: Vec<String> = case["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().into())
            .collect();
        assert_eq!(view::element_names(&tr), names, "{name}");
        for (e, w) in case["boxes"].as_array().unwrap().iter().enumerate() {
            let (a, b) = view::element_boxes(&tr, e);
            for (bx, x) in [(a, &w[0]), (b, &w[1])] {
                assert_eq!(
                    (bx.label, bx.unit, bx.decimals as u64),
                    (
                        x["label"].as_str().unwrap(),
                        x["unit"].as_str().unwrap(),
                        x["decimals"].as_u64().unwrap()
                    )
                );
                close(
                    &format!("{name} box {e}"),
                    &[bx.value, bx.scale, bx.low, bx.high],
                    &[
                        number(&x["value"]),
                        number(&x["scale"]),
                        number(&x["low"]),
                        number(&x["high"]),
                    ],
                    RTOL,
                );
            }
        }
        let orders: Vec<String> = case["orders"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().into())
            .collect();
        assert_eq!(view::order_names(&tr), orders, "{name}");
        assert_eq!(view::can_add(&tr), case["can_add"].as_bool().unwrap());
        let removable: Vec<bool> = case["can_remove"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(
            (0..tr.n()).map(|i| view::can_remove(&tr, i)).collect::<Vec<_>>(),
            removable,
            "{name}"
        );
        let (x, y, r) = view::layout(&tr);
        close(
            &format!("{name} layout"),
            &[x, y, r].concat(),
            &flat(&case["layout"]),
            RTOL,
        );

        let mut live = run(&s);
        let (mut twist, mut arcs) = (twist_scale(), vib_models::free_body::ArrowScale::new(1.0));
        let disc = picked_disc(s.element);
        let seconds = number(&case["seconds"]);
        while live.t() < seconds - 1e-9 {
            live.advance(0.05);
            view::drawing(&live, Some(&mut twist), None);
            view::free_body(&live, disc, Some(&mut arcs), None);
        }
        let p = &case["panels"];
        let link = picked_link(&tr, s.element);
        assert_eq!(
            (link as u64, disc as u64),
            (p["link"].as_u64().unwrap(), p["disc"].as_u64().unwrap()),
            "{name}"
        );
        for (which, d) in [
            ("drawing", view::drawing(&live, None, None)),
            ("drawing_scaled", view::drawing(&live, Some(&mut twist), None)),
        ] {
            let w = &p[which];
            let what = format!("{name} {which}");
            close(&format!("{what} gain"), &[d.gain], &[number(&w["gain"])], LIVE);
            close(
                &format!("{what} angle"),
                &[d.angle, d.rpm],
                &[number(&w["angle"]), number(&w["rpm"])],
                LIVE,
            );
            for (k, (g, x)) in d.disks.iter().zip(w["disks"].as_array().unwrap()).enumerate() {
                assert_eq!(
                    (g.name.as_str(), g.role.as_str()),
                    (x["name"].as_str().unwrap(), x["role"].as_str().unwrap())
                );
                close(
                    &format!("{what} disk {k}"),
                    &[g.x, g.y, g.radius],
                    &[number(&x["x"]), number(&x["y"]), number(&x["radius"])],
                    RTOL,
                );
                close_on(&format!("{what} disk {k} mark"), &[g.mark], &[number(&x["mark"])], LIVE);
            }
            for (k, (g, x)) in d.links.iter().zip(w["links"].as_array().unwrap()).enumerate() {
                assert_eq!(
                    (g.name.as_str(), g.mesh),
                    (x["name"].as_str().unwrap(), x["mesh"].as_bool().unwrap())
                );
                close(
                    &format!("{what} link {k}"),
                    &[g.x0, g.y0, g.x1, g.y1],
                    &[number(&x["x0"]), number(&x["y0"]), number(&x["x1"]), number(&x["y1"])],
                    RTOL,
                );
                close(
                    &format!("{what} link {k} torque"),
                    &[g.torque, g.share],
                    &[number(&x["torque"]), number(&x["share"])],
                    LIVE,
                );
            }
        }
        for (i, w) in p["free_bodies"].as_array().unwrap().iter().enumerate() {
            same_body(
                &view::free_body(&live, i, None, None),
                w,
                &format!("{name} disk {i} cut free"),
            );
        }
        same_body(
            &view::free_body(&live, disc, Some(&mut arcs), None),
            &p["free_body_scaled"],
            &format!("{name} scaled"),
        );
        let top = s.top_rpm();
        for (which, theory) in [("criticals", false), ("criticals_theory", true)] {
            let cv = view::criticals(&live, link, top, theory);
            let w = &p[which];
            let what = format!("{name} {which}");
            same_traces(&cv.traces, &w["traces"], &what);
            close(
                &format!("{what} top"),
                &[cv.top_rpm, cv.top_hz],
                &[number(&w["top_rpm"]), number(&w["top_hz"])],
                RTOL,
            );
            match (&cv.theory, &w["theory"]) {
                (None, Value::Null) => {}
                (Some(th), x) => {
                    close(&format!("{what} modes"), &th.modes_hz, &flat(&x["modes_hz"]), RTOL);
                    let labels: Vec<&str> = x["lines"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|l| l[0].as_str().unwrap())
                        .collect();
                    assert_eq!(
                        th.lines.iter().map(|l| l.0.as_str()).collect::<Vec<_>>(),
                        labels,
                        "{what}"
                    );
                    let cross: Vec<f64> = th.crossings.iter().flat_map(|c| [c.0, c.1]).collect();
                    let want: Vec<f64> = x["crossings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .flat_map(|c| [number(&c[0]), number(&c[1])])
                        .collect();
                    close(&format!("{what} crossings"), &cross, &want, RTOL);
                }
                (None, x) => panic!("{what}: no theory, the Python's {x}"),
            }
        }
        let rpm: Vec<f64> = (1..=5).map(|i| top / 5.0 * i as f64).collect();
        let steady = view::steady_response(&live.sim, &flat(&p["response"]["rpm"]));
        let rv = view::response(&live, link, Some((&flat(&p["response"]["rpm"]), &steady)));
        close(
            &format!("{name} response rpm"),
            &rpm,
            &flat(&p["response"]["rpm"]),
            RTOL,
        );
        same_traces(&rv.traces, &p["response"]["traces"], &format!("{name} response"));
        close(
            &format!("{name} response theory"),
            &rv.theory.concat(),
            &flat(&p["response"]["theory"]),
            1e-7,
        );
        let ms = view::mode_shapes(&tr);
        let wm = p["modes"].as_array().unwrap();
        assert_eq!(ms.len(), wm.len(), "{name} modes");
        for (k, (m, x)) in ms.iter().zip(wm).enumerate() {
            let what = format!("{name} mode {k}");
            close(&what, &[m.hz], &[number(&x["hz"])], RTOL);
            close(&what, &[m.zeta], &[number(&x["zeta"])], 1e-8);
            close(&format!("{what} shape"), &m.shape, &flat(&x["shape"]), 1e-8);
            close(&format!("{what} twist"), &m.twist, &flat(&x["twist"]), 1e-8);
            match (m.rigid_hz, &x["rigid_hz"]) {
                (None, Value::Null) => {}
                (Some(g), w) => close(&format!("{what} rigid"), &[g], &[number(w)], RTOL),
                (None, w) => panic!("{what}: no rigid frequency, the Python's {w}"),
            }
        }
        let mut log = HolzerLog::default();
        for hz in [5.0, 40.0, 52.3, 300.0] {
            log.walk(&tr, hz);
        }
        let hv = view::holzer_view(&tr, &log, 400.0, false);
        let shares: Vec<f64> = hv.points.iter().flat_map(|q| [q.hz, q.share]).collect();
        let want: Vec<f64> = p["holzer"]["points"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|q| [number(&q["hz"]), number(&q["share"])])
            .collect();
        close(&format!("{name} Holzer points"), &shares, &want, 1e-8);
        assert!(hv.hz.is_empty() && hv.modes_hz.is_empty());
        let hc = view::holzer_view(&tr, &log, 400.0, true);
        let w = &p["holzer_curve"];
        close(&format!("{name} Holzer hz"), &thin(&hc.hz, 20), &flat(&w["hz"]), RTOL);
        close(
            &format!("{name} Holzer share"),
            &thin(&hc.share, 20),
            &flat(&w["share"]),
            1e-8,
        );
        close(
            &format!("{name} Holzer zeros"),
            &hc.modes_hz,
            &flat(&w["modes_hz"]),
            RTOL,
        );
        let sv = view::strip(&live, link, 5.0);
        let w = &p["strip"];
        assert_eq!(sv.t.len() as u64, w["size"].as_u64().unwrap(), "{name} strip");
        close(&format!("{name} strip t"), &thin(&sv.t, 50), &flat(&w["t"]), RTOL);
        for (key, v) in [
            ("torque", &sv.torque),
            ("high", &sv.high),
            ("low", &sv.low),
            ("rpm", &sv.rpm),
        ] {
            close(&format!("{name} strip {key}"), &thin(v, 50), &flat(&w[key]), LIVE);
        }
        close(&format!("{name} strip marks"), &sv.marks, &flat(&w["marks"]), RTOL);
        assert_eq!(
            view::readout(&live, link),
            p["readout"].as_str().unwrap(),
            "{name} readout"
        );
    }
}

#[test]
fn the_hand_and_the_edits_are_the_pythons() {
    let f = fixture();
    let s = TorsionalState {
        element: 2,
        playback: 1,
        tab: 1,
        ..TorsionalState::default()
    };
    let mut quiet = s.drive_train();
    quiet.excitation.as_mut().unwrap().harmonics[0].1 = 0.0;
    let s = TorsionalState {
        train: Some(quiet),
        ..s
    };
    let mut live = run(&s);
    live.advance(0.5);
    let torque = view::hand_torque(live.motor().breakdown, 0.2);
    close("hand", &[torque], &[number(&f["hand"]["torque"])], RTOL);
    live.hand(1, torque);
    live.advance(0.05);
    same_body(&view::free_body(&live, 1, None, None), &f["hand"]["held"], "held");
    live.hand(1, 0.0);
    live.advance(0.1);
    same_body(&view::free_body(&live, 1, None, None), &f["hand"]["let_go"], "let go");
    assert_eq!(view::readout(&live, 0), f["hand"]["readout"].as_str().unwrap());
    let fan = s.drive_train(); // the first trial's, nothing pulsing
    let comp = TorsionalState {
        preset: view::COMPRESSOR_NAME.into(),
        ..TorsionalState::default()
    }
    .drive_train();
    let e = &f["edits"];
    assert_eq!(view::edited(&fan, 2, 0, 12.0).unwrap(), train(&e["fan inertia"]));
    assert_eq!(view::edited(&fan, 2, 1, 3.0).unwrap(), train(&e["fan damping"]));
    assert_eq!(view::edited(&fan, 1, 0, 90.0).unwrap(), train(&e["coupling stiffness"]));
    assert_eq!(view::edited(&fan, 1, 1, 40.0).unwrap(), train(&e["coupling damping"]));
    assert_eq!(view::edited(&comp, 3, 0, 1500.0).unwrap(), train(&e["mesh stiffness"]));
    let err = view::edited(&comp, 3, 1, 3.5).unwrap();
    close(
        "mesh error",
        &[err.links[1].mesh().unwrap().error],
        &[number(&e["mesh error"]["links"][1]["error"])],
        RTOL,
    );
    assert_eq!(view::with_amplitude(&comp, 0, 35.0), train(&e["amplitude"]));
    let fmts: Vec<String> = [0.0, 1.234, -56.7, 6012.0, 1.5e6]
        .iter()
        .map(|t| view::fmt_torque(*t))
        .collect();
    assert_eq!(
        fmts,
        f["fmt"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    );
}
