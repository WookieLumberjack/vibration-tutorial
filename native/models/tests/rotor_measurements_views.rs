//! Rotor measurements' panels against the Python's (`tests/golden/rotor_measurements_views.json`; `tests/golden.py`'s
//! `rotor_measurements_views` says what it holds). The Python drew the app's generator's noise, so the runs here are
//! the app's own.

mod builder_plain;

use builder_plain::{close, fixture, flat, number, rotor};
use faer::c64;
use serde_json::Value;
use vib_models::rotor_fits::{Method, Weight};
use vib_models::rotor_measurements as rm;
use vib_models::rotor_measurements_trials::{self as rt, Drive, Layout, Legs, MeasureState, System, Tracking};
use vib_models::rotor_measurements_views::{self as v, EndView};
use vib_models::rotor_swept_fit::Forcing;

/// The Python's `MEASURE_SECONDS` and `MEASURE_EVERY`.
const SECONDS: f64 = 8.0;
const EVERY: usize = 7;

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not text: {v}"))
}

fn state(s: &Value) -> MeasureState {
    MeasureState {
        name: text(&s["name"]).into(),
        note: text(&s["note"]).into(),
        system: System::from_key(text(&s["system"])).unwrap(),
        fn_: number(&s["fn"]),
        zeta: number(&s["zeta"]),
        drive: Drive::from_key(text(&s["drive"])).unwrap(),
        rotor: (!s["rotor"].is_null()).then(|| rotor(&s["rotor"])),
        top_rpm: (!s["top_rpm"].is_null()).then(|| number(&s["top_rpm"])),
        layout: Layout::from_key(text(&s["layout"])).unwrap(),
        angles: s["angles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| (number(&a[0]), number(&a[1])))
            .collect(),
        distance: number(&s["distance"]),
        bow: number(&s["bow"]),
        bow_angle: number(&s["bow_angle"]),
        runout: number(&s["runout"]),
        scratch: number(&s["scratch"]),
        noise: number(&s["noise"]),
        accel: number(&s["accel"]),
        decel: number(&s["decel"]),
        settling: number(&s["settling"]),
        tracking: Tracking::from_key(text(&s["tracking"])).unwrap(),
        legs: Legs::from_key(text(&s["legs"])).unwrap(),
        checked: flat(&s["checked"]).iter().map(|x| *x as usize).collect(),
        sensor: number(&s["sensor"]) as usize,
        compensate: s["compensate"].as_bool().unwrap(),
        integrate: s["integrate"].as_bool().unwrap(),
        weight: Weight::ALL.into_iter().find(|w| w.key() == text(&s["weight"])).unwrap(),
        method: Method::from_key(text(&s["method"])).unwrap(),
        forcing: Forcing::ALL
            .into_iter()
            .find(|f| f.key() == text(&s["forcing"]))
            .unwrap(),
        band_lo: number(&s["band_lo"]),
        band_hi: number(&s["band_hi"]),
        tab: number(&s["tab"]) as usize,
        playback: number(&s["playback"]) as usize,
    }
}

fn option(found: Option<f64>, want: &Value, what: &str) {
    match found {
        None => assert!(want.is_null(), "{what}: none, the Python's {want}"),
        Some(x) => close(&[x], &[number(want)], what),
    }
}

fn texts(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|s| text(s).to_string()).collect()
}

fn same_end(e: &EndView, w: &Value, what: &str) {
    close(&e.probes, &flat(&w["probes"]), &format!("{what}: probes"));
    assert_eq!(e.labels, texts(&w["labels"]), "{what}: labels");
    let orbit: Vec<f64> = e.orbit.iter().flatten().copied().collect();
    close(&orbit, &flat(&w["orbit"]), &format!("{what}: orbit"));
    close(
        &[e.reach, e.mark],
        &[number(&w["reach"]), number(&w["mark"])],
        &format!("{what}: reach, mark"),
    );
    option(e.heavy, &w["heavy"], &format!("{what}: heavy spot"));
    option(e.bow, &w["bow"], &format!("{what}: bow"));
    option(e.high, &w["high"], &format!("{what}: high spot"));
    assert_eq!(e.pedestal, w["pedestal"].as_bool().unwrap(), "{what}: pedestal");
    assert_eq!(e.title, text(&w["title"]), "{what}: title");
}

fn split(values: &[c64]) -> Vec<f64> {
    let mut out: Vec<f64> = values.iter().map(|z| z.re).collect();
    out.extend(values.iter().map(|z| z.im));
    out
}

fn complex_flat(v: &Value) -> Vec<f64> {
    let mut out = flat(&v["re"]);
    out.extend(flat(&v["im"]));
    out
}

fn same_curves(found: &[v::Curve], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many curves");
    for (c, w) in found.iter().zip(want) {
        let what = format!("{what}, {}", c.label);
        assert_eq!(c.label, text(&w["label"]), "{what}");
        assert_eq!(c.role, text(&w["role"]), "{what}: role");
        assert_eq!(
            (c.dashed, c.steady),
            (w["dashed"].as_bool().unwrap(), w["steady"].as_bool().unwrap()),
            "{what}: dashed, steady"
        );
        close(&c.rpm, &flat(&w["rpm"]), &format!("{what}: rpm"));
        close(
            &split(&c.values),
            &complex_flat(&w["values"]),
            &format!("{what}: values"),
        );
    }
}

fn same_snapshot(run: &vib_models::live_measurement::LiveMeasurement, s: &MeasureState, w: &Value, what: &str) {
    close(&[run.live.t()], &[number(&w["t"])], &format!("{what}: t"));
    assert_eq!(v::readout(run, s), text(&w["readout"]), "{what}: readout");
    let bearing = v::shown_bearing(run, s);
    same_end(
        &v::end_view(run, bearing, None, 0.0),
        &w["end"],
        &format!("{what}: end view"),
    );
    same_end(
        &v::end_view(run, bearing, Some(run.live.t() - 0.4), 1.0),
        &w["scrubbed"],
        &format!("{what}: scrubbed"),
    );
    let waves = v::waves(run, bearing, 0.5);
    let ww = &w["waves"];
    assert_eq!(waves.t.len(), ww["length"].as_u64().unwrap() as usize, "{what}: waves");
    let every = |x: &[f64]| x.iter().step_by(EVERY).copied().collect::<Vec<_>>();
    close(&every(&waves.t), &flat(&ww["t"]), &format!("{what}: waves' t"));
    assert_eq!(v::waves_unit(&waves), text(&ww["unit"]), "{what}: waves' unit");
    close(&waves.ticks, &flat(&ww["ticks"]), &format!("{what}: ticks"));
    let traces = ww["traces"].as_array().unwrap();
    assert_eq!(waves.traces.len(), traces.len(), "{what}: traces");
    for (t, x) in waves.traces.iter().zip(traces) {
        assert_eq!(
            (t.label.as_str(), t.role.as_str(), t.unit),
            (text(&x["label"]), text(&x["role"]), text(&x["unit"])),
            "{what}: trace"
        );
        close(&every(&t.values), &flat(&x["values"]), &format!("{what}: {}", t.label));
    }
    let (lo, hi) = v::band(run, s);
    close(&[lo, hi], &flat(&w["band"]), &format!("{what}: band"));
    if w["bode"].is_null() {
        return;
    }
    let b = v::bode(run, s);
    same_curves(&b.curves, &w["bode"]["curves"], &format!("{what}: Bode"));
    assert_eq!(b.note, text(&w["bode"]["note"]), "{what}: Bode's note");
    assert_eq!(b.unit, text(&w["bode"]["unit"]), "{what}: Bode's unit");
    let values: Vec<&[c64]> = b.curves.iter().map(|c| c.values.as_slice()).collect();
    let cut = v::lag_cut(&values);
    assert_eq!(cut, number(&w["cut"]), "{what}: the lag's cut");
    for (c, lw) in b.curves.iter().zip(w["lags"].as_array().unwrap()) {
        let lags = v::lag(&c.values, cut);
        // degrees in [cut, cut + 360): to 1e-6 of the turn
        builder_plain::close_to(
            &lags,
            &flat(lw),
            360.0,
            builder_plain::RTOL,
            &format!("{what}: {} lag", c.label),
        );
    }
    let p = v::polar(run, s);
    let pw = &w["polar"];
    same_curves(&p.curves, &pw["curves"], &format!("{what}: polar"));
    assert_eq!(
        (p.label.as_str(), p.unit),
        (text(&pw["label"]), text(&pw["unit"])),
        "{what}: polar"
    );
    match (&p.grid, pw["grid"].is_null()) {
        (None, true) => {}
        (Some(g), false) => {
            let gw = &pw["grid"];
            close(&g.rings, &flat(&gw["rings"]), &format!("{what}: rings"));
            assert_eq!(g.ring_labels, texts(&gw["ring_labels"]), "{what}: ring labels");
            let ticks = gw["ticks"].as_array().unwrap();
            assert_eq!(g.ticks.len(), ticks.len(), "{what}: ticks");
            for ((a, l), t) in g.ticks.iter().zip(ticks) {
                close(&[*a], &[number(&t[0])], &format!("{what}: tick"));
                assert_eq!(l, text(&t[1]), "{what}: tick");
            }
            let zeros = gw["zeros"].as_array().unwrap();
            assert_eq!(g.zeros.len(), zeros.len(), "{what}: zeros");
            for ((a, n, r), z) in g.zeros.iter().zip(zeros) {
                close(&[*a], &[number(&z[0])], &format!("{what}: zero"));
                assert_eq!((n.as_str(), r.as_str()), (text(&z[1]), text(&z[2])), "{what}: zero");
            }
        }
        _ => panic!("{what}: a grid on one side only"),
    }
}

#[test]
fn every_panel_shows_what_the_pythons_does() {
    let cases = fixture("rotor_measurements_views")["cases"].clone();
    let opening = rotor(&fixture("rotor_measurements_views")["cases"]["A slow run"]["state"]["rotor"]);
    for (name, case) in cases.as_object().unwrap() {
        let s = state(&case["state"]);
        let builders = s.rotor.clone().unwrap_or_else(|| opening.clone());
        // the Python's rotor run: a single mode's damping is an eigensolve's to 1e-6 (`one_mode`), so its own is
        // checked to 1e-5 and the run made on the Python's
        let ours = rt::run_rotor(&s, &builders);
        let r = rotor(&case["rotor"]);
        let bearings = |r: &vib_models::rotor_builder::Rotor| -> Vec<f64> {
            r.bearings.iter().flat_map(|b| [b.kxx, b.cxx]).collect()
        };
        for (f, w) in bearings(&ours).iter().zip(bearings(&r)) {
            assert!(
                (f - w).abs() <= 1e-5 * w.abs(),
                "{name}: the rotor's bearings: {f} against {w}"
            );
        }
        let top = rt::run_top(&s, s.top_rpm.unwrap_or(3600.0));
        close(&[top], &[number(&case["top"])], &format!("{name}: top"));
        assert_eq!(
            v::compatibility_text(&rm::compatibility(&r, top)),
            text(&case["compatibility"]),
            "{name}: compatibility"
        );
        assert_eq!(rt::sensor_names(&s, &r), texts(&case["sensors"]), "{name}: sensors");
        let mut run = rt::live(&s, &r, top).unwrap().expect("a rotor it can measure");
        let snapshots = case["snapshots"].as_array().unwrap();
        let mut taken = 0;
        while run.live.t() < SECONDS - 1e-9 && !run.finished() {
            run.advance(0.5);
            if (run.live.t() - 1.0).abs() < 0.26 && taken == 0 {
                same_snapshot(&run, &s, &snapshots[0], &format!("{name} at 1 s"));
                taken = 1;
            }
        }
        same_snapshot(&run, &s, &snapshots[taken], &format!("{name} at the end"));
        assert_eq!(snapshots.len(), taken + 1, "{name}: snapshots");
    }
}

#[test]
fn a_lag_wraps_at_its_cut_and_breaks_where_it_jumps() {
    let values: Vec<c64> = [10.0_f64, 60.0, 100.0, 150.0, 350.0, 10.0]
        .iter()
        .map(|lag| c64::from_polar(1.0, -lag.to_radians()))
        .collect();
    let lags = v::lag(&values, 0.0);
    assert!((lags[0] - 10.0).abs() < 1e-9 && (lags[3] - 150.0).abs() < 1e-9);
    assert!(lags[5].is_nan(), "350° to 10° crosses the wrap: broken there");
    // the widest gap, 160° to 350°: the cut in its middle, and no break across it
    let cut = v::lag_cut(&[values.as_slice()]);
    assert_eq!(cut, 250.0);
    let lags = v::lag(&values, cut);
    assert!(lags.iter().all(|x| !x.is_nan()), "{lags:?}");
}
