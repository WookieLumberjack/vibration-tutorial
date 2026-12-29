//! The Rotor builder page's views against the Python's (`tests/golden/builder_views.json`; `tests/golden.py`'s
//! `builder_views` says what it holds): every trial run live as the page starts it, a push and a tap, an edit, a
//! rotor that can't be worked out, and the Assembly tab on every kind of part.

use crate::builder_plain;

use builder_plain::{close, close_to, complex, fixture, flat, number, rotor};
use faer::c64;
use serde_json::Value;
use vib_models::builder_views::{self as vb, Display};
use vib_models::frame_views::Block;
use vib_models::free_body::{Arrow, FreeBody};
use vib_models::live_builder::LiveBuilder;
use vib_models::rotor_builder_trials::{BuilderState, MATRICES, STARTS};

const FRAMES: usize = 30;

fn selection(v: &Value) -> Option<(&'static str, usize)> {
    let a = v.as_array()?;
    let kind = a[0].as_str().unwrap();
    let kind: &'static str = ["section", "disc", "bearing", "seal", "pedestal"]
        .into_iter()
        .find(|k| *k == kind)
        .unwrap();
    Some((kind, number(&a[1]) as usize))
}

fn state(v: &Value) -> BuilderState {
    BuilderState {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap_or_default().into(), // a fixture leaves a trial's note out (#950 decision 12)
        rotor: rotor(&v["rotor"]),
        rpm: number(&v["rpm"]),
        ramp: number(&v["ramp"]),
        start: *STARTS
            .iter()
            .find(|s| s.name() == v["start"].as_str().unwrap())
            .unwrap(),
        mode: number(&v["mode"]) as usize,
        tab: number(&v["tab"]) as usize,
        picked: selection(&v["picked"]),
        matrix: *MATRICES
            .iter()
            .find(|m| m.name() == v["matrix"].as_str().unwrap())
            .unwrap(),
        grid: number(&v["grid"]),
        top_rpm: number(&v["top_rpm"]),
        probe: v["probe"].as_u64().map(|p| p as usize),
    }
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}

fn pair(found: &(Vec<f64>, Vec<f64>), want: &Value, what: &str) {
    curve(&found.0, &want[0], &format!("{what} x"));
    curve(&found.1, &want[1], &format!("{what} y"));
}

fn five(x: f64) -> f64 {
    format!("{x:.5e}").parse().unwrap()
}

/// A curve, whole or as the fixture's digest (`_digest`: its size, finite count, Σ log₁₀|x| and every tenth value,
/// to 5 figures).
fn curve(found: &[f64], want: &Value, what: &str) {
    if want.get("size").is_some() {
        assert_eq!(found.len() as f64, number(&want["size"]), "{what}: size");
        let finite = found.iter().filter(|x| x.is_finite()).count();
        assert_eq!(finite as f64, number(&want["finite"]), "{what}: finite");
        // Σ log₁₀|x|: a plain sum is an undamped rotor's near-singular peak's alone, moving with the BLAS
        let logs: f64 = found
            .iter()
            .filter(|x| x.is_finite() && **x != 0.0)
            .map(|x| x.abs().log10())
            .sum();
        close_to(
            &[five(logs)],
            &flat(&want["logs"]),
            five(logs).abs().max(1.0),
            1e-4,
            &format!("{what}: logs"),
        );
        let every: Vec<f64> = found.iter().step_by(10).map(|x| five(*x)).collect();
        let w = flat(&want["every"]);
        let scale = w.iter().filter(|x| x.is_finite()).fold(0.0_f64, |m, x| m.max(x.abs()));
        // to 1e-4 of their scale: rounded to 5 figures, a value on a rounding's edge lands either side
        close_to(&every, &w, scale, 1e-4, &format!("{what}: every tenth"));
    } else {
        close(found, &flat(want), what);
    }
}

fn arrow(found: &Arrow, want: &Value, scale: f64, what: &str) {
    assert_eq!(found.name, text(&want["name"]), "{what}: name");
    assert_eq!(found.label, text(&want["label"]), "{what} {}: label", found.name);
    assert_eq!(found.role, text(&want["role"]), "{what}: role");
    assert_eq!(found.symbol, text(&want["symbol"]), "{what}: symbol");
    assert_eq!(found.unit, text(&want["unit"]), "{what}: unit");
    close_to(
        &[found.value],
        &[number(&want["value"])],
        scale,
        1e-6,
        &format!("{what} {}: value", found.name),
    );
    if let Some(d) = found.direction {
        // a force's way, to 1e-5: a force of round-off's size has its way at random, so a small one is skipped
        if found.value > 1e-6 * scale {
            close_to(
                &[d.0, d.1],
                &flat(&want["direction"]),
                1.0,
                1e-5,
                &format!("{what} {}: way", found.name),
            );
        }
    } else {
        assert!(want["direction"].is_null(), "{what}: way");
    }
}

fn body(found: &Option<FreeBody>, want: &Value, what: &str) {
    let Some(b) = found else {
        assert!(want.is_null(), "{what}: none");
        return;
    };
    let arrows = want["arrows"].as_array().unwrap();
    assert_eq!(b.arrows.len(), arrows.len(), "{what}: arrows");
    let scale = b.arrows.iter().map(|a| a.value).fold(b.net.value, f64::max).max(1e-12);
    for (a, w) in b.arrows.iter().zip(arrows) {
        arrow(a, w, scale, what);
    }
    arrow(&b.net, &want["net"], scale, what);
    close(&[b.scale], &[number(&want["scale"])], &format!("{what}: scale"));
    let aside = want["aside"].as_array().unwrap();
    assert_eq!(b.aside.len(), aside.len(), "{what}: aside");
    for (a, w) in b.aside.iter().zip(aside) {
        assert_eq!(a.label, text(&w["label"]), "{what}: aside label");
        close_to(
            &[a.value],
            &[number(&w["value"])],
            a.value.max(1e-9),
            1e-5,
            &format!("{what}: aside"),
        );
    }
    let o = b.outline.as_ref().unwrap();
    let wo = &want["outline"];
    let lines: Vec<f64> = o.lines.iter().flatten().copied().collect();
    close_to(&lines, &flat(&wo["lines"]), 1.0, 1e-6, &format!("{what}: lines"));
    let circles: Vec<f64> = o.circles.iter().flatten().copied().collect();
    close_to(&circles, &flat(&wo["circles"]), 1.0, 1e-6, &format!("{what}: circles"));
}

fn blocks(found: &[Block], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: blocks");
    for (k, (b, w)) in found.iter().zip(want).enumerate() {
        assert_eq!(b.text, text(&w["text"]), "{what}: block {k}'s text");
        match &b.matrix {
            None => assert!(w["matrix"].is_null(), "{what}: block {k} has no matrix"),
            Some(m) => {
                let values: Vec<f64> = (0..m.rows)
                    .flat_map(|i| (0..m.cols).map(move |j| (i, j)))
                    .map(|(i, j)| m.at(i, j))
                    .collect();
                close(&values, &flat(&w["matrix"]), &format!("{what}: block {k}'s matrix"));
                let strings = |v: &Value| {
                    v.as_array()
                        .unwrap()
                        .iter()
                        .map(|s| text(s).to_string())
                        .collect::<Vec<_>>()
                };
                assert_eq!(b.rows, strings(&w["rows"]), "{what}: block {k}'s rows");
                assert_eq!(b.cols, strings(&w["cols"]), "{what}: block {k}'s columns");
                assert_eq!(b.title, text(&w["title"]), "{what}: block {k}'s title");
                let tint: Option<Vec<bool>> = b.tint.as_ref().map(|t| t.iter().flatten().copied().collect());
                let want_tint: Option<Vec<bool>> = w["tint"].as_array().map(|rows| {
                    rows.iter()
                        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()))
                        .collect()
                });
                assert_eq!(tint, want_tint, "{what}: block {k}'s tint");
            }
        }
    }
}

#[allow(clippy::type_complexity)]
fn panels(state: &BuilderState, run: Option<&LiveBuilder>, display: &mut Display, w: &Value, what: &str) {
    let at = |k: &str| format!("{what}: {k}");
    let rot = &state.rotor;
    let rpm = run.map_or(state.rpm, |r| r.rpm());
    let s = vb::swept(rot, state.top_rpm);
    let curve_ = vb::steady(rot, state.top_rpm);
    let probe = vb::probe_at(state);
    // the side view and the free body first, as the Python's dict has them: each updates the display's scales
    let side = vb::side_view(state, run, display, 1.0);
    let (fb, what_body) = vb::free_body(state, run, display);
    let ws = &w["side"];
    match &side.q {
        Some(q) => close(q, &flat(&ws["q"]), &at("side q")),
        None => assert!(ws["q"].is_null(), "{}", at("side q")),
    }
    close(&[side.gain], &[number(&ws["gain"])], &at("gain"));
    let strokes = ws["strokes"].as_array().unwrap();
    assert_eq!(side.strokes.len(), strokes.len(), "{}", at("strokes"));
    for (k, (s, w)) in side.strokes.iter().zip(strokes).enumerate() {
        assert_eq!(
            s.level as f64,
            number(&w["level"]),
            "{}",
            at(&format!("stroke {k}'s level"))
        );
        close(&s.z, &flat(&w["z"]), &at(&format!("stroke {k}'s z")));
        let scale = flat(&ws["q"]).iter().fold(1e-12_f64, |m, x| m.max(x.abs()));
        close_to(&s.y, &flat(&w["y"]), scale, 1e-6, &at(&format!("stroke {k}'s y")));
    }
    let pushes: Vec<f64> = side.pushes.iter().flat_map(|p| [p.z, p.size]).collect();
    let want: Vec<f64> = ws["pushes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|p| [number(&p["z"]), number(&p["size"])])
        .collect();
    close_to(&pushes, &want, 1.0, 1e-6, &at("pushes"));
    assert_eq!(side.text, text(&ws["text"]), "{}", at("readout"));
    body(&fb, &w["body"], &at("free body"));
    assert_eq!(what_body, text(&w["what"]), "{}", at("what's cut free"));
    let whirl = vb::whirl_view(run);
    match whirl {
        None => assert!(w["whirl"].is_null()),
        Some(f) => {
            let ww = &w["whirl"];
            close(&f.q, &flat(&ww["q"]), &at("3D q"));
            assert_eq!(f.orbits.len() as f64, number(&ww["orbits"]), "{}", at("orbits"));
            let lengths: Vec<f64> = f.orbits.iter().map(|o| o.len() as f64).collect();
            assert_eq!(lengths, flat(&ww["lengths"]), "{}", at("orbits' lengths"));
            let ends: Vec<f64> = f
                .orbits
                .iter()
                .flat_map(|o| [o[0], o[o.len() - 1]].into_iter().flatten())
                .collect();
            close_to(&ends, &flat(&ww["ends"]), vb::WHIRL, 1e-6, &at("orbits' ends"));
        }
    }
    let rows: Vec<Vec<String>> = vb::mode_rows(rot, rpm).into_iter().map(|r| r.to_vec()).collect();
    let want_rows: Vec<Vec<String>> = w["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|s| text(s).to_string()).collect())
        .collect();
    assert_eq!(rows, want_rows, "{}", at("modes' table"));
    assert_eq!(vb::summary(rot, rpm), text(&w["summary"]), "{}", at("summary"));
    match &s {
        Err(e) => assert_eq!(e, text(&w["campbell"]), "{}", at("Campbell")),
        Ok(sw) => {
            let c = vb::campbell_view(state, sw, rpm);
            let wc = &w["campbell"];
            pair(&c.forward, &wc["forward"], &at("forward"));
            pair(&c.backward, &wc["backward"], &at("backward"));
            pair(&c.zeta_forward, &wc["zeta_forward"], &at("ζ forward"));
            pair(&c.zeta_backward, &wc["zeta_backward"], &at("ζ backward"));
            pair(&c.one_x, &wc["one_x"], &at("1X"));
            pair(&c.sharp, &wc["sharp"], &at("criticals"));
            pair(&c.soft, &wc["soft"], &at("damped crossings"));
            match (c.onset, wc["onset"].as_f64()) {
                (None, None) => {}
                (Some(f), Some(g)) => close(&[f], &[g], &at("onset")),
                (f, g) => panic!("{}: {f:?} against {g:?}", at("onset")),
            }
            close(
                &[c.top, c.hz_top],
                &[number(&wc["top"]), number(&wc["hz_top"])],
                &at("Campbell's ranges"),
            );
            close(
                &[c.zeta_range.0, c.zeta_range.1],
                &flat(&wc["zeta_range"]),
                &at("ζ range"),
            );
            assert_eq!(c.note, text(&wc["note"]), "{}", at("Campbell note"));
            assert_eq!(c.zeta_note, text(&wc["zeta_note"]), "{}", at("ζ note"));
        }
    }
    let r = vb::response_view(state, run, curve_.as_ref().ok(), s.as_ref().ok());
    let wr = &w["response"];
    curve(&r.rpm, &wr["rpm"], &at("response rpm"));
    curve(&r.orbit, &wr["orbit"], &at("response orbit"));
    // the lag at 1e-5 of a turn: near a peak it turns fast with the speed
    if wr["lag"].get("size").is_none() {
        close_to(&r.lag, &flat(&wr["lag"]), 360.0, 1e-5, &at("response lag"));
    } else {
        curve(&r.lag, &wr["lag"], &at("response lag"));
    }
    let points = wr["points"].as_array().unwrap();
    assert_eq!(r.points.len(), points.len(), "{}", at("points"));
    for (p, wp) in r.points.iter().zip(points) {
        curve(&p.rpm, &wp["rpm"], &at("points' rpm"));
        curve(&p.orbit, &wp["orbit"], &at("points' orbit"));
        assert_eq!(p.stale, wp["stale"].as_bool().unwrap(), "{}", at("points stale"));
    }
    let crit: Vec<f64> = r
        .criticals
        .iter()
        .flat_map(|(a, f)| [*a, f64::from(*f as u8)])
        .collect();
    let want_crit: Vec<f64> = wr["criticals"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|c| [number(&c[0]), f64::from(c[1].as_bool().unwrap() as u8)])
        .collect();
    close(&crit, &want_crit, &at("response criticals"));
    close(&[r.top], &[number(&wr["top"])], &at("response top"));
    assert_eq!(r.note, text(&wr["note"]), "{}", at("response note"));
    assert_eq!(
        vb::assembly_view(state, rpm).note,
        text(&w["assembly"]),
        "{}",
        at("assembly note")
    );
    assert_eq!(probe as f64, number(&w["probe"]), "{}", at("probe"));
    assert_eq!(vb::body_part(state), selection(&w["body_part"]), "{}", at("body part"));
    if let Some(run) = run {
        let f = vb::flexibility(run, probe);
        close(&[f], &[number(&w["flexibility"])], &at("flexibility"));
        let h = vb::hand_force(run, probe, 1e-3);
        let want = complex(&w["hand"]);
        close(&[h.re, h.im], &[want.re, want.im], &at("hand"));
        let t = vb::tap_impulse(run, probe);
        let want = complex(&w["tap"]);
        close(&[t.re, t.im], &[want.re, want.im], &at("tap"));
        close(&[vb::recent_reach(run)], &[number(&w["reach"])], &at("reach"));
    }
}

fn run_frames(
    state: &BuilderState,
    run: &mut LiveBuilder,
    display: &mut Display,
    between: &mut dyn FnMut(usize, &mut LiveBuilder),
) {
    for f in 0..FRAMES {
        between(f, run);
        run.advance(1.0 / 60.0);
        vb::side_view(state, Some(run), display, 1.0);
        vb::free_body(state, Some(run), display);
    }
}

#[test]
fn every_trials_panels_are_the_pythons() {
    let data = fixture("builder_views");
    let cases = data["cases"].as_object().unwrap();
    for (name, c) in cases {
        let st = state(&c["inputs"]["state"]);
        let w = &c["outputs"];
        match name.as_str() {
            "can't be worked out" => {
                let side = vb::side_view(&st, None, &mut Display::default(), 1.0);
                assert_eq!(side.text, text(&w["side"]["text"]), "{name}: readout");
                assert_eq!(vb::summary(&st.rotor, st.rpm), text(&w["summary"]), "{name}: summary");
                blocks(&vb::assembly_view(&st, st.rpm).blocks, &w["assembly"]["blocks"], name);
                assert_eq!(
                    vb::free_body(&st, None, &mut Display::default()).1,
                    text(&w["body"]),
                    "{name}"
                );
            }
            "pushed, let go, tapped" => {
                let mut run = vb::live(&st).unwrap();
                let mut display = Display::default();
                let mut hands = |f: usize, run: &mut LiveBuilder| {
                    if f == 10 {
                        let force = vb::hand_force(run, 3, 2e-3);
                        run.push(3, force);
                    } else if f == 20 {
                        run.push(3, c64::new(0.0, 0.0));
                        let blow = vb::tap_impulse(run, 5);
                        run.tap(5, blow);
                    }
                };
                run_frames(&st, &mut run, &mut display, &mut hands);
                panels(&st, Some(&run), &mut display, w, name);
            }
            "edited as it runs" => {
                let edited = state(&c["inputs"]["edited"]);
                let mut run = vb::live(&st).unwrap();
                let mut display = Display::default();
                let stiffer = edited.rotor.clone();
                let mut edit = |f: usize, run: &mut LiveBuilder| {
                    if f == 15 {
                        assert!(run.set_rotor(stiffer.clone()).unwrap());
                    }
                };
                run_frames(&st, &mut run, &mut display, &mut edit);
                panels(&edited, Some(&run), &mut display, w, name);
            }
            _ => {
                let mut run = vb::live(&st).unwrap();
                let mut display = Display::default();
                run_frames(&st, &mut run, &mut display, &mut |_, _| {});
                panels(&st, Some(&run), &mut display, w, name);
            }
        }
    }
}

#[test]
fn the_assembly_tab_is_the_pythons() {
    let data = fixture("builder_views");
    for (name, c) in data["assembly"].as_object().unwrap() {
        let st = state(&c["state"]);
        let view = vb::assembly_view(&st, number(&c["rpm"]));
        assert_eq!(view.note, text(&c["view"]["note"]), "{name}: note");
        blocks(&view.blocks, &c["view"]["blocks"], name);
    }
}
