//! Every page and tab paused, and running where the page has motion, its frames timed (#950 B6, P3-8): a page that
//! redoes a solve every frame while nothing moves (P-2: the Virtual modal test's exact FRF, Jeffcott's rest
//! frequencies, Torsional's modes, the Rotor builder's assembly), or one whose tab re-solves what the run hasn't
//! changed, shows here as a slow frame, long before a Mac run would.

use std::time::Instant;

use egui_kittest::Harness;
use vib_app::{data, look, page};

/// A paused frame's time (the median of five, past the first two, where a page builds what it keeps), in this test
/// build: the app unoptimized, the models at opt-level 2. The slowest reads about 30 ms here (the Rotor builder's
/// first tab) and a CI runner's about twice that; a frame that re-solves a model reads in hundreds. One over the
/// budget is measured again before it fails: a busy runner once read the Rotor builder's 30 ms frame at 105 ms.
const BUDGET_MS: f64 = 100.0;

#[test]
fn every_page_and_tab_paints_paused_within_its_budget() {
    let theme = data::themes().remove(0);
    let mut times: Vec<(f64, String)> = Vec::new();
    for info in data::course().iter().flat_map(|g| g.pages.clone()) {
        let made = page::make(&info);
        let tabs = made.tab_names().len().max(1);
        let theme = theme.clone();
        let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
            move |ui, page: &mut Box<dyn page::Page>| {
                look::install_fonts(ui.ctx());
                page.ui(ui, &theme)
            },
            made,
        );
        let moves = h.state().has_motion();
        for running in [false, true].into_iter().filter(|&r| !r || moves) {
            h.state_mut().set_running(running);
            for tab in 0..tabs {
                h.state_mut().set_tab(tab);
                h.run_steps(2); // built, laid out
                let how = if running { "running" } else { "paused" };
                let what = format!("{} tab {tab} {how}", info.attr);
                let mut ms = median_frame(&mut h);
                if ms > BUDGET_MS {
                    // a busy runner can stall five frames in a row; a page that re-solves is slow every time
                    eprintln!("{what}: {ms:.1} ms, over the budget once; measured again");
                    ms = median_frame(&mut h);
                }
                times.push((ms, what));
            }
        }
    }
    times.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (ms, what) in times.iter().take(15) {
        eprintln!("{ms:8.1} ms  {what}"); // the slowest, for `--nocapture`
    }
    let slow: Vec<_> = times.iter().filter(|(ms, _)| *ms > BUDGET_MS).collect();
    assert!(slow.is_empty(), "paused frames over {BUDGET_MS} ms: {slow:?}");
}

/// The median of five frames' times (ms).
fn median_frame<S>(h: &mut Harness<'_, S>) -> f64 {
    let mut frames: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            h.step();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    frames.sort_by(f64::total_cmp);
    frames[2]
}
