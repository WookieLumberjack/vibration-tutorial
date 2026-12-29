//! Variability & localization: run headless. Its
//! controls are found through AccessKit, as a screen reader finds them; a blade is clicked and the handles dragged
//! with the pointer on the drawn ring; the amplitudes settling, Roll, the sweep, the tabs, the trials and predictions
//! after play, Reset, Defaults, a practice setup and following the course's chain are driven through the page.

use crate::helpers::page_harness;
use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::page::Page;
use vib_app::ring_drawn::{NAME, RingView};
use vib_app::variability_page::{FORCES_NAME, TABS, VariabilityPage};
use vib_models::chain::ChainSystem;
use vib_models::practice::Draw;
use vib_models::variability_trials::{self as trials, TAB_FORCED, TAB_MODES, TAB_SCATTER, VariabilityState, deltas};
use vib_models::variability_views as view;

fn harness() -> Harness<'static, VariabilityPage> {
    page_harness(VariabilityPage::new())
}

fn trial(page: &VariabilityPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, VariabilityPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A place on the drawn ring, on the screen.
fn on_ring(h: &Harness<'static, VariabilityPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(NAME).rect();
    let (to, _) = RingView::mapping(rect);
    to(at)
}

/// A press and a release in place: a click.
fn click(h: &mut Harness<'static, VariabilityPage>, at: egui::Pos2) {
    h.hover_at(at);
    h.run();
    h.drag_at(at);
    h.run();
    h.drop_at(at);
    h.run();
}

/// A press at `from`, the pointer carried to `to` in steps, and a release there.
fn drag(h: &mut Harness<'static, VariabilityPage>, from: egui::Pos2, to: egui::Pos2) {
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=5 {
        h.hover_at(from + (to - from) * (k as f32 / 5.0));
        h.run();
    }
    h.drop_at(to);
    h.run();
}

struct Fixed(usize);

impl Draw for Fixed {
    fn below(&mut self, n: usize) -> usize {
        self.0 % n
    }
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        (0..n).collect()
    }
    fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        (0..n).take(k).collect()
    }
}

#[test]
fn every_control_is_named_and_it_opens_at_rest_at_the_tuned_resonance() {
    let mut h = harness();
    for name in [
        "Blades",
        "Coupling",
        "Mistuning",
        "Roll another pattern",
        "Engine order",
        "Frequency",
        "Sweep through the band",
        "Blade",
        "Its stiffness",
        "Trial",
        "Playback speed",
        NAME,
        FORCES_NAME,
        "Masses",
        "Scatter in the masses",
        "Scatter in the springs",
        "Scatter in the dampers",
        "Chains drawn",
        "Each mode's spread",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "Displacement against Time",
        "Response / tuned against Blade",
        "|Receptance| against Frequency",
        "Chains (density) against Frequency deviation",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert!(page.live.z.iter().all(|z| *z == 0.0), "at rest");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    let s = page
        .practice_state()
        .unwrap()
        .downcast_ref::<VariabilityState>()
        .unwrap();
    assert_eq!(
        (s.blades, s.engine_order, s.hz, s.sweep, s.tab),
        (12, 3, Some(16.692), false, TAB_SCATTER),
        "twelve blades, engine order 3 at its tuned resonance, the Scatter tab"
    );
    assert_eq!(s.masses.len(), 4, "the Scatter tab's chain, for Defaults and a spec");
    assert!(shown(&h, "Waiting for a whole period"), "the readout before it runs");
    assert!(shown(&h, "200 chains"), "the Scatter tab's table worked out");
    for (tab, plots) in [
        (
            TAB_MODES,
            ["Blade amplitude against Blade", "Blades moving against Mode frequency"],
        ),
        (
            TAB_FORCED,
            [
                "Blade amplitude against Frequency",
                "Worst blade / tuned against Mistuning",
            ],
        ),
    ] {
        h.state_mut().set_tab(tab);
        h.run();
        for plot in plots {
            assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
        }
    }
    assert!(shown(&h, "Whitehead's bound for 12 blades"), "the Forced tab's note");
    h.check_accessibility();
}

#[test]
fn the_amplitudes_build_and_settle_onto_the_steady_ones() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(2.0);
    h.run();
    assert!(shown(&h, "Building:"), "straight after the start it's building");
    h.state_mut().step(40.0);
    h.run();
    let bv = view::blades_view(&h.state().live);
    assert!(bv.error < view::SETTLED, "settled: {}", bv.error);
    assert!(
        (bv.ratio - 1.0).abs() < 0.01,
        "tuned: every blade as the tuned ring's, {}",
        bv.ratio
    );
    assert!(shown(&h, "Settled."), "the readout says so");
}

#[test]
fn a_click_picks_a_blade_and_the_handles_change_it_as_it_runs() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(3.0);
    h.run();
    let at = on_ring(&h, h.state().ring_view.blade_point(4).expect("blade 5 drawn"));
    click(&mut h, at);
    assert_eq!(h.state().state.blade, 4, "blade 5 picked");
    let spot = h
        .state()
        .ring_view
        .spot("blade", 2)
        .expect("a handle on blade 3's spring");
    let r = spot.0.hypot(spot.1);
    let out = (spot.0 + 0.1 * spot.0 / r, spot.1 + 0.1 * spot.1 / r);
    let (from, to) = (on_ring(&h, spot), on_ring(&h, out));
    drag(&mut h, from, to);
    let page = h.state();
    assert_eq!(page.state.blade, 2, "the grip picked its blade");
    let d = deltas(&page.state)[2];
    assert!(d > 0.015, "stiffer, by about 2 % for 0.1 out: {d}");
    assert!((page.live.deltas[2] - d).abs() < 1e-12, "the run has it");
    assert_eq!(page.state.pattern.len(), 12, "a pattern by hand now");
    assert!(!page.live.edits.is_empty(), "the change marked");
    assert!(page.live.t >= 3.0, "the run carries on");
    let spot = h.state().ring_view.spot("coupling", 0).expect("the coupling's handle");
    let before = h.state().state.coupling;
    let r = spot.0.hypot(spot.1);
    let (from, to) = (
        on_ring(&h, spot),
        on_ring(&h, (spot.0 * (r - 0.1) / r, spot.1 * (r - 0.1) / r)),
    );
    drag(&mut h, from, to);
    let after = h.state().state.coupling;
    assert!(after < 0.9 * before, "weaker coupling: {after} from {before}");
    assert!((h.state().live.ring.coupling - after / 100.0).abs() < 1e-12);
}

#[test]
fn roll_draws_another_pattern_and_the_sweep_climbs_through_the_band() {
    let mut h = harness();
    let s = VariabilityState {
        mistuning: 2.0,
        ..h.state().state.clone()
    };
    h.state_mut().field("mistuning", s);
    let first = h.state().live.deltas.clone();
    assert!(view::BLADE_R > 0.0 && first.iter().any(|d| *d != 0.0), "mistuned");
    h.state_mut().roll();
    let page = h.state();
    assert_eq!(page.state.seed, 2, "the next seed");
    assert_ne!(page.live.deltas, first, "another pattern");
    let s = VariabilityState {
        sweep: true,
        ..h.state().state.clone()
    };
    h.state_mut().field("sweep", s);
    h.state_mut().set_running(true);
    let start = h.state().live.drive.freq;
    h.state_mut().step(20.0);
    h.run();
    let page = h.state();
    assert!(page.live.drive.sweep > 0.0, "sweeping");
    assert!(
        (page.live.drive.freq - start - 0.2).abs() < 1e-6,
        "0.01 Hz/s for 20 s: {} from {start}",
        page.live.drive.freq
    );
    assert!(shown(&h, "sweeping, now"), "the readout's");
}

#[test]
fn every_trial_sets_it_going_and_predictions_come_after_play() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        if h.state().trial_box.asks(i) {
            continue;
        }
        h.state_mut().load_trial(i);
        let page = h.state();
        assert!(page.running, "{} starts it", page.trials[i].name);
        assert_eq!(page.state.tab, page.trials[i].tab, "{}'s tab", page.trials[i].name);
    }
    let i = trial(h.state(), "Mistune one blade");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().live.deltas[0], -0.05, "blade 1 5 % softer");
    assert_eq!(h.state().live.drive.freq, 16.231, "at the tuned ring's resonance");
    assert!(!h.state().trial_box.played);
    h.state_mut().set_blade(3, 2.0); // the reader handles it ...
    h.state_mut().step(11.0); // ... and watches
    assert!(h.state().trial_box.played, "played once it's run 10 s past a change");
    let asked = trial(h.state(), "Weak coupling");
    assert!(h.state().trial_box.asks(asked), "Weak coupling asks first");
    let t = h.state().trials[asked].clone();
    h.state_mut().apply_trial(&t);
    assert!(h.state().running);
    assert_eq!(h.state().state.coupling, 0.5);
    let i = trial(h.state(), "Masses scatter too");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().state.mass, 5.0, "the masses scattered");
    assert_eq!(h.state().followed.n(), 4, "the uniform chain, handed to the course");
}

#[test]
fn paused_it_scrubs_back() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(4.0);
    h.state_mut().set_running(false);
    let t = h.state().live.t;
    assert_eq!(h.state().scrub, Some(t), "paused: the scrub at the end");
    h.state_mut().scrub = Some(t - 2.0);
    h.run();
    assert!(shown(&h, "paused at"), "the clock reads the time scrubbed to");
}

#[test]
fn reset_and_defaults_put_it_back() {
    let mut h = harness();
    let i = trial(h.state(), "Mistune one blade");
    h.state_mut().load_trial(i);
    h.state_mut().step(5.0);
    h.state_mut().reset();
    let page = h.state();
    assert!(page.live.t == 0.0 && !page.running && page.live.z.iter().all(|z| *z == 0.0));
    h.state_mut().set_tab(TAB_MODES);
    h.state_mut().defaults();
    h.run();
    let opened = VariabilityPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        VariabilityState {
            tab: TAB_MODES,
            ..opened.state.clone()
        },
        "as it opened, the tab kept"
    );
    assert_eq!(page.live.n(), 12);
    assert!(page.trial_box.picked.is_none());
}

#[test]
fn it_follows_the_course_chain_for_the_scatter_and_blades_make_a_new_ring() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(2.0);
    let three = ChainSystem::uniform(3, 1.0, 400.0, 2.0).unwrap();
    h.state_mut().follow_chain(&three);
    h.run();
    let page = h.state();
    assert!(page.chain().unwrap().same_as(&three));
    assert_eq!(page.state.masses.len(), 3, "the state has it");
    assert!(page.live.t > 0.0, "the ring runs on: the chain is the Scatter tab's");
    assert_eq!(
        page.chains.as_ref().unwrap().2.nominal_freqs.len(),
        3,
        "the chains worked out again"
    );
    let s = VariabilityState {
        blades: 8,
        ..h.state().state.clone()
    };
    h.state_mut().field("blades", s);
    let page = h.state();
    assert_eq!(page.live.n(), 8, "a new ring");
    assert!(page.running && page.live.t == 0.0, "from rest, going on as it was");
    let want = trials::engine_hz(&trials::ring(&page.state), 3);
    assert_eq!(
        page.state.hz,
        Some(format!("{want:.3}").parse().unwrap()),
        "at the new ring's engine order 3 resonance"
    );
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::variability_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "ring-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, VariabilityPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<VariabilityState>()
            .unwrap()
            .clone()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(2);
    assert!(!goal(&state(&h)).iter().all(|r| r.met), "its setup doesn't meet it");
    h.state_mut().load_setup(&design);
    h.run_steps(2);
    assert!(goal(&state(&h)).iter().all(|r| r.met), "its design does");
}

#[test]
fn the_forced_tabs_curve_is_worked_out_off_the_frame_and_few_are_kept() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_FORCED);
    h.run();
    assert!(
        !h.state().curve_pending(),
        "the first curve worked out as the tab shows"
    );
    assert_eq!(h.state().curves_kept(), 1);
    for i in 1..=12 {
        let next = VariabilityState {
            coupling: 2.0 + 0.25 * i as f64,
            ..h.state().state.clone()
        };
        h.state_mut().field("coupling", next);
        let began = std::time::Instant::now();
        h.step();
        assert!(
            began.elapsed().as_secs_f64() < 0.05,
            "a coupling change doesn't wait on its curve"
        );
        for _ in 0..400 {
            if !h.state().curve_pending() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            h.step(); // the frame hears the worker
        }
        assert!(!h.state().curve_pending(), "the curve came in");
        h.run();
    }
    assert_eq!(h.state().curves_kept(), 8, "the oldest curves dropped");
    let r = &h.state().live.ring;
    let want = view::curve(r.blades, r.coupling, h.state().live.drive.engine_order);
    let fv = view::forced_view(r, &h.state().live.deltas, h.state().live.drive.engine_order, &want);
    assert!(shown(&h, &fv.note), "the newest ring's curve shown once in");
}
