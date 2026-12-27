//! The README's and docs' screenshots, taken from the egui app (#950 A8), as `scripts/readme_screenshots.py` took
//! them from the Python's:
//!
//! ```text
//! cargo run -p vib-app --example screenshots -- <folder>              # all of them
//! cargo run -p vib-app --example screenshots -- <folder> chirp pluck  # just these (the names below)
//! ```
//!
//! `scripts/egui_screenshots.py` runs it and writes `docs/images/<name>.png` in a 256-color palette.
//!
//! Each shot builds a fresh shell in a headless harness (egui_kittest) and draws it through wgpu: no window, no
//! display, and on a machine without a GPU, a software adapter (Mesa's lavapipe, Direct3D 12's WARP). It sets up
//! the state its caption (in docs/) describes, as the Python's script did, through the pages' own fields and
//! methods, steps the page in simulated time (`Page::step`, the parity check's), and pauses it, so a rerun takes the
//! same picture. Run it after a visible change, then check that the captions' numbers still match the images.
//!
//! The window is 1440 × 900, the size the timings run at; the course list is hidden but in the README's shot.

use std::path::{Path, PathBuf};

use egui_kittest::Harness;
use vib_app::look;
use vib_app::page::Page;
use vib_app::shell::Shell;
use vib_models::chain::ChainSystem;
use vib_models::sim_trials::{COORD_ENERGY, COORD_FORCES, COORD_MODAL, SimTrial};

const SIZE: [f32; 2] = [1440.0, 900.0];
/// Frames drawn before the picture: a legend finds its corner, a plot its axes' room.
const SETTLE_FRAMES: usize = 6;

/// One picture: its file's name, its theme and how it's set up.
struct Shot {
    name: &'static str,
    theme: &'static str,
    list: bool,
    /// Left running (a mass held mid-drag shows only while its page runs); every other shot is paused.
    running: bool,
    set_up: fn(&mut Shell),
}

const fn shot(name: &'static str, set_up: fn(&mut Shell)) -> Shot {
    Shot {
        name,
        theme: "Light",
        list: false,
        running: false,
        set_up,
    }
}

// ------------------------------------------------------------------ helpers

/// Page `attr` made as the shell makes it (following the course's chain and rotor), then set up by `f`.
fn on<P: Page + 'static>(shell: &mut Shell, attr: &str, page: P, f: impl FnOnce(&mut P)) {
    let mut page = page;
    if page.chain().is_some() {
        page.follow_chain(&shell.chain().clone());
    }
    if page.rotor().is_some() {
        let (rotor, top) = shell.rotor().clone();
        page.follow_rotor(&rotor, top);
    }
    f(&mut page);
    // what the page now holds becomes the course's, as a trial's change does, so showing it doesn't put it back
    if let Some(c) = page.chain() {
        shell.set_chain(c.clone());
    }
    if let Some((r, top)) = page.rotor() {
        shell.set_rotor(r.clone(), top);
    }
    shell.set_page(attr, Box::new(page));
    shell.show(attr);
}

/// The Thing to try whose name starts with `start`, loaded.
fn trial(page: &mut dyn Page, start: &str) {
    let names = page.trial_names();
    let i = names
        .iter()
        .position(|n| n.starts_with(start))
        .unwrap_or_else(|| panic!("no trial {start:?} in {names:?}"));
    page.load_trial(i);
    if let Some(b) = page.trial_box() {
        b.picked = Some(i); // the Things to try box names it, as when picked there
    }
    if page.has_motion() && !page.running() {
        page.set_running(true); // as a trial picked in the box starts its page
    }
}

/// The tab whose name starts with `start`.
fn tab(page: &mut dyn Page, start: &str) {
    let names = page.tab_names();
    let i = names
        .iter()
        .position(|n| n.starts_with(start))
        .unwrap_or_else(|| panic!("no tab {start:?} in {names:?}"));
    page.set_tab(i);
}

/// Paused where it is (a page that simulates as it runs shows its scrub).
fn pause(page: &mut dyn Page) {
    if page.running() {
        page.set_running(false);
    }
}

// ------------------------------------------------------------------ the Simulation page

use vib_app::sim_page::{SimPage, TAB_DAMPING};

/// The Simulation page set up as `t` says (a chain, a force, how it shows them) and run `seconds`.
fn sim(shell: &mut Shell, t: SimTrial, seconds: f64, f: impl FnOnce(&mut SimPage)) {
    on(shell, "sim_page", SimPage::new(), |p| {
        p.apply_trial(&t);
        p.run_for(seconds);
        f(p);
    });
}

/// The opening chain with its first damper at `c`.
fn c1(c: f64) -> Vec<(usize, f64)> {
    vec![(0, c)]
}

fn main_window(shell: &mut Shell) {
    let t = SimTrial {
        tune: 2,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 6.0, |p| p.selected = Some(1));
}

fn dark_theme(shell: &mut Shell) {
    let t = SimTrial {
        damping: c1(15.0),
        state_space: true,
        coords: COORD_MODAL,
        tune: 2,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 11.0, |p| p.selected = Some(2));
}

fn pluck(shell: &mut Shell) {
    // m2 pulled out and let go, its energy shown by mode, then caught again mid-swing and held
    let t = SimTrial {
        by_mode: true,
        window: 4.0,
        ..Default::default()
    };
    sim(shell, t, 0.0, |p| {
        p.drag_mass(1, 0.16);
        p.running = true;
        p.run_for(3.1);
        p.chain.held = Some(1);
        p.drag_mass(1, -0.06);
    });
}

fn chirp(shell: &mut Shell) {
    let t = SimTrial {
        kind: Some(vib_models::forcing::ForceKind::Chirp),
        sweep: Some((2.0, 7.0, 40.0)),
        window: 40.0,
        coords: COORD_MODAL,
        frf_tab: true,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 36.3, |_| {});
}

fn base_excitation(shell: &mut Shell) {
    let t = SimTrial {
        base: Some((5.0, 1.6)),
        window: 4.0,
        frf_tab: true,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 30.3, |_| {});
}

fn damping_sweep(shell: &mut Shell) {
    let t = SimTrial {
        damping_tab: true,
        tune: 1,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 0.0, |p| {
        for c in [0.5, 2.0, 5.0, 15.0, 50.0, 200.0, 1000.0] {
            let s = p.system().clone();
            let mut d = s.damping().to_vec();
            d[0] = c;
            p.set_system(
                ChainSystem::new(
                    s.masses().to_vec(),
                    s.stiffness().to_vec(),
                    d,
                    s.friction().to_vec(),
                    s.static_ratio(),
                )
                .expect("a chain"),
            );
            p.run_for(0.8);
            p.settle_damping(true);
        }
        p.shown.curves = true;
        p.settle_damping(true);
        p.tab = TAB_DAMPING;
    });
}

fn tuned_mass_damper(shell: &mut Shell) {
    let t = SimTrial {
        preset: "Tuned mass damper".into(),
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 12.7, |_| {});
}

fn classical_release_nonproportional(shell: &mut Shell) {
    let t = SimTrial {
        damping: c1(15.0),
        window: 2.05,
        release: Some(2),
        ..Default::default()
    };
    sim(shell, t, 1.96, |_| {});
}

fn state_space_release(shell: &mut Shell) {
    let t = SimTrial {
        damping: c1(15.0),
        state_space: true,
        window: 2.12,
        release: Some(4),
        ..Default::default()
    };
    sim(shell, t, 1.97, |_| {});
}

fn modal_coordinates(shell: &mut Shell) {
    let t = SimTrial {
        damping: c1(15.0),
        coords: COORD_MODAL,
        window: 2.05,
        release: Some(2),
        ..Default::default()
    };
    sim(shell, t, 2.07, |_| {});
}

fn energy_by_mode(shell: &mut Shell) {
    let t = SimTrial {
        damping: c1(15.0),
        coords: COORD_MODAL,
        by_mode: true,
        window: 2.05,
        release: Some(2),
        ..Default::default()
    };
    sim(shell, t, 0.8, |_| {});
}

fn energy_history(shell: &mut Shell) {
    let t = SimTrial {
        coords: COORD_ENERGY,
        freq_hz: Some(1.0),
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 8.3, |p| p.selected = Some(0));
}

fn element_forces(shell: &mut Shell) {
    let t = SimTrial {
        kind: Some(vib_models::forcing::ForceKind::Step),
        coords: COORD_FORCES,
        apply: true,
        ..Default::default()
    };
    sim(shell, t, 9.3, |_| {});
}

fn frequency_response(shell: &mut Shell) {
    let t = SimTrial {
        frf_tab: true,
        tune: 2,
        ..Default::default()
    };
    sim(shell, t, 0.0, |_| {});
}

// ------------------------------------------------------------------ the other chain pages

use vib_app::cms_page::CmsPage;
use vib_app::coupling_page::CouplingPage;
use vib_app::frf_page::FrfPage;
use vib_app::mounts_page::MountsPage;

/// The course's chain changed to `system` (as the Simulation page's boxes would), for the pages that follow it.
fn chain_to(shell: &mut Shell, system: ChainSystem) {
    shell.set_chain(system);
}

fn frf_matrix(shell: &mut Shell) {
    on(shell, "frf_page", FrfPage::new(), |p| {
        p.set_ticked(3, false);
        p.pick_cell(0, 3, false);
    });
}

fn frf_antiresonances(shell: &mut Shell) {
    on(shell, "frf_page", FrfPage::new(), |p| trial(p, "Opposite signs"));
}

fn frf_forces(shell: &mut Shell) {
    on(shell, "frf_page", FrfPage::new(), |p| {
        trial(p, "Which force made it?");
        p.lam_at_corner();
    });
}

fn modal_coupling(shell: &mut Shell) {
    let c = shell.chain().clone();
    let (mut m, mut k, mut d) = (c.masses().to_vec(), c.stiffness().to_vec(), c.damping().to_vec());
    for i in [2, 3] {
        (m[i], k[i], d[i]) = (0.1, 40.0, 0.2);
    }
    chain_to(
        shell,
        ChainSystem::new(m, k, d, c.friction().to_vec(), c.static_ratio()).expect("a chain"),
    );
    on(shell, "coupling_page", CouplingPage::new(), |_| {});
}

/// The Substructuring page on 8 masses, cut after the masses in `cuts` (1-based), each part keeping `kept` modes.
fn cms(shell: &mut Shell, cuts: &[usize], kept: usize, method: &str, f: impl FnOnce(&mut CmsPage)) {
    chain_to(shell, ChainSystem::uniform(8, 1.0, 400.0, 2.0).expect("a chain"));
    on(shell, "cms_page", CmsPage::new(), |p| {
        p.set_method(method);
        for &i in cuts {
            p.toggle_cut(i);
        }
        p.set_all_kept(kept);
        f(p);
    });
}

fn substructuring_three(shell: &mut Shell) {
    cms(shell, &[2, 5], 1, "craig-bampton", |p| {
        tab(p, "Basis");
        p.pick_row(3);
    });
}

/// A harmonic force at the tip, at the whole chain's mode 4, switched on.
fn drive_at_mode_4(drive: &mut vib_app::cms_runs::Drive, full: &vib_models::modal::ModalResult) {
    drive.set_kind(vib_models::forcing::ForceKind::Harmonic);
    drive.force.settings.freq_hz = full.modes[3].omega_n / std::f64::consts::TAU;
    drive.press();
}

fn substructuring_time(shell: &mut Shell) {
    cms(shell, &[3], 1, "craig-bampton", |p| {
        tab(p, "Time");
        p.time.reset();
        drive_at_mode_4(&mut p.time.drive, &p.full);
        p.time.step(9.36);
    });
}

fn substructuring_recovery(shell: &mut Shell) {
    cms(shell, &[3], 2, "craig-bampton", |p| {
        tab(p, "Back expansion");
        p.recovery.select(1, Some(1)); // m2, and the spring k2
        p.recovery.reset();
        drive_at_mode_4(&mut p.recovery.drive, &p.full);
        p.recovery.step(10.06);
    });
}

fn substructuring_compare(shell: &mut Shell) {
    cms(shell, &[3], 1, "rubin", |p| {
        tab(p, "Compare");
        p.pick_row(2);
    });
}

fn rigid_mounts(shell: &mut Shell) {
    on(shell, "mounts_page", MountsPage::new(), |p| {
        trial(p, "Mounts below the center of mass");
        p.state.curves = true;
        p.step(1.4);
    });
}

fn rigid_mounts_response(shell: &mut Shell) {
    on(shell, "mounts_page", MountsPage::new(), |p| {
        trial(p, "Run up through the modes");
        p.step(8.5);
        p.state.theory = true;
    });
}

// ------------------------------------------------------------------ Testing

use vib_app::measurements_page::MeasurementsPage;
use vib_app::oma_page::OmaPage;
use vib_app::planning_page::PlanningPage;
use vib_app::test_page::ModalTestPage;
use vib_app::updating_page::UpdatingPage;
use vib_app::variability_page::VariabilityPage;

/// The Virtual modal test on trial `name` (None: as it opens, started), run until its averages are in, on tab
/// `on_tab`.
fn modal_test(shell: &mut Shell, name: Option<&str>, on_tab: &str) {
    on(shell, "test_page", ModalTestPage::new(), |p| {
        match name {
            Some(n) => trial(p, n),
            None => p.set_running(true),
        }
        for _ in 0..200 {
            if p.live.done() {
                break;
            }
            p.step(50.0);
        }
        tab(p, on_tab);
    });
}

fn virtual_modal_test(shell: &mut Shell) {
    modal_test(shell, None, "Measurement");
}

fn modal_extraction(shell: &mut Shell) {
    modal_test(shell, Some("Force noise: H1 against H2"), "Stabilization");
}

fn modal_test_complex(shell: &mut Shell) {
    modal_test(shell, Some("One damper at the base: complex modes"), "Modes");
}

/// OMA on trial `name` (None: as it opens, started), run until its record is in, on tab `on_tab`.
fn oma_on(shell: &mut Shell, name: Option<&str>, on_tab: &str) {
    on(shell, "oma_page", OmaPage::new(), |p| {
        match name {
            Some(n) => trial(p, n),
            None => p.set_running(true),
        }
        let seconds = p.live.settling() + p.live.ambient.duration + 10.0;
        p.step(seconds);
        tab(p, on_tab);
    });
}

fn oma(shell: &mut Shell) {
    oma_on(shell, None, "Spectrum");
}

fn oma_ssi(shell: &mut Shell) {
    oma_on(shell, Some("A machine near a mode"), "Modes");
}

/// Rotor measurements on trial `name`, run up and coasted down, on tab `on_tab`.
fn measurements(shell: &mut Shell, name: &str, on_tab: &str) {
    on(shell, "rotor_measurements_page", MeasurementsPage::new(), |p| {
        trial(p, name);
        for _ in 0..200 {
            if p.live.as_ref().is_none_or(|l| l.finished()) {
                break;
            }
            p.step(5.0);
        }
        tab(p, on_tab);
    });
}

fn rotor_measurements(shell: &mut Shell) {
    measurements(shell, "45° probes on a split critical", "Bode");
}

fn rotor_measurements_fit(shell: &mut Shell) {
    measurements(shell, "A fast run-up", "Fit");
}

fn model_updating(shell: &mut Shell) {
    on(shell, "updating_page", UpdatingPage::new(), |p| {
        p.set_running(true);
        p.step(100.0);
        tab(p, "Correlation");
    });
}

fn model_updating_springs(shell: &mut Shell) {
    on(shell, "updating_page", UpdatingPage::new(), |p| {
        trial(p, "Update: find the stiff spring");
        p.step(20.0);
        for _ in 0..4 {
            p.update_step();
            p.step(1.0);
        }
        p.step(150.0);
        tab(p, "Updating");
    });
}

fn test_planning(shell: &mut Shell) {
    on(shell, "planning_page", PlanningPage::new(), |p| {
        trial(p, "Move the force");
        p.step(400.0);
        tab(p, "ODS");
    });
}

fn variability(shell: &mut Shell) {
    on(shell, "variability_page", VariabilityPage::new(), |p| {
        trial(p, "Mistune one blade");
        p.step(40.0);
    });
}

// ------------------------------------------------------------------ Nonlinear and flow

use vib_app::duffing_page::DuffingPage;
use vib_app::fluid_page::FluidPage;
use vib_app::self_page::SelfPage;

fn duffing_jump(shell: &mut Shell) {
    on(shell, "duffing_page", DuffingPage::new(), |p| {
        trial(p, "Hardening spring: up, then down");
        p.state.theory = true;
        for _ in 0..2000 {
            if !p.live.sweeping() {
                break;
            }
            p.step(1.0);
        }
    });
}

fn duffing_pump(shell: &mut Shell) {
    on(shell, "duffing_page", DuffingPage::new(), |p| {
        trial(p, "Pump a hardening spring");
        p.step(40.0);
        tab(p, "Ince");
        p.state.theory = true;
    });
}

fn fluid_structure(shell: &mut Shell) {
    on(shell, "fluid_page", FluidPage::new(), |p| {
        for name in ["Close the gap", "A light body", "A cylinder in water"] {
            trial(p, name);
            p.step(6.0);
        }
        p.state.theory = true;
        p.step(0.13); // mid-swing: the flow at its strongest
    });
}

fn liquid_damper(shell: &mut Shell) {
    on(shell, "fluid_page", FluidPage::new(), |p| {
        trial(p, "A tuned liquid damper");
        for f in [0.44, 0.55, 0.5] {
            p.set_field("freq_hz", f);
            p.step(150.0);
        }
        p.state.theory = true;
    });
}

fn self_excited(shell: &mut Shell) {
    on(shell, "self_excited_page", SelfPage::new(), |p| {
        trial(p, "A wing speeding up");
        for speed in [5.0, 10.0, 14.0, 18.0, 22.0, 20.0] {
            let mut s = p.state.clone();
            (s.speed, s.start_mm) = (Some(speed), 3.0); // tapped from 3 mm at each speed
            p.apply_trial(&s);
            p.step(8.0);
        }
        p.state.theory = true;
    });
}

fn galloping(shell: &mut Shell) {
    on(shell, "self_excited_page", SelfPage::new(), |p| {
        trial(p, "Galloping's hysteresis");
        p.step(200.0);
        for wind in [5.0, 4.5, 6.0, 7.0, 7.5, 9.0, 7.5, 6.0, 5.0] {
            p.set_field("speed", wind);
            p.step(250.0);
        }
        p.state.theory = true;
    });
}

// ------------------------------------------------------------------ Rotating machines

use vib_app::bearings_page::BearingsPage;
use vib_app::builder_page::BuilderPage;
use vib_app::diagnostics_page::DiagnosticsPage;
use vib_app::gyroscope_page::GyroscopePage;
use vib_app::jeffcott_page::JeffcottPage;
use vib_app::stability_page::StabilityPage;
use vib_app::torsional_page::TorsionalPage;

fn jeffcott_live(shell: &mut Shell) {
    on(shell, "rotor_page", JeffcottPage::new(), |p| {
        trial(p, "Through the critical");
        tab(p, "Response");
        p.state.theory = true;
        p.step(9.0);
    });
}

fn stability_live(shell: &mut Shell) {
    on(shell, "stability_page", StabilityPage::new(), |p| {
        trial(p, "Internal damping");
        tab(p, "Stability");
        p.state.theory = true;
        for rpm in [1000.0, 2000.0, 3000.0] {
            p.state.target_rpm = Some(rpm);
            p.session.set_speed(&p.state);
            p.step(6.0);
            p.tap();
            p.step(1.2);
        }
    });
}

fn bearings_live(shell: &mut Shell) {
    on(shell, "bearings_page", BearingsPage::new(), |p| {
        trial(p, "Off center, sideways");
        tab(p, "Fluid film");
        p.state.theory = true;
        p.step(4.0);
    });
}

fn torsional(shell: &mut Shell, name: &str, seconds: f64, on_tab: &str) {
    on(shell, "torsional_page", TorsionalPage::new(), |p| {
        trial(p, name);
        tab(p, on_tab);
        p.state.theory = true;
        p.step(seconds);
    });
}

fn torsional_runup(shell: &mut Shell) {
    torsional(shell, "Run up through a critical", 9.5, "Criticals");
}

fn torsional_compressor(shell: &mut Shell) {
    torsional(shell, "The gears' own mode", 8.0, "Modes");
}

fn rotor_builder(shell: &mut Shell) {
    on(shell, "rotor_builder_page", BuilderPage::new(), |p| {
        trial(p, "A stepped compressor rotor");
        p.select(Some(("disc", 0)));
        p.step(2.0);
    });
}

fn rotor_builder_run_up(shell: &mut Shell) {
    on(shell, "rotor_builder_page", BuilderPage::new(), |p| {
        trial(p, "An overhung fan run up");
        p.step(12.0);
    });
}

fn gyroscope(shell: &mut Shell) {
    on(shell, "gyroscope_page", GyroscopePage::new(), |p| {
        p.load_trial(0); // let go at rest: cusps
        p.reset();
        p.step(2.0);
    });
}

fn gyroscope_table(shell: &mut Shell) {
    on(shell, "gyroscope_page", GyroscopePage::new(), |p| {
        trial(p, "A tippe top spun fast");
        p.reset();
        p.step(2.0);
    });
}

fn machinery_diagnostics(shell: &mut Shell) {
    on(shell, "diagnostics_page", DiagnosticsPage::new(), |p| {
        trial(p, "Outer race defect");
        tab(p, "Gear");
        p.step(6.0);
        pause(p);
        p.scrub = p.live.impacts().last().copied(); // the moment a ball struck the spall
    });
}

// ------------------------------------------------------------------ Continuous systems

use vib_app::continuum_page::ContinuumPage;
use vib_app::frame_page::{FramePage, Sel};

fn continuum(shell: &mut Shell, i: usize, seconds: f64, until_landed: bool) {
    on(shell, "continuum_page", ContinuumPage::new(), |p| {
        p.load_trial(i);
        for _ in 0..(if until_landed { 12 } else { 1 }) {
            p.step(seconds);
            if !until_landed || p.live.all_landed() {
                break;
            }
        }
    });
}

fn continuum_string(shell: &mut Shell) {
    continuum(shell, 0, 0.6, false); // the string and its beads, plucked
}

fn continuum_beam(shell: &mut Shell) {
    continuum(shell, 4, 5.0, true); // the thick beam's point off the mesh's
}

fn continuum_waves(shell: &mut Shell) {
    continuum(shell, 5, 0.25, false); // a tap's fronts, one reflected at the joint
}

fn continuum_plate(shell: &mut Shell) {
    continuum(shell, 7, 30.0, false); // the plate's steady pattern and its nodal lines
}

fn frame_builder(shell: &mut Shell) {
    on(shell, "frame_page", FramePage::new(), |p| {
        trial(p, "A portal frame: sway");
        tab(p, "Assembly");
        let column = p
            .built()
            .elements
            .iter()
            .position(|e| e.i == 0)
            .expect("the left column");
        p.select(Some(Sel::Element(column)));
        p.step(1.0 / 0.6); // a period of the swing: back at its full sway
    });
}

fn frame_response(shell: &mut Shell) {
    on(shell, "frame_page", FramePage::new(), |p| {
        trial(p, "A tuned mass damper");
        tab(p, "Response");
        for _ in 0..150 {
            p.step(0.1);
        }
    });
}

// ------------------------------------------------------------------ Signals and random, Environments, Control

use vib_app::acoustics_page::AcousticsPage;
use vib_app::control_page::ControlPage;
use vib_app::fatigue_page::FatiguePage;
use vib_app::quarter_car_page::QuarterCarPage;
use vib_app::random_page::RandomPage;
use vib_app::shock_page::ShockPage;
use vib_app::signals_page::SignalsPage;

fn signals_spectra(shell: &mut Shell) {
    on(shell, "signals_page", SignalsPage::new(), |p| {
        trial(p, "Noise, averaged");
        p.step(8.0);
    });
}

fn random(shell: &mut Shell, name: &str, on_tab: Option<&str>) {
    on(shell, "random_page", RandomPage::new(), |p| {
        trial(p, name);
        if let Some(t) = on_tab {
            tab(p, t);
        }
        p.step(1200.0);
    });
}

fn random_vibration(shell: &mut Shell) {
    random(shell, "Base shake", None);
}

fn random_statistics(shell: &mut Shell) {
    random(shell, "The base spring's force", Some("Statistics"));
}

fn shock(shell: &mut Shell, name: &str, on_tab: &str, seconds: f64, f: impl FnOnce(&mut ShockPage)) {
    on(shell, "shock_page", ShockPage::new(), |p| {
        trial(p, name);
        tab(p, on_tab);
        p.step(seconds);
        f(p);
    });
}

fn shock_spectrum(shell: &mut Shell) {
    shock(shell, "Half-sine", "Spectrum", 0.6, |p| p.split = true);
}

fn shock_isolation(shell: &mut Shell) {
    shock(shell, "Base isolation", "Building", 25.0, |_| {});
}

fn fatigue(shell: &mut Shell) {
    on(shell, "fatigue_page", FatiguePage::new(), |p| {
        p.load_trial(0); // a bracket on a shaken base, the Damage tab
        p.step(60.0);
    });
}

fn quarter_car(shell: &mut Shell) {
    on(shell, "quarter_car_page", QuarterCarPage::new(), |p| {
        p.load_trial(0); // a car on an average road
        p.step(60.0);
        p.state.theory = true;
    });
}

fn vibroacoustics(shell: &mut Shell) {
    on(shell, "acoustics_page", AcousticsPage::new(), |p| {
        p.load_trial(0); // a shaker on a steel panel, sweeping
        for _ in 0..100 {
            if p.live.recorder.points.len() >= 12 {
                break;
            }
            p.step(20.0);
        }
        p.step(0.3);
    });
}

fn active_control(shell: &mut Shell) {
    on(shell, "active_control_page", ControlPage::new(), |p| {
        trial(p, "Velocity feedback");
        for gain in [5.0, 60.0, 200.0, 20.0] {
            let mut s = p.state.clone();
            s.gain = gain;
            p.apply(s);
            p.tap(None);
            p.step(8.0);
        }
        p.tap(None);
        p.step(0.3);
    });
}

// ------------------------------------------------------------------ One oscillator and Equations

use vib_app::bases_page::BasesPage;
use vib_app::deriving_page::DerivingPage;
use vib_app::forcing_page::ForcingPage;
use vib_app::integration_page::IntegrationPage;
use vib_app::isolation_page::IsolationPage;
use vib_app::pendulum_page::PendulumPage;
use vib_app::rigid_body_page::RigidBodyPage;
use vib_app::sdof_page::SdofPage;
use vib_app::state_page::StatePage;

fn single_oscillator(shell: &mut Shell) {
    on(shell, "sdof_page", SdofPage::new(), |p| {
        trial(p, "Building the frequency");
        p.step(120.0); // the sweep, to its end
        p.theory = true;
    });
}

fn single_oscillator_damping(shell: &mut Shell) {
    on(shell, "sdof_page", SdofPage::new(), |p| {
        trial(p, "Four loops");
        p.step(12.0);
    });
}

fn forcing(shell: &mut Shell) {
    on(shell, "forcing_page", ForcingPage::new(), |p| {
        trial(p, "A square wave");
        p.step(9.0);
        p.state.theory = true;
    });
}

fn vibration_isolation(shell: &mut Shell) {
    on(shell, "isolation_page", IsolationPage::new(), |p| {
        trial(p, "Soft mounts");
        p.set_sweep(true);
        while p.sweep.is_some() && p.live.t < 300.0 {
            p.step(2.0);
        }
        p.state.rpm = 1500.0;
        p.live.set_speed(1500.0, 2.0);
        p.state.shaking = vib_models::live_isolation::Shaking::Floor;
        p.live.set_shaking(p.state.shaking);
        p.step(8.0);
        p.state.theory = true;
    });
}

fn pendulums(shell: &mut Shell) {
    on(shell, "pendulum_page", PendulumPage::new(), |p| {
        trial(p, "Nearly over the top");
        p.step(90.0);
        p.state.theory = true;
    });
}

fn coordinates_bases(shell: &mut Shell) {
    on(shell, "bases_page", BasesPage::new(), |p| {
        trial(p, "Unequal masses");
        p.step(6.0);
    });
}

fn state_space_modes(shell: &mut Shell) {
    on(shell, "state_page", StatePage::new(), |p| {
        trial(p, "The dampers couple");
        p.step(1.5);
        p.set_tab(0); // the Matrices, their red terms
    });
}

fn numerical_integration(shell: &mut Shell) {
    on(shell, "integration_page", IntegrationPage::new(), |p| {
        trial(p, "Central difference's limit");
        p.state.theory = true;
        p.step(1.3);
    });
}

fn deriving_equations(shell: &mut Shell) {
    on(shell, "deriving_page", DerivingPage::new(), |p| {
        trial(p, "Pull the block");
        tab(p, "Two ways");
        p.step(2.0); // the block and the disc trading the motion, the contact force plotted from the run
    });
}

fn deriving_pendulum(shell: &mut Shell) {
    on(shell, "deriving_page", DerivingPage::new(), |p| {
        trial(p, "Let go from 120");
        p.step(9.5); // well into the chaos: the twin and the ghost both far from it
    });
}

fn rigid_body(shell: &mut Shell) {
    on(shell, "rigid_body_page", RigidBodyPage::new(), |p| {
        trial(p, "An off-center mass");
        p.step(1.0);
    });
}

// ------------------------------------------------------------------ the list

const SHOTS: &[Shot] = &[
    Shot {
        list: true,
        ..shot("main_window", main_window)
    },
    Shot {
        theme: "Dark",
        ..shot("dark_theme", dark_theme)
    },
    Shot {
        running: true,
        ..shot("pluck", pluck)
    },
    shot("chirp", chirp),
    shot("base_excitation", base_excitation),
    shot("damping_sweep", damping_sweep),
    shot("tuned_mass_damper", tuned_mass_damper),
    shot("classical_release_nonproportional", classical_release_nonproportional),
    shot("state_space_release", state_space_release),
    shot("modal_coordinates", modal_coordinates),
    shot("energy_by_mode", energy_by_mode),
    shot("energy_history", energy_history),
    shot("element_forces", element_forces),
    shot("frequency_response", frequency_response),
    shot("frf_matrix", frf_matrix),
    shot("frf_antiresonances", frf_antiresonances),
    shot("frf_forces", frf_forces),
    shot("modal_coupling", modal_coupling),
    shot("substructuring_three", substructuring_three),
    shot("substructuring_time", substructuring_time),
    shot("substructuring_recovery", substructuring_recovery),
    shot("substructuring_compare", substructuring_compare),
    shot("virtual_modal_test", virtual_modal_test),
    shot("modal_extraction", modal_extraction),
    shot("modal_test_complex", modal_test_complex),
    shot("oma", oma),
    shot("oma_ssi", oma_ssi),
    shot("rotor_measurements", rotor_measurements),
    shot("rotor_measurements_fit", rotor_measurements_fit),
    shot("duffing_jump", duffing_jump),
    shot("fluid_structure", fluid_structure),
    shot("liquid_damper", liquid_damper),
    shot("duffing_pump", duffing_pump),
    shot("jeffcott_live", jeffcott_live),
    shot("stability_live", stability_live),
    shot("bearings_live", bearings_live),
    shot("torsional_runup", torsional_runup),
    shot("torsional_compressor", torsional_compressor),
    shot("continuum_string", continuum_string),
    shot("continuum_beam", continuum_beam),
    shot("continuum_waves", continuum_waves),
    shot("continuum_plate", continuum_plate),
    shot("random_vibration", random_vibration),
    shot("random_statistics", random_statistics),
    shot("model_updating", model_updating),
    shot("model_updating_springs", model_updating_springs),
    shot("test_planning", test_planning),
    shot("shock_spectrum", shock_spectrum),
    shot("shock_isolation", shock_isolation),
    shot("single_oscillator", single_oscillator),
    shot("forcing", forcing),
    shot("single_oscillator_damping", single_oscillator_damping),
    shot("vibration_isolation", vibration_isolation),
    shot("signals_spectra", signals_spectra),
    shot("pendulums", pendulums),
    shot("coordinates_bases", coordinates_bases),
    shot("state_space_modes", state_space_modes),
    shot("numerical_integration", numerical_integration),
    shot("fatigue", fatigue),
    shot("quarter_car", quarter_car),
    shot("deriving_equations", deriving_equations),
    shot("deriving_pendulum", deriving_pendulum),
    shot("frame_builder", frame_builder),
    shot("rotor_builder", rotor_builder),
    shot("rotor_builder_run_up", rotor_builder_run_up),
    shot("frame_response", frame_response),
    shot("rigid_mounts", rigid_mounts),
    shot("rigid_mounts_response", rigid_mounts_response),
    shot("vibroacoustics", vibroacoustics),
    shot("variability", variability),
    shot("self_excited", self_excited),
    shot("galloping", galloping),
    shot("active_control", active_control),
    shot("gyroscope", gyroscope),
    shot("gyroscope_table", gyroscope_table),
    shot("rigid_body", rigid_body),
    shot("machinery_diagnostics", machinery_diagnostics),
];

fn take(s: &Shot, out: &Path) -> Result<(), String> {
    let mut h = Harness::builder().with_size(SIZE).wgpu().build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    let shell = h.state_mut();
    shell.hide_first_visits();
    shell.set_theme(s.theme);
    shell.set_list(s.list);
    (s.set_up)(shell);
    if !s.running {
        pause(shell.page_mut());
    }
    h.run_steps(SETTLE_FRAMES);
    let image = h.render()?;
    let path = out.join(format!("{}.png", s.name));
    image.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("saved {}", s.name);
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next().map(PathBuf::from) else {
        eprintln!("usage: screenshots <folder> [names]");
        std::process::exit(2);
    };
    let names: Vec<String> = args.collect();
    let unknown: Vec<&String> = names
        .iter()
        .filter(|n| !SHOTS.iter().any(|s| s.name == n.as_str()))
        .collect();
    if !unknown.is_empty() {
        let all: Vec<&str> = SHOTS.iter().map(|s| s.name).collect();
        eprintln!("unknown shot(s): {unknown:?}; choose from: {}", all.join(", "));
        std::process::exit(2);
    }
    let mut failed = 0;
    for s in SHOTS
        .iter()
        .filter(|s| names.is_empty() || names.iter().any(|n| n == s.name))
    {
        match std::panic::catch_unwind(|| take(s, &out)) {
            Ok(Ok(())) => {}
            Ok(Err(why)) => {
                eprintln!("{}: {why}", s.name);
                failed += 1;
            }
            Err(_) => failed += 1, // its panic printed
        }
    }
    if failed > 0 {
        std::process::exit(1);
    }
}
