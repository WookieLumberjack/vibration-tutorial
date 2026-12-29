//! A page as the shell drives it: its body, and its motion for the run bar (Start/Pause on Space, and Reset), as
//! the Python app's `transport()` and `lesson.RunButton` are. A page that simulates opens at rest and waits for
//! Start; only the reader and the page's own trials start it.
//!
//! Ported so far (`PORTED`): the Single oscillator (`sdof_page`), Pendulums (`pendulum_page`), Vibration isolation
//! (`isolation_page`), Forcing an oscillator (`forcing_page`), Deriving the equations (`deriving_page`), Coordinates & bases (`bases_page`), State-space modes (`state_page`), 3D rigid body (`rigid_body_page`), Simulation & modal analysis (`sim_page`), FRF matrix (`frf_page`), Rigid body on mounts (`mounts_page`), Modal coupling (`coupling_page`), Substructuring (`cms_page`), Numerical integration (`integration_page`), Continuous systems (`continuum_page`), Frame builder (`frame_page`), Signals & spectra (`signals_page`), Random vibration (`random_page`), the Gyroscope (`gyroscope_page`), Torsional vibration (`torsional_page`), the Jeffcott rotor (`rotor_page`), Rotor stability (`stability_page`), Bearings (`bearings_page`), the Rotor builder (`builder_page`), Machinery diagnostics (`diagnostics_page`), the Virtual modal test (`test_page`), Operational modal analysis (`oma_page`), Rotor measurements (`rotor_measurements_page`), Model updating (`updating_page`), Test planning (`planning_page`), Variability & localization (`variability_page`), Shock & earthquakes (`shock_page`), the Quarter-car (`quarter_car_page`), Fatigue (`fatigue_page`), Vibro-acoustics (`acoustics_page`), Duffing & Mathieu (`duffing_page`), Fluid–structure (`fluid_page`), Self-excited vibration (`self_excited_page`) and Active control (`active_control_page`): every page. A page not ported would be an `Unported` placeholder, which has no motion and points to the Python app.

use std::any::Any;

use eframe::egui;

use vib_models::chain::ChainSystem;
use vib_models::rotor_builder::Rotor;

use crate::data::{PageInfo, ThemeData};

pub trait Page {
    /// Whether the page has motion for the run bar to drive.
    fn has_motion(&self) -> bool {
        false
    }

    fn running(&self) -> bool {
        false
    }

    fn set_running(&mut self, _on: bool) {}

    /// Paused, the instant the page's scrub sits at: a press or drag on its time plot draws the body as it was then
    /// (`plots::scrub_diamond`). None while it runs, or on a page with no scrub (`tests/scrubs.rs` names those).
    fn scrub(&self) -> Option<f64> {
        None
    }

    /// Back to t = 0 at rest, stopped.
    fn reset(&mut self) {}

    /// Whether P plucks the page's body: pulled out and held while P is down (`pluck_hold`), let go when it comes up
    /// (`pluck_release`), as the body's drag grip does.
    fn can_pluck(&self) -> bool {
        false
    }

    /// P down: the body pulled out to its pluck and held still there.
    fn pluck_hold(&mut self) {}

    /// P up: the body let go, its motion carrying on by the physics (and running, as a pluck by hand sets it).
    fn pluck_release(&mut self) {}

    /// What P says on a page it doesn't pluck: what does move it.
    fn no_pluck(&self) -> String {
        "Nothing to pluck on this page: Space starts it.".into()
    }

    /// What the run bar's Start runs, where that isn't plain from the page ("Build H"); "" for its motion.
    fn motion_label(&self) -> &str {
        ""
    }

    /// The course's chain as the page shows it, if it follows it (Simulation & modal analysis, FRF matrix): the shell
    /// hands it the chain when it shows (`follow_chain`) and takes back the chain it leaves, as the Python's main
    /// window passes a page's `system_requested` on to the rest.
    fn chain(&self) -> Option<&ChainSystem> {
        None
    }

    /// Show the course's chain, as a chain change on the page would.
    fn follow_chain(&mut self, _system: &ChainSystem) {}

    /// The Rotor builder's rotor and its top speed as the page holds them, if it follows them (the Rotor builder,
    /// Rotor measurements): the shell hands the page the rotor when it shows (`follow_rotor`) and takes back the one
    /// it leaves, as the Python's main window passes `set_rotor` and `rotor_requested` between the pages.
    fn rotor(&self) -> Option<(&Rotor, f64)> {
        None
    }

    /// Show the course's rotor at its top speed, as the builder hands it over.
    fn follow_rotor(&mut self, _rotor: &Rotor, _top_rpm: f64) {}

    /// A page the reader followed a link to (its attribute), once: the shell shows it (`builder_requested`).
    fn take_link(&mut self) -> Option<&'static str> {
        None
    }

    /// Whether it has run since it was last at rest: its button then reads Resume, not Start.
    fn started(&self) -> bool {
        false
    }

    /// Whether the page has controls for Defaults to put back.
    fn has_defaults(&self) -> bool {
        false
    }

    /// Defaults (Ctrl+R), as the Python app's `restore_defaults`: the controls back as the page opened (the tab
    /// the reader is on stays), its motion at rest and waiting for Start, its Things to try back at the prompt.
    fn defaults(&mut self) {}

    /// The page's Things to try, by name.
    fn trial_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Trial `i` set up as the Python page's `load_trial(i)` sets it (its note shown), for the parity check.
    fn load_trial(&mut self, _i: usize) {}

    /// Its Things to try, where what's been tried is kept (`TrialBox::tried`): the shell restores it from the
    /// settings and saves it back.
    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        None
    }

    /// The next (`by` = 1) or previous (−1) Thing to try, as if picked (Alt+PgDown/PgUp).
    fn step_trial(&mut self, _by: i32) {}

    /// Trial `i` picked from outside Things to try (a goal's *Try it*, a link in the notes), as if picked there:
    /// its prediction asked first when the box would ask it.
    fn pick_trial(&mut self, _i: usize) {}

    /// The page's tabs, by name.
    fn tab_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Show tab `i`.
    fn set_tab(&mut self, _i: usize) {}

    /// The page's settings, which a practice spec checks (`practice_state` in the Python): its state type,
    /// which the page's problems' goals read. None for a page without problems.
    fn practice_state(&self) -> Option<&dyn Any> {
        None
    }

    /// The page set up as a practice question says (`load_setup`): `setup` is its state type.
    fn load_setup(&mut self, _setup: &dyn Any) {}

    /// A practice problem newly solved on the page (a challenge met), once: its key, for the Practice window to
    /// count.
    fn take_solved(&mut self) -> Option<String> {
        None
    }

    /// The page's simulated time (s) and the speed it's asked to run at (× real time), for the timing log
    /// (`timing`): how fast it ran against what was asked. None for a page without a clock.
    fn sim_clock(&self) -> Option<(f64, f64)> {
        None
    }

    /// Run at `speed` × real time, if the page has that speed (a timing scenario's): whether it does.
    fn set_speed(&mut self, _speed: f64) -> bool {
        false
    }

    /// A frame's step: on by `dt` s of real time, if it's running.
    fn frame(&mut self, _dt: f64) {}

    /// On by `seconds` of simulated time at once, as the Python page's `step` (the parity check): in frames of
    /// 0.05 s unless the page has its own (a page with a frame budget runs the whole stretch).
    fn step(&mut self, seconds: f64) {
        for _ in 0..(seconds / 0.05).round() as usize {
            self.frame(0.05);
        }
    }

    /// The page's body, in the area the shell gives it.
    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData);
}

/// The `Page` methods most pages write the same way, written once: `page_methods!(trials, tabs, …)` inside a page's
/// `impl Page` expands to each part named. A page whose method differs writes its own and leaves its part out.
///
/// The parts, and what each reads on the page (by name, at the page):
/// - `trials`: `trial_box`, `trial_names`, `load_trial`, `step_trial`, `pick_trial`, from `self.trial_box`, `self.trials` (each
///   with a `name`), `self.apply_trial(&t)` and `self.act(runs)`; or each of the four alone.
/// - `tabs`: `tab_names`, `set_tab`, from the module's `TABS` and `self.state.tab`; or `tab_names` alone.
/// - `practice`: `practice_state`, `&self.state`.
/// - `defaults`: `has_defaults`, true (the page writes `defaults`).
/// - `motion`: `has_motion`, true, and `running`, `self.running`; `scrub`: `self.scrub`; `reset`: `self.reset_run()`;
///   `started`: `self.live.t > 0`; `step`: `self.run_for(seconds)`; `speed`: `set_speed` among the module's `SPEEDS`,
///   into `self.speed`; `pluck`: `can_pluck`, true (the page writes the hold and the release).
#[macro_export]
macro_rules! page_methods {
    ($($part:ident),* $(,)?) => { $( $crate::page_methods!(@ $part); )* };
    (@ trials) => { $crate::page_methods!(trial_box, trial_names, load_trial, step_trial, pick_trial); };
    (@ trial_box) => {
        fn trial_box(&mut self) -> Option<&mut $crate::trials::TrialBox> {
            Some(&mut self.trial_box)
        }
    };
    (@ trial_names) => {
        fn trial_names(&self) -> Vec<String> {
            self.trials.iter().map(|t| t.name.clone()).collect()
        }
    };
    (@ load_trial) => {
        fn load_trial(&mut self, i: usize) {
            let t = self.trials[i].clone();
            self.apply_trial(&t);
            self.trial_box.show_note(i);
        }
    };
    (@ step_trial) => {
        fn step_trial(&mut self, by: i32) {
            let run = self.trial_box.step(by);
            self.act(run.into_iter().collect());
        }
    };
    (@ pick_trial) => {
        fn pick_trial(&mut self, i: usize) {
            let run = self.trial_box.pick(i);
            self.act(run.into_iter().collect());
        }
    };
    (@ tabs) => { $crate::page_methods!(tab_names, set_tab); };
    (@ tab_names) => {
        fn tab_names(&self) -> Vec<String> {
            TABS.iter().map(|t| t.to_string()).collect()
        }
    };
    (@ set_tab) => {
        fn set_tab(&mut self, i: usize) {
            self.state.tab = i.min(TABS.len() - 1);
        }
    };
    (@ practice) => {
        fn practice_state(&self) -> Option<&dyn std::any::Any> {
            Some(&self.state)
        }
    };
    (@ defaults) => {
        fn has_defaults(&self) -> bool {
            true
        }
    };
    (@ motion) => {
        fn has_motion(&self) -> bool {
            true
        }

        fn running(&self) -> bool {
            self.running
        }
    };
    (@ scrub) => {
        fn scrub(&self) -> Option<f64> {
            self.scrub
        }
    };
    (@ reset) => {
        fn reset(&mut self) {
            self.reset_run();
        }
    };
    (@ started) => {
        fn started(&self) -> bool {
            self.live.t > 0.0
        }
    };
    (@ step) => {
        fn step(&mut self, seconds: f64) {
            self.run_for(seconds);
        }
    };
    (@ speed) => {
        fn set_speed(&mut self, speed: f64) -> bool {
            let Some(i) = $crate::timing::speed_index(&SPEEDS, speed) else {
                return false;
            };
            self.speed = i;
            true
        }
    };
    (@ pluck) => {
        fn can_pluck(&self) -> bool {
            true
        }
    };
}

/// A page not ported yet: its title, what it's about, and where it runs now.
pub struct Unported {
    pub info: PageInfo,
}

impl Page for Unported {
    fn ui(&mut self, ui: &mut egui::Ui, _theme: &ThemeData) {
        ui.heading(&self.info.title);
        ui.label(capitalized(&self.info.about));
        ui.add_space(12.0);
        ui.label(egui::RichText::new("Not ported yet: this page runs in the Python app (uv run vib-tutorial).").weak());
    }
}

/// The pages ported, by attribute: those `make` builds.
pub const PORTED: [&str; 39] = [
    "sdof_page",
    "pendulum_page",
    "isolation_page",
    "forcing_page",
    "deriving_page",
    "bases_page",
    "state_page",
    "rigid_body_page",
    "stability_page",
    "sim_page",
    "frf_page",
    "mounts_page",
    "coupling_page",
    "cms_page",
    "integration_page",
    "continuum_page",
    "frame_page",
    "signals_page",
    "random_page",
    "gyroscope_page",
    "torsional_page",
    "rotor_page",
    "bearings_page",
    "rotor_builder_page",
    "diagnostics_page",
    "test_page",
    "oma_page",
    "rotor_measurements_page",
    "updating_page",
    "planning_page",
    "variability_page",
    "shock_page",
    "quarter_car_page",
    "fatigue_page",
    "acoustics_page",
    "duffing_page",
    "fluid_page",
    "self_excited_page",
    "active_control_page",
];

/// The page that runs for `info`: its port, once it has one.
pub fn make(info: &PageInfo) -> Box<dyn Page> {
    match info.attr.as_str() {
        "sdof_page" => Box::new(crate::sdof_page::SdofPage::new()),
        "pendulum_page" => Box::new(crate::pendulum_page::PendulumPage::new()),
        "isolation_page" => Box::new(crate::isolation_page::IsolationPage::new()),
        "forcing_page" => Box::new(crate::forcing_page::ForcingPage::new()),
        "deriving_page" => Box::new(crate::deriving_page::DerivingPage::new()),
        "bases_page" => Box::new(crate::bases_page::BasesPage::new()),
        "state_page" => Box::new(crate::state_page::StatePage::new()),
        "rigid_body_page" => Box::new(crate::rigid_body_page::RigidBodyPage::new()),
        "stability_page" => Box::new(crate::stability_page::StabilityPage::new()),
        "sim_page" => Box::new(crate::sim_page::SimPage::new()),
        "frf_page" => Box::new(crate::frf_page::FrfPage::new()),
        "mounts_page" => Box::new(crate::mounts_page::MountsPage::new()),
        "coupling_page" => Box::new(crate::coupling_page::CouplingPage::new()),
        "cms_page" => Box::new(crate::cms_page::CmsPage::new()),
        "integration_page" => Box::new(crate::integration_page::IntegrationPage::new()),
        "continuum_page" => Box::new(crate::continuum_page::ContinuumPage::new()),
        "frame_page" => Box::new(crate::frame_page::FramePage::new()),
        "signals_page" => Box::new(crate::signals_page::SignalsPage::new()),
        "random_page" => Box::new(crate::random_page::RandomPage::new()),
        "gyroscope_page" => Box::new(crate::gyroscope_page::GyroscopePage::new()),
        "torsional_page" => Box::new(crate::torsional_page::TorsionalPage::new()),
        "rotor_page" => Box::new(crate::jeffcott_page::JeffcottPage::new()),
        "bearings_page" => Box::new(crate::bearings_page::BearingsPage::new()),
        "rotor_builder_page" => Box::new(crate::builder_page::BuilderPage::new()),
        "diagnostics_page" => Box::new(crate::diagnostics_page::DiagnosticsPage::new()),
        "test_page" => Box::new(crate::test_page::ModalTestPage::new()),
        "oma_page" => Box::new(crate::oma_page::OmaPage::new()),
        "rotor_measurements_page" => Box::new(crate::measurements_page::MeasurementsPage::new()),
        "updating_page" => Box::new(crate::updating_page::UpdatingPage::new()),
        "planning_page" => Box::new(crate::planning_page::PlanningPage::new()),
        "variability_page" => Box::new(crate::variability_page::VariabilityPage::new()),
        "shock_page" => Box::new(crate::shock_page::ShockPage::new()),
        "quarter_car_page" => Box::new(crate::quarter_car_page::QuarterCarPage::new()),
        "fatigue_page" => Box::new(crate::fatigue_page::FatiguePage::new()),
        "acoustics_page" => Box::new(crate::acoustics_page::AcousticsPage::new()),
        "duffing_page" => Box::new(crate::duffing_page::DuffingPage::new()),
        "fluid_page" => Box::new(crate::fluid_page::FluidPage::new()),
        "self_excited_page" => Box::new(crate::self_page::SelfPage::new()),
        "active_control_page" => Box::new(crate::control_page::ControlPage::new()),
        _ => Box::new(Unported { info: info.clone() }),
    }
}

fn capitalized(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect::<String>() + ".")
        .unwrap_or_default()
}
