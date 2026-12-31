//! PROTOTYPE (branch `sim-proto`, not for merging): the Simulation & modal analysis page as the chain page B8
//! proposes, beside the current one (`sim_page.rs`, copied from it) so the two can be compared back to back.
//!
//! What changes from the current page:
//! - the left keeps about 8 controls in view: the number of masses, the picked element's m, k and c (click a mass to
//!   pick it), the drive, the speed and the Things to try; every element's table, friction and the display settings
//!   are folded away; the preset list, the second Defaults and Copy row 1 go (a trial sets a chain up);
//! - the chain has grips: drag a mass's, spring's or damper's handle as it runs and the motion carries on;
//! - beside the chain, the forces on the picked mass as a live free-body diagram, the energy one pick away;
//! - 8 Things to try instead of 12, about the chain: the trials that repeat an earlier page are cut (friction is
//!   Single oscillator's, ground motion Vibration isolation's), two pairs merged.
//!
//! The tabs, the strip chart, the model and the notes are the current page's.

use crate::plots::Marked;
use crate::plots::Styled;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{LineStyle, MarkerShape, VLine};
use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::chain::{ChainSystem, drag_shape, element_forces};
use vib_models::damper_sweep::{self as ds, DamperRecord, DampingView, Sweeps};
use vib_models::forcing::{ForceKind, ForceSettings};
use vib_models::free_body::{ArrowScale, FreeBody, arrow, fsum};
use vib_models::modal::{ModalResult, friction_zeta, modal_analysis, modal_coordinate_map};
use vib_models::plot::Curve;
use vib_models::presets::{Preset, presets, without_absorber};
use vib_models::sim_trials::{COORD_FORCES, SPEEDS, SimTrial, chain, force_settings, preset, state_of};
use vib_models::sim_views::{
    self as sv, FrfCurve, FrfView, Method, ModeEntry, clock_text, drive_hz, energy_state, frf_view, friction_view,
    modal_note, mode_entries, plot_curves, plot_row, release_state, rotate, store_stride, table_view,
};
use vib_models::simulator::Simulator;
use vib_models::stepping::Budget;
use vib_models::text::number;

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips};
use crate::controls;
use crate::data::ThemeData;
use crate::look;
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::sim_drawn::{EnergyPaint, energy_bars, legend, thinned};
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/sim_proto_page.json");

pub const TABS: [&str; 3] = ["Modal analysis", "Frequency response", "Damping"];
pub const TAB_MODAL: usize = 0;
pub const TAB_FRF: usize = 1;
pub const TAB_DAMPING: usize = 2;
pub const MAX_DOF: usize = 8;
const CAPACITY: usize = 200_000; // samples the record keeps
const MODE_ANIMATION_HZ: f64 = 0.5; // the shapes' visual rate
const TYPING_S: f64 = 0.4; // s: a chain change this soon after the last replaces it in the Damping tab's landing
const STEP: f64 = 0.05; // s: a test's step's slice
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const APPROX_CAP: f64 = 2.0; // the approximation's ζ drawn no higher on the Damping tab
const MIN_Y_SPAN: f64 = 1e-6; // m: the strip chart zooms in no further
const FORCE_KINDS: [(ForceKind, &str); 4] = [
    (ForceKind::Step, "Step (constant)"),
    (ForceKind::Harmonic, "Harmonic  F sin(2πft)"),
    (ForceKind::Pulse, "Rectangular pulse"),
    (ForceKind::Chirp, "Chirp (frequency sweep)"),
];
const COORD_NAMES: [&str; 4] = [
    "Physical: mass displacements x",
    "Modal: one curve per mode",
    "Energy: T, V, work and dissipation",
    "Element forces: springs and dampers",
];
const TRIALS_TIP: &str = "<p>Sets up the chain and the controls to show one idea, and says what to look for. The \
notes (F1) list them all.</p>";
const OPENING_NOTE: &str = "New here? Press <b>Apply force</b>, or drag a handle on the chain as it runs, or pick one \
of these. Then read the notes (F1).";
const FORCES_NAME: &str = "The forces on the picked mass";
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const SIDE: [&str; 3] = [
    "Forces on the picked mass",
    "Energy: stored and balance",
    "Energy: by mode",
];

/// A state from its plain JSON (`plain(SimTrial)`, the export's).
pub fn trial(v: &Value) -> SimTrial {
    crate::data::trial(v)
}

/// A theme role's color by name: a mass's, a mode's, an energy's (work is the force's), or any other.
fn paint_of(theme: &ThemeData) -> impl Fn(&str) -> Color32 + '_ {
    move |role: &str| {
        let name = match role {
            "energy_colors.work" => "force".to_string(),
            r => r.replace("energy_colors.", "energy."),
        };
        theme.role(&name).and_then(look::color).unwrap_or(Color32::GRAY)
    }
}

/// One stored sample: the masses' displacements and velocities, the force (or the ground), the energy columns, the
/// elements' forces and the ground's displacement and velocity.
#[derive(Clone, Debug)]
pub struct Sample {
    pub t: f64,
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    pub f: f64,
    pub e: [f64; 6], // T, V, added, work, dissipated, friction
    pub s_el: Vec<f64>,
    pub g: [f64; 2],
}

pub struct SimProtoPage {
    pub sim: Simulator,
    pub modal: ModalResult,
    pub entries: Vec<ModeEntry>,
    modal_map: Mat,
    pub shown: SimTrial, // how the page shows the chain: the fields bound to its controls
    pub tab: usize,
    pub element: usize, // the element forces shown
    pub compare: bool,  // the FRF of the chain without its last mass, dashed
    pub selected: Option<usize>,
    pub running: bool,
    pub record: VecDeque<Sample>,
    carry: usize,
    marks_from: f64,
    energy_scale: f64,
    ground_velocity: f64,
    pub chain: ChainView,
    #[allow(dead_code)] // prototype: the presets went with the list
    presets: Vec<Preset>,
    pub preset_note: Option<String>,
    pub trials: Vec<SimTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    budget: Budget,
    pub scrub: Option<f64>,
    wall: f64, // s of real time: the shapes' animation
    pub cycles: u32,
    fit_mode: Option<String>,
    pub auto_scale: bool,
    /// The y range the strip showed last frame (a test reads it).
    pub strip_y: (f64, f64),
    frf: Option<FrfView>,
    friction_curves: Option<(Vec<f64>, Vec<FrfCurve>)>,
    sweeps: Sweeps,
    pub damper_record: DamperRecord,
    landing: Vec<(f64, ChainSystem)>, // (when, chain) not landed yet
    pub damping: Option<DampingView>,
    damping_stale: bool,
    handled_at: Option<f64>,
    practice: SimTrial,
    mass_colors: Vec<Color32>, // the theme's, for the controls
    force_color: Color32,
    pub picked: usize, // the mass whose m, k, c the boxes and the free-body diagram show
    grip_start: f64,
    arrows: ArrowScale,
    labels: Vec<String>,
    labels_at: f64,
    pub side: usize, // `SIDE`: what shows beside the chain
}

impl SimProtoPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/sim_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<SimTrial> = list.iter().map(trial).collect();
        let trial_box = TrialBox::exported(
            list,
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
        );
        let tips = crate::trials::tips(&data);
        let system = ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the default chain");
        let force = vib_models::forcing::ForceController::new(ForceSettings {
            target: 3,
            ..ForceSettings::default()
        });
        let sim = Simulator::new(system.clone(), force).expect("a simulator");
        let modal = modal_analysis(&system).expect("its modes");
        let mut page = Self {
            entries: mode_entries(&modal, Method::Classical),
            modal_map: modal_coordinate_map(&system, &modal, false),
            modal,
            sim,
            shown: SimTrial::default(),
            tab: TAB_MODAL,
            element: 0,
            compare: false,
            selected: None,
            running: false,
            record: VecDeque::new(),
            carry: 0,
            marks_from: 0.0,
            energy_scale: 0.0,
            ground_velocity: 0.0,
            chain: ChainView::default(),
            presets: presets().expect("the presets"),
            preset_note: None,
            trials,
            trial_box,
            tips,
            budget: Budget::default(),
            scrub: None,
            wall: 0.0,
            cycles: 10,
            fit_mode: None,
            auto_scale: true,
            strip_y: (0.0, 0.0),
            frf: None,
            friction_curves: None,
            sweeps: Sweeps::default(),
            damper_record: DamperRecord::new(0),
            landing: Vec::new(),
            damping: None,
            damping_stale: true,
            handled_at: None,
            practice: SimTrial::default(),
            mass_colors: vec![Color32::GRAY; MAX_DOF],
            force_color: Color32::RED,
            picked: 0,
            grip_start: 0.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            side: 0,
        };
        page.apply_trial(&SimTrial::default());
        page.running = false;
        page.trial_box.clear();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn t(&self) -> f64 {
        self.sim.t
    }

    pub fn system(&self) -> &ChainSystem {
        self.sim.system()
    }

    pub fn method(&self) -> Method {
        if self.shown.state_space {
            Method::StateSpace
        } else {
            Method::Classical
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.t());
        }
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    // ------------------------------------------------------------- the chain, the force and the modes

    /// A new chain, live: the motion carries on (`Simulator::set_system`'s rules), the modes, views and marks
    /// follow, and the Damping tab lands its damper's value (`_on_system_changed`).
    pub fn set_system(&mut self, system: ChainSystem) {
        let resized = system.n() != self.system().n();
        if self.system().same_as(&system) && !resized {
            return;
        }
        if let Err(e) = self.sim.set_system(system.clone()) {
            eprintln!("the chain wasn't taken: {e}");
            return;
        }
        self.budget.forget();
        if resized {
            self.record.clear();
            self.marks_from = self.t();
            self.carry = 0;
            let s = &mut self.sim.force.settings;
            s.target = s.target.min(system.n() - 1);
            self.shown.swept = self.shown.swept.min(system.n() - 1);
            self.element = self.element.min(system.n() - 1);
            self.picked = self.picked.min(system.n() - 1);
            self.selected = None;
        }
        self.chain.set_masses(system.masses());
        self.refresh_modes();
        if self.tab == TAB_DAMPING {
            self.land(system);
        } else {
            self.damping_stale = true;
        }
    }

    /// The modes of the chain by the method picked, and what follows them: the modal map, the FRF.
    fn refresh_modes(&mut self) {
        self.modal = modal_analysis(self.system()).expect("the chain's modes");
        self.refresh_method();
    }

    fn refresh_method(&mut self) {
        let method = self.method();
        self.entries = mode_entries(&self.modal, method);
        self.modal_map = modal_coordinate_map(self.system(), &self.modal, method == Method::StateSpace);
        if self.selected.is_some_and(|r| r >= self.entries.len()) {
            self.selected = None;
        }
        self.refresh_frf();
    }

    fn refresh_frf(&mut self) {
        let s = &self.sim.force.settings;
        let system = self.sim.system();
        let reference = if self.compare {
            without_absorber(system).ok().flatten()
        } else {
            None
        };
        let amplitude = if s.base { s.base_amplitude } else { s.amplitude };
        self.frf = frf_view(
            system,
            &self.modal,
            s.target,
            s.base,
            reference.as_ref(),
            Some(amplitude),
        )
        .ok();
        self.friction_curves = None; // worked out when the tab shows
    }

    /// The force's settings changed: a new kind or input switches it off (`ForcePanel._apply`).
    fn set_force(&mut self, s: ForceSettings) {
        let old = self.sim.force.settings.clone();
        if s.kind != old.kind || s.base != old.base {
            self.sim.force.switch_off();
        }
        let refresh = s != old;
        self.sim.force.settings = s;
        if refresh {
            self.refresh_frf();
        }
    }

    /// The force button: a pulse fired, else the force (or ground motion) on or off; it sets the run going.
    pub fn force_button(&mut self) {
        let f = &mut self.sim.force;
        if f.settings.kind == ForceKind::Pulse {
            f.fire_pulse();
        } else if f.on {
            f.switch_off();
        } else {
            f.switch_on();
        }
        self.scrub = None;
        self.running = true;
    }

    fn force_button_text(&self) -> String {
        let f = &self.sim.force;
        let s = &f.settings;
        let noun = if s.base { "ground motion" } else { "force" };
        if s.kind == ForceKind::Pulse {
            "Fire pulse".into()
        } else if f.on {
            let action = if s.kind == ForceKind::Chirp { "sweeping" } else { "ON" };
            let mut noun = noun.to_string();
            noun[..1].make_ascii_uppercase();
            format!("{noun} {action} — click to stop")
        } else if s.kind == ForceKind::Chirp {
            "Start sweep".into()
        } else if s.base {
            "Move ground".into()
        } else {
            "Apply force".into()
        }
    }

    /// A preset loaded: its chain, its force, from rest; the FRF tab for an absorber (`_on_preset`).
    pub fn load_preset(&mut self, p: &Preset) {
        self.set_system(p.system.clone());
        self.preset_note = Some(format!("<b>{}.</b> {}", p.name, p.summary));
        self.sim.force.switch_off();
        self.set_force(p.force.clone());
        self.reset_run();
        self.compare = p.absorber;
        if p.absorber {
            self.tab = TAB_FRF;
        }
        self.refresh_frf();
    }

    /// A setup: the chain, the force and how the page shows them as it says, from rest, then started
    /// (`apply_trial`).
    pub fn apply_trial(&mut self, t: &SimTrial) {
        self.sim.force.switch_off();
        match preset(t).ok().flatten() {
            Some(p) => self.load_preset(&p),
            None => {
                let system = chain(t).expect("a trial's chain");
                let n = system.n();
                self.set_system(system);
                self.set_force(force_settings(t, n));
                self.compare = false;
                self.tab = if t.frf_tab {
                    TAB_FRF
                } else if t.damping_tab {
                    TAB_DAMPING
                } else {
                    TAB_MODAL
                };
            }
        }
        if t.tune > 0
            && let Some(e) = self.entries.iter().filter(|e| e.listed()).nth(t.tune - 1)
        {
            let mut s = self.sim.force.settings.clone();
            s.freq_hz = e.freq_hz;
            self.set_force(s);
        }
        self.shown = SimTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.chain.auto_scale = self.auto_scale;
        self.refresh_method();
        self.restart_damping(t.damping_tab);
        self.reset_run();
        if let Some(r) = t.release {
            self.selected = Some(r);
            self.release_mode();
        } else if t.apply {
            self.force_button();
        }
        self.running = true;
        self.handled_at = None;
        self.refresh_practice();
    }

    /// Back to t = 0 at rest, the force off, the record cleared (`_reset`).
    fn reset_run(&mut self) {
        self.sim.reset();
        self.record.clear();
        self.marks_from = 0.0;
        self.carry = 0;
        self.ground_velocity = 0.0;
        self.scrub = None;
        self.budget.forget();
        self.arrows.reset();
        self.labels_at = f64::NEG_INFINITY;
    }

    /// The mode picked in the table (the first if none) set going from rest in its shape (`_release_mode`).
    pub fn release_mode(&mut self) {
        let r = self.selected.filter(|&r| r < self.entries.len()).unwrap_or(0);
        self.selected = Some(r);
        self.sim.force.switch_off();
        let entry = self.entries[r].clone();
        let n = self.system().n();
        let z0 = release_state(&entry, self.shown.amplitude);
        self.sim.set_state(&z0[..n], &z0[n..]);
        if self.auto_scale && entry.freq_hz > 0.0 {
            self.fit_to_mode(&entry.key);
        }
        self.scrub = None;
        self.running = true;
    }

    /// The plot window sized to `cycles` periods of mode `key` (`SimControls.fit_to_mode`).
    pub fn fit_to_mode(&mut self, key: &str) {
        self.fit_mode = Some(key.to_string());
        self.apply_fit();
    }

    fn apply_fit(&mut self) {
        let f = self
            .fit_mode
            .as_ref()
            .and_then(|k| self.entries.iter().find(|e| &e.key == k && e.freq_hz > 0.0))
            .map(|e| e.freq_hz);
        if let Some(f) = f {
            self.shown.window = (f64::from(self.cycles) / f).clamp(0.05, 120.0);
        }
    }

    // ------------------------------------------------------------- the hand on a mass

    fn chain_did(&mut self, did: Vec<ChainDid>) {
        for d in did {
            match d {
                ChainDid::Grabbed(_) => {
                    self.scrub = None;
                    self.sim.force.switch_off();
                    self.handled();
                }
                ChainDid::Dragged(i, x) => self.drag_mass(i, x),
                ChainDid::LetGo(_) => self.running = true,
                ChainDid::Picked(i) => self.picked = i.min(self.system().n() - 1),
                ChainDid::GripTaken(name, i) => {
                    self.picked = i.min(self.system().n() - 1);
                    self.grip_start = self.element_value(name);
                    self.handled();
                }
                ChainDid::GripMoved(name, _, distance) => {
                    let v = crate::control_page::grip(name).dragged(self.grip_start, distance);
                    self.set_element(name, v);
                }
                _ => {}
            }
        }
    }

    /// The picked element's m, k or c (`GRIPS`' names).
    pub fn element_value(&self, name: &str) -> f64 {
        let (s, i) = (self.system(), self.picked);
        match name {
            "mass" => s.masses()[i],
            "stiffness" => s.stiffness()[i],
            _ => s.damping()[i],
        }
    }

    /// The picked element's m, k or c set, live: the motion carries on (`set_system`).
    pub fn set_element(&mut self, name: &str, value: f64) {
        let s = self.system();
        let (mut m, mut k, mut c) = (s.masses().to_vec(), s.stiffness().to_vec(), s.damping().to_vec());
        let i = self.picked;
        match name {
            "mass" => m[i] = value,
            "stiffness" => k[i] = value,
            _ => c[i] = value,
        }
        if let Ok(system) = ChainSystem::new(m, k, c, s.friction().to_vec(), s.static_ratio()) {
            self.handled();
            self.set_system(system);
        }
    }

    /// The forces on the picked mass now: the springs and dampers either side (to the ground below the first),
    /// the drive where it acts, and friction (sliding against the motion, stuck holding the rest up to its limit);
    /// the net is m ẍ.
    fn free_body(&mut self) -> FreeBody {
        let sim = &self.sim;
        let s = sim.system();
        let (j, n) = (self.picked.min(s.n() - 1), s.n());
        let (x, v) = (sim.displacement(), sim.velocity());
        let (k, c) = (s.stiffness(), s.damping());
        let base = sim.force.settings.base;
        let (below_x, below_v) = if j > 0 {
            (x[j - 1], v[j - 1])
        } else {
            (sim.ground(), if base { self.ground_velocity } else { 0.0 })
        };
        let mut spring = -k[j] * (x[j] - below_x);
        let mut damper = -c[j] * (v[j] - below_v);
        if j + 1 < n {
            spring += k[j + 1] * (x[j + 1] - x[j]);
            damper += c[j + 1] * (v[j + 1] - v[j]);
        }
        let mut arrows = vec![
            arrow("springs", "k", spring, "energy.potential", None),
            arrow("dampers", "c", damper, "energy.dissipated", None),
        ];
        if !base && sim.force.settings.target == j {
            arrows.push(arrow("drive", "F", sim.force.value(), "force", None));
        }
        let limit = s.friction()[j];
        if limit > 0.0 {
            let rest = fsum(arrows.iter().map(|a| a.value));
            let f = if v[j].abs() > 1e-9 {
                -limit * v[j].signum()
            } else {
                (-rest).clamp(-limit * s.static_ratio(), limit * s.static_ratio())
            };
            arrows.push(arrow("friction", "F<sub>f</sub>", f, "energy.friction", None));
        }
        let total = fsum(arrows.iter().map(|a| a.value));
        let net = arrow("net", "mẍ", total, "strong", None);
        let largest = arrows
            .iter()
            .chain([&net])
            .map(|a| a.value.abs())
            .fold(0.0f64, f64::max);
        let t = sim.t;
        let scale = self.arrows.update(t, largest);
        FreeBody {
            arrows,
            net,
            scale,
            ..FreeBody::default()
        }
    }

    /// Mass i held at x (m), the rest of the chain in static balance and at rest (`_on_mass_dragged`).
    pub fn drag_mass(&mut self, i: usize, x: f64) {
        let xg = self.sim.ground();
        let now: Vec<f64> = self.sim.displacement().iter().map(|d| d - xg).collect();
        let shape = drag_shape(self.system(), &now, i, x - xg);
        let held: Vec<f64> = shape.iter().map(|d| d + xg).collect();
        self.sim.set_displacement(&held);
    }

    // ------------------------------------------------------------- the Damping tab

    /// The chain's damper value landed on the Damping tab: a change soon after the last replaces it, so a value
    /// dragged or typed lands once (`_land`).
    fn land(&mut self, system: ChainSystem) {
        if let Some(last) = self.landing.last()
            && self.wall - last.0 < TYPING_S
        {
            self.landing.pop();
        }
        self.landing.push((self.wall, system));
        self.damping_stale = true;
    }

    /// The landing done and the view drawn, if the last change is settled (or `now`).
    pub fn settle_damping(&mut self, now: bool) {
        let settled = now || self.landing.last().is_none_or(|l| self.wall - l.0 >= TYPING_S);
        if !(self.damping_stale && settled) {
            return;
        }
        let landing: Vec<ChainSystem> = self.landing.drain(..).map(|(_, s)| s).collect();
        let system = self.system().clone();
        match ds::update(
            &mut self.sweeps,
            &self.damper_record,
            &landing,
            &system,
            self.shown.swept,
            self.shown.curves,
        ) {
            Ok((record, view)) => {
                self.damper_record = record;
                self.damping = Some(view);
            }
            Err(e) => eprintln!("the Damping tab: {e}"),
        }
        self.damping_stale = false;
    }

    /// A new record for the picked damper (a trial, Defaults), with the chain's value landed if `land`.
    fn restart_damping(&mut self, land: bool) {
        self.landing = if land {
            vec![(f64::NEG_INFINITY, self.system().clone())]
        } else {
            Vec::new()
        };
        self.damper_record = DamperRecord::new(self.shown.swept);
        self.damping_stale = true;
        if self.tab == TAB_DAMPING {
            self.settle_damping(true);
        }
    }

    fn clear_points(&mut self) {
        self.landing.clear();
        self.damper_record = DamperRecord::new(self.shown.swept);
        self.damping_stale = true;
    }

    // ------------------------------------------------------------- the run

    /// On by `duration` s of simulated time (a frame's, or a test's), the samples kept every stride-th.
    fn advance(&mut self, duration: f64) {
        let base = self.sim.force.settings.base;
        let samples = match self.sim.advance(duration) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("the run stopped: {e}");
                self.running = false;
                return;
            }
        };
        let steps = samples.len();
        if let Some(vg) = samples.ground_velocity.last() {
            self.ground_velocity = *vg;
        }
        let stride = store_stride(self.sim.step_size(), self.sim.fastest_hz(), &self.sim.force.settings);
        let first = (stride - self.carry % stride - 1) % stride;
        let picks: Vec<usize> = (first..steps).step_by(stride).collect();
        self.carry = match picks.last() {
            Some(&p) => steps - 1 - p,
            None => self.carry + steps,
        };
        let system = self.sim.system().clone();
        let n = system.n();
        for k in picks {
            let z = &samples.z[2 * n * k..2 * n * (k + 1)];
            let (x, v) = (z[..n].to_vec(), z[n..].to_vec());
            let f = samples.input[k];
            let vg = samples.ground_velocity.get(k).copied().unwrap_or(0.0);
            let xg = if base { f } else { 0.0 };
            let vg = if base { vg } else { 0.0 };
            let xr: Vec<f64> = x.iter().map(|a| a - xg).collect();
            let vr: Vec<f64> = v.iter().map(|a| a - vg).collect();
            let l = samples.ledger[k];
            let e = [
                system.kinetic_energy(&v),
                system.potential_energy(&xr),
                l[0],
                l[1],
                l[2],
                l[3],
            ];
            let (springs, dampers) = element_forces(&system, &xr, &vr);
            let s_el = springs.into_iter().chain(dampers).collect();
            if self.record.len() == CAPACITY {
                self.record.pop_front();
            }
            self.record.push_back(Sample {
                t: samples.t[k],
                x,
                v,
                f,
                e,
                s_el,
                g: [xg, vg],
            });
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check).
    pub fn run_for(&mut self, duration: f64) {
        let end = self.t() + duration;
        while self.t() < end - 1e-9 && self.chain.held.is_none() {
            let before = self.t();
            self.advance((end - self.t()).min(STEP));
            if self.t() <= before {
                break;
            }
            self.after_run();
        }
        self.check_played();
    }

    /// What follows a stretch of run: the stored energy's scale, the chain's magnification.
    fn after_run(&mut self) {
        let window = self.shown.window;
        let end = self.t();
        let recent = self.record.iter().rev().take_while(|s| s.t >= end - window);
        let (mut stored, mut peak) = (0.0f64, 0.0f64);
        for s in recent.take(20_000) {
            stored = stored.max(s.e[0] + s.e[1]);
            peak = s.x.iter().fold(peak, |m, x| m.max(x.abs()));
        }
        if self.auto_scale {
            self.energy_scale = stored;
        }
        self.chain.fit(peak);
    }

    /// The samples in the plot window.
    fn window(&self) -> Vec<&Sample> {
        let end = self.record.back().map_or(0.0, |s| s.t);
        let from = end - self.shown.window;
        let start = self.record.partition_point(|s| s.t < from);
        self.record.range(start..).collect()
    }

    /// The practice state, as the page is (`practice_state`).
    fn refresh_practice(&mut self) {
        let shown = SimTrial {
            frf_tab: self.tab == TAB_FRF,
            damping_tab: self.tab == TAB_DAMPING,
            ..self.shown.clone()
        };
        self.practice = state_of(self.system(), &self.sim.force.settings, &shown);
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.chain_controls(ui);
        ui.separator();
        self.excitation(ui);
        ui.separator();
        if self.trial_box.picked.is_none() {
            rich::label(ui, OPENING_NOTE, true);
        }
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
        ui.separator();
        egui::CollapsingHeader::new("Every element, and friction")
            .id_salt("proto every element")
            .default_open(false)
            .show(ui, |ui| self.parameters(ui));
        egui::CollapsingHeader::new("Speed and display")
            .id_salt("proto display")
            .default_open(false)
            .show(ui, |ui| self.simulation(ui));
    }

    /// The chain in view: how many masses, and the picked one's m, k and c (a click on a mass picks it; its
    /// handles change the same values as it runs).
    fn chain_controls(&mut self, ui: &mut egui::Ui) {
        crate::controls::heading(ui, "The chain");
        let system = self.system().clone();
        let mut n = system.n();
        if controls::Count::new("Number of masses:", &mut n, (1, MAX_DOF))
            .inline()
            .show(ui)
            && let Ok(s) = system.resized(n)
        {
            self.handled();
            self.set_system(s);
        }
        let j = self.picked.min(self.system().n() - 1);
        rich::label(
            ui,
            &format!("Mass {} picked: click another, or drag its handles as it runs.", j + 1),
            true,
        );
        let sub = ["₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈"][j];
        let mut set = None;
        egui::Grid::new("proto picked").num_columns(2).show(ui, |ui| {
            for (name, label, unit, range, what) in [
                ("mass", format!("m{sub}:"), " kg", (1e-3, 1e4), "Mass"),
                ("stiffness", format!("k{sub}:"), " N/m", (0.0, 1e7), "Spring"),
                ("damping", format!("c{sub}:"), " N·s/m", (0.0, 1e5), "Damper"),
            ] {
                let mut v = self.element_value(name);
                ui.label(label);
                if controls::Number::new("", &mut v, range)
                    .name(&format!("{what} {}", j + 1))
                    .digits(3)
                    .suffix(unit)
                    .tip("")
                    .alone()
                    .show(ui)
                {
                    set = Some((name, v));
                }
                ui.end_row();
            }
        });
        if let Some((name, v)) = set {
            self.set_element(name, v);
        }
    }

    fn parameters(&mut self, ui: &mut egui::Ui) {
        let system = self.system().clone();
        let mut next: Option<ChainSystem> = None;
        let mut values = [
            system.masses().to_vec(),
            system.stiffness().to_vec(),
            system.damping().to_vec(),
            system.friction().to_vec(),
        ];
        let mut changed = false;
        let friction_tip = self.tip("friction");
        let masses = self.mass_colors.clone();
        egui::Grid::new("chain values")
            .num_columns(5)
            .spacing([4.0, 4.0])
            .show(ui, |ui| {
                ui.label("");
                for head in ["m [kg]", "k [N/m]", "c [N·s/m]", "F<sub>f</sub> [N]"] {
                    let r = rich::label(ui, &format!("<b>{head}</b>"), false);
                    if head.starts_with('F') {
                        rich::tip(r, &friction_tip);
                    }
                }
                ui.end_row();
                const WHAT: [&str; 4] = ["Mass", "Spring", "Damper", "Friction"];
                const RANGES: [(f64, f64, usize); 4] = [(1e-3, 1e4, 3), (0.0, 1e7, 2), (0.0, 1e5, 3), (0.0, 1e5, 3)];
                for i in 0..system.n() {
                    ui.horizontal(|ui| {
                        ui.colored_label(masses[i], "■");
                        ui.label(format!("{}", i + 1));
                    });
                    for (col, (lo, hi, digits)) in RANGES.into_iter().enumerate() {
                        let value = &mut values[col][i];
                        let speed = value.abs().max(lo.max(1e-2)) * 0.005;
                        let r = ui.add_sized(
                            [62.0, 20.0],
                            egui::DragValue::new(value)
                                .range(lo..=hi)
                                .speed(speed)
                                .max_decimals(digits)
                                .custom_formatter(move |v, _| vib_models::text::box_text(v, digits))
                                .custom_parser(vib_models::text::box_number),
                        );
                        let name = format!("{} {}", WHAT[col], i + 1);
                        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
                        changed |= r.changed();
                        if col == 3 {
                            rich::tip(r, &friction_tip);
                        }
                    }
                    ui.end_row();
                }
            });
        rich::label(
            ui,
            "kᵢ, cᵢ connect mᵢ₋₁ to mᵢ (k₁, c₁ connect m₁ to ground). F<sub>f</sub>: friction between mᵢ and the floor.",
            true,
        );
        let mut ratio = system.static_ratio();
        ui.horizontal(|ui| {
            let l = ui.label("Static / sliding friction:");
            let r = ui
                .add(
                    egui::DragValue::new(&mut ratio)
                        .range(1.0..=5.0)
                        .speed(0.01)
                        .max_decimals(2)
                        .custom_formatter(|v, _| vib_models::text::box_text(v, 2))
                        .custom_parser(vib_models::text::box_number)
                        .prefix("× "),
                )
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Static / sliding friction"));
            changed |= r.changed();
            rich::tip(r, &self.tip("static"));
        });
        if changed && next.is_none() {
            let [m, k, c, f] = values;
            next = ChainSystem::new(m, k, c, f, ratio).ok();
        }
        if let Some(s) = next {
            self.handled();
            self.set_system(s);
        }
    }

    fn combo<T: PartialEq + Copy>(
        ui: &mut egui::Ui,
        id: &str,
        label: &str,
        value: &mut T,
        items: &[(T, String)],
        tip: &str,
    ) -> bool {
        let before = *value;
        let l = ui.label(label);
        let shown = items
            .iter()
            .find(|(v, _)| v == value)
            .map_or("", |(_, t)| t.as_str())
            .to_string();
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(shown)
            .width(ui.available_width().max(120.0) - 8.0)
            .show_ui(ui, |ui| {
                for (v, text) in items {
                    ui.selectable_value(value, *v, text.as_str());
                }
            })
            .response
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn excitation(&mut self, ui: &mut egui::Ui) {
        crate::controls::heading(ui, "Drive");
        let mut s = self.sim.force.settings.clone();
        let n = self.system().n();
        let (base_tip, chirp_tip, tune_tip) = (self.tip("base"), self.tip("chirp"), self.tip("tune"));
        let listed: Vec<ModeEntry> = self.entries.iter().filter(|e| e.listed()).cloned().collect();
        let mut tuned = None;
        egui::Grid::new("excitation").num_columns(2).show(ui, |ui| {
            Self::combo(
                ui,
                "input",
                "Input:",
                &mut s.base,
                &[(false, "Force on a mass".into()), (true, "Ground motion (base)".into())],
                &base_tip,
            );
            if !s.base {
                let masses: Vec<(usize, String)> = (0..n).map(|i| (i, format!("m{}", i + 1))).collect();
                Self::combo(ui, "target", "Apply to:", &mut s.target, &masses, "");
            }
            let kinds: Vec<(ForceKind, String)> = FORCE_KINDS.iter().map(|(k, t)| (*k, t.to_string())).collect();
            Self::combo(ui, "kind", "Type:", &mut s.kind, &kinds, "");
            ui.label("Amplitude:");
            if s.base {
                let mut mm = s.base_amplitude * 1e3;
                if controls::Number::new("", &mut mm, (-1e4, 1e4))
                    .name("Base amplitude")
                    .digits(3)
                    .suffix(" mm")
                    .tip("")
                    .alone()
                    .show(ui)
                {
                    s.base_amplitude = mm * 1e-3;
                }
            } else {
                controls::Number::new("", &mut s.amplitude, (-1e5, 1e5))
                    .name("Force amplitude")
                    .digits(3)
                    .suffix(" N")
                    .tip("")
                    .alone()
                    .show(ui);
            }
            ui.end_row();
            match s.kind {
                ForceKind::Harmonic => {
                    ui.label("Frequency:");
                    ui.horizontal(|ui| {
                        controls::Number::new("", &mut s.freq_hz, (0.001, 1000.0))
                            .name("Frequency")
                            .digits(3)
                            .suffix(" Hz")
                            .tip("")
                            .alone()
                            .show(ui);
                        let r = egui::ComboBox::from_id_salt("tune")
                            .selected_text("Tune to…")
                            .show_ui(ui, |ui| {
                                for e in &listed {
                                    let text = format!("{} ({} Hz)", e.key, number(e.freq_hz, 3));
                                    if ui.selectable_label(false, text).clicked() {
                                        tuned = Some(e.freq_hz);
                                    }
                                }
                            })
                            .response;
                        r.widget_info(|| {
                            egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Tune to a natural frequency")
                        });
                        rich::tip(r, &tune_tip);
                    });
                    ui.end_row();
                }
                ForceKind::Pulse => {
                    ui.label("Pulse length:");
                    controls::Number::new("", &mut s.pulse_duration, (1e-4, 10.0))
                        .name("Pulse length")
                        .digits(4)
                        .suffix(" s")
                        .tip("")
                        .alone()
                        .show(ui);
                    ui.end_row();
                }
                ForceKind::Chirp => {
                    ui.label("Sweep:");
                    ui.horizontal(|ui| {
                        controls::Number::new("", &mut s.sweep_start_hz, (0.001, 1000.0))
                            .name("Sweep from")
                            .digits(3)
                            .suffix(" Hz")
                            .tip(&chirp_tip)
                            .alone()
                            .show(ui);
                        ui.label("to");
                        controls::Number::new("", &mut s.sweep_end_hz, (0.001, 1000.0))
                            .name("Sweep to")
                            .digits(3)
                            .suffix(" Hz")
                            .tip(&chirp_tip)
                            .alone()
                            .show(ui);
                    });
                    ui.end_row();
                    ui.label("Sweep time:");
                    ui.horizontal(|ui| {
                        controls::Number::new("", &mut s.sweep_time, (0.1, 3600.0))
                            .name("Sweep time")
                            .digits(1)
                            .suffix(" s")
                            .tip(&chirp_tip)
                            .alone()
                            .show(ui);
                        let r = ui.checkbox(&mut s.sweep_log, "Log sweep");
                        rich::tip(r, &chirp_tip);
                    });
                    ui.end_row();
                }
                ForceKind::Step => {}
            }
        });
        if let Some(f) = tuned {
            s.freq_hz = f;
        }
        if s != self.sim.force.settings {
            self.handled();
            self.set_force(s);
        }
        let on = self.sim.force.on && self.sim.force.settings.kind != ForceKind::Pulse;
        let text = self.force_button_text();
        let mut button =
            egui::Button::new(egui::RichText::new(&text).strong()).min_size(egui::vec2(ui.available_width(), 36.0));
        if on {
            let force = self.force_color;
            button = egui::Button::new(
                egui::RichText::new(&text)
                    .strong()
                    .color(crate::controls::text_on(force)),
            )
            .fill(force)
            .min_size(egui::vec2(ui.available_width(), 36.0));
        }
        if ui.add(button).clicked() {
            self.handled();
            self.force_button();
        }
    }

    fn simulation(&mut self, ui: &mut egui::Ui) {
        crate::controls::heading(ui, "Simulation");
        let (fit_tip, auto_tip) = (self.tip("fit"), self.tip("auto_scale"));
        let listed: Vec<ModeEntry> = self.entries.iter().filter(|e| e.listed()).cloned().collect();
        let mut fit = None;
        egui::Grid::new("simulation").num_columns(2).show(ui, |ui| {
            let speeds: Vec<(usize, String)> = SPEEDS
                .iter()
                .enumerate()
                .map(|(i, s)| (i, format!("{}×", number(*s, 3))))
                .collect();
            let mut k = SPEEDS
                .iter()
                .position(|s| (*s - self.shown.speed).abs() < 1e-9)
                .unwrap_or(4);
            if Self::combo(ui, "speed", "Speed:", &mut k, &speeds, "") {
                self.shown.speed = SPEEDS[k];
            }
            ui.label("Plot window:");
            controls::Number::new("", &mut self.shown.window, (0.05, 120.0))
                .name("Plot window")
                .digits(2)
                .suffix(" s")
                .tip("")
                .alone()
                .show(ui);
            ui.end_row();
            ui.label("Fit window:");
            ui.horizontal(|ui| {
                let mut cycles = self.cycles;
                let changed = controls::Count::new("", &mut cycles, (1, 200))
                    .name("Fit window cycles")
                    .suffix(" cycles")
                    .tip(&fit_tip)
                    .alone()
                    .show(ui);
                if changed {
                    self.cycles = cycles;
                    fit = self.fit_mode.clone();
                }
                ui.label("of");
                let r = egui::ComboBox::from_id_salt("fit mode")
                    .selected_text("mode…")
                    .show_ui(ui, |ui| {
                        for e in &listed {
                            let text = format!("{} ({} Hz)", e.key, number(e.freq_hz, 3));
                            if ui.selectable_label(false, text).clicked() {
                                fit = Some(e.key.clone());
                            }
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Fit window mode"));
                rich::tip(r, &fit_tip);
            });
            ui.end_row();
        });
        if let Some(key) = fit {
            self.fit_to_mode(&key);
        }
        let r = ui.checkbox(&mut self.auto_scale, "Auto-scale animation and plots");
        if r.changed() {
            self.chain.auto_scale = self.auto_scale;
        }
        rich::tip(r, &auto_tip);
        ui.horizontal(|ui| {
            ui.label("Sim time:");
            let t = self.t();
            let back = self.scrub.filter(|s| (s - t).abs() > 1e-9); // paused at the end isn't looking back
            let clock = clock_text(t, self.sim.step_size(), back);
            crate::shown::record("label", &clock);
            ui.label(clock);
        });
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let n = self.system().n();
        let width = ui.available_width();
        ui.set_max_width(width); // nothing below widens the panel past what shows
        let top = (ui.available_height() * 0.36).clamp(170.0, 300.0);
        let window = self.window();
        // the chain as it is, or as the record had it at the moment scrubbed back to
        let at = self.scrub.and_then(|t| {
            let i = window.partition_point(|s| s.t < t).min(window.len().saturating_sub(1));
            window.get(i).map(|s| (s.x.clone(), s.f, s.g[0]))
        });
        let s = self.sim.force.settings.clone();
        let (x, force, target, scale, ground) = match (at, self.chain.held) {
            (Some((x, f, g)), _) => (x, if s.base { 0.0 } else { f }, s.target, s.amplitude.abs(), g),
            (None, None) => {
                let f = if s.base { 0.0 } else { self.sim.force.value() };
                (
                    self.sim.displacement().to_vec(),
                    f,
                    s.target,
                    s.amplitude.abs(),
                    self.sim.ground(),
                )
            }
            (None, Some(held)) => {
                // the arrow shows the force holding the mass: the springs' pull on it, reversed
                let (_, k, _) = self.system().matrices();
                let xg = self.sim.ground();
                let d = self.sim.displacement();
                let hold: f64 = (0..n).map(|j| k.at(held, j) * (d[j] - xg)).sum();
                (d.to_vec(), hold, held, hold.abs(), xg)
            }
        };
        drop(window);
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            masses: (0..MAX_DOF).map(|i| paint(&format!("mass.{i}"))).collect(),
            force: paint("force"),
            grey: paint("grey"),
            muted: paint("muted"),
        };
        let drag_tip = self.tip("drag");
        let mut did = Vec::new();
        ui.horizontal(|ui| {
            let w = ui.available_width();
            ui.allocate_ui(egui::vec2(w * 0.5, top), |ui| {
                let state = ChainState {
                    x: &x,
                    force,
                    target,
                    force_scale: scale,
                    ground,
                };
                did = self.chain.ui(ui, top, &state, &chain_paint, &drag_tip);
            });
            ui.allocate_ui(egui::vec2(ui.available_width(), top), |ui| {
                ui.vertical(|ui| self.side_panel(ui, top, paint));
            });
        });
        self.chain_did(did);
        // the strip chart's coordinates
        ui.horizontal(|ui| {
            let (method, tips) = (
                self.method(),
                (self.tip("coords.classical"), self.tip("coords.state_space")),
            );
            let tip = if method == Method::StateSpace { tips.1 } else { tips.0 };
            let l = ui.label("Plot coordinates:");
            let mut coords = self.shown.coords;
            let r = egui::ComboBox::from_id_salt("coords")
                .selected_text(COORD_NAMES[coords])
                .width(250.0)
                .show_ui(ui, |ui| {
                    for (i, name) in COORD_NAMES.iter().enumerate() {
                        ui.selectable_value(&mut coords, i, *name);
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Plot coordinates"));
            rich::tip(r, &tip);
            if coords != self.shown.coords {
                self.handled();
                self.shown.coords = coords;
            }
            if coords == COORD_FORCES {
                let mut element = self.element;
                let r = egui::ComboBox::from_id_salt("element")
                    .selected_text(sv::ELEMENT_FORCES[element.min(sv::ELEMENT_FORCES.len() - 1)].0)
                    .show_ui(ui, |ui| {
                        for (i, (text, _, _)) in sv::ELEMENT_FORCES.iter().enumerate() {
                            ui.selectable_value(&mut element, i, *text);
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Element forces of"));
                rich::tip(r, &self.tip("element"));
                self.element = element;
            }
        });
        self.strip(ui, paint);
    }

    /// Beside the chain: the picked mass's free-body diagram, or the energy (`SIDE`).
    fn side_panel(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let mut side = self.side;
        let r = egui::ComboBox::from_id_salt("proto side")
            .selected_text(SIDE[side])
            .width(ui.available_width() - 8.0)
            .show_ui(ui, |ui| {
                for (i, name) in SIDE.iter().enumerate() {
                    ui.selectable_value(&mut side, i, *name);
                }
            })
            .response;
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Beside the chain"));
        if side != self.side {
            self.side = side;
            self.shown.by_mode = side == 2;
        }
        if self.side == 0 {
            let fb = self.free_body();
            let t = self.t();
            if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
                self.labels = crate::plane_body::sizes(&fb);
                self.labels_at = t;
            }
            let labels = self.labels.clone();
            let h = (height - 30.0).max(100.0);
            crate::drawn::free_body_named(ui, h, &fb, &labels, FORCES_NAME, paint);
            return;
        }
        self.energy_panel(ui, height - 26.0, paint);
    }

    fn energy_panel(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let by_mode = self.shown.by_mode;
        let tip = if by_mode {
            self.tip("by_mode")
        } else {
            self.tip("by_type")
        };
        let sim = &self.sim;
        let ledger = (sim.energy_added, sim.work, sim.dissipated, sim.friction_loss);
        let state = energy_state(
            sim.system(),
            &self.modal,
            sim.displacement(),
            sim.velocity(),
            sim.ground(),
            self.ground_velocity,
            ledger,
        );
        let c = EnergyPaint {
            kinetic: paint("energy.kinetic"),
            potential: paint("energy.potential"),
            stored: paint("energy.stored"),
            added: paint("energy.added"),
            work: paint("force"),
            dissipated: paint("energy.dissipated"),
            friction: paint("energy.friction"),
            modes: (0..sv::MODE_COLORS).map(|r| paint(&sv::mode_role(r))).collect(),
            background: paint("background"),
            foreground: ui.visuals().text_color(),
            faint: paint("faint"),
            grey: paint("grey"),
        };
        let below = if by_mode { 0.0 } else { 52.0 };
        let h = (height - below).max(100.0);
        energy_bars(
            ui,
            egui::vec2(ui.available_width(), h),
            &state,
            self.energy_scale,
            by_mode,
            &c,
            &tip,
        );
        if !by_mode {
            legend(
                ui,
                &[
                    (c.kinetic, "kinetic T"),
                    (c.potential, "potential V"),
                    (c.stored, "stored"),
                    (c.added, "release or edit"),
                    (c.work, "work by force or ground"),
                    (c.dissipated, "dampers"),
                    (c.friction, "friction"),
                ],
            );
        }
    }

    /// The strip chart: the curves picked over the window, and the force or the ground beneath.
    fn strip(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let n = self.system().n();
        let mut view = plot_curves(self.shown.coords, self.element, n, &self.entries);
        if view.curves.is_empty() {
            // the masses' displacements, one curve a mass (`TimeHistoryPlot.set_dof`)
            view.title = "Displacement".into();
            view.curves = (0..n).map(|i| (format!("x{}", i + 1), format!("mass.{i}"))).collect();
        }
        let window = self.window();
        let rows: Vec<Vec<f64>> = window
            .iter()
            .map(|s| {
                plot_row(
                    self.shown.coords,
                    self.element,
                    &self.modal_map,
                    &s.x,
                    &s.v,
                    s.f,
                    &s.e,
                    &s.s_el,
                    s.g,
                )
            })
            .collect();
        let t: Vec<f64> = window.iter().map(|s| s.t).collect();
        drop(window);
        let full = ui.available_width().max(200.0);
        let width = full as usize;
        let keep = thinned(&rows, 2 * width);
        let k = view.curves.len();
        let curves: Vec<Curve> = (0..=k)
            .map(|j| {
                Curve::new(
                    keep.iter().map(|&i| t[i]).collect(),
                    keep.iter().map(|&i| rows[i][j]).collect(),
                )
            })
            .collect();
        let end = t.last().copied().unwrap_or(0.0);
        let w = self.shown.window;
        let (x0, x1) = ((end - w).max(0.0), end.max(w));
        let units = view.units.unwrap_or("m");
        let y_label = if units.is_empty() {
            view.title.clone()
        } else {
            format!("{} ({units})", view.title)
        };
        let peak = keep
            .iter()
            .flat_map(|&i| rows[i][..k].iter().map(|v| v.abs()))
            .fold(0.0f64, f64::max);
        let min_span = if view.units.is_none() {
            MIN_Y_SPAN
        } else {
            view.min_span
        };
        // Auto-scale on: the rest span until the motion outgrows it, then egui_plot's fit; off: held as it was.
        let span = (peak < min_span).then_some(min_span * 1.05);
        let auto_scale = self.auto_scale;
        let marks: Vec<f64> = self
            .sim
            .edits
            .iter()
            .copied()
            .filter(|m| *m > self.marks_from)
            .collect();
        let scrub = self.scrub;
        let (faint, strong) = (paint("faint"), paint("strong"));
        let colors: Vec<Color32> = view.curves.iter().map(|(_, role)| paint(role)).collect();
        let names: Vec<String> = view.curves.iter().map(|(name, _)| name.clone()).collect();
        let total = ui.available_height().max(240.0);
        let lin = (false, false);
        let (upper, force_curve) = curves.split_at(k);
        let upper = upper.to_vec();
        let force_curve = force_curve[0].clone();
        let response = still(ui, "sim strip", (total * 0.72 - 20.0).max(150.0), "", &y_label)
            .with(|p| p.width(full))
            .legend_top_left()
            .show(ui, {
                let marks = marks.clone();
                move |p| {
                    p.set_plot_bounds_x(x0..=x1);
                    if auto_scale {
                        plots::y_range(p, span.map(|s| (-s, s)));
                    } else {
                        plots::y_frozen(p);
                    }
                    p.hline(egui_plot::HLine::new("", 0.0).color(faint).width(1.0));
                    for (j, c) in upper.iter().enumerate() {
                        p.line(line(&names[j], c, colors[j], 1.0, lin));
                    }
                    for m in &marks {
                        p.vline(
                            VLine::new("", *m)
                                .color(faint)
                                .styled(LineStyle::Dashed { length: 5.0 }),
                        );
                    }
                    if let Some(s) = scrub {
                        p.vline(VLine::new("", s).color(strong).width(1.5));
                    }
                    (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
                }
            });
        if let Some(s) = scrub {
            plots::scrub_diamond(ui, &response.transform, s, strong);
        }
        let tip = if self.method() == Method::StateSpace {
            "coords.state_space"
        } else {
            "coords.classical"
        };
        rich::tip(response.response.clone(), &self.tip(tip));
        let b = response.transform.bounds();
        self.strip_y = (b.min()[1], b.max()[1]);
        self.scrubbed(response.inner, x0, end);
        let base = self.sim.force.settings.base;
        let force = paint("force");
        let f_label = if base { "Ground xg (m)" } else { "Force (N)" };
        let response = still(ui, "sim force", (total * 0.28).max(80.0), "Time (s)", f_label)
            .with(|p| p.width(full))
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                p.hline(egui_plot::HLine::new("", 0.0).color(faint).width(1.0));
                p.line(line("", &force_curve, force, 1.0, lin));
                for m in &marks {
                    p.vline(
                        VLine::new("", *m)
                            .color(faint)
                            .styled(LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(s) = scrub {
                    p.vline(VLine::new("", s).color(strong).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub {
            plots::scrub_diamond(ui, &response.transform, s, strong);
        }
        self.scrubbed(response.inner, x0, end);
    }

    /// Paused, a press on the strip chart looks back to that moment.
    fn scrubbed(&mut self, (pointer, pressed): (Option<egui_plot::PlotPoint>, bool), from: f64, end: f64) {
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.record.front().map(|s| s.t)
        {
            self.scrub = Some(at.x.clamp(first.max(from), end));
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                if ui.selectable_label(self.tab == i, *name).clicked() && self.tab != i {
                    self.tab = i;
                    if i == TAB_DAMPING {
                        self.damping_stale = true;
                    }
                }
            }
        });
        ui.separator();
        match self.tab {
            TAB_MODAL => {
                egui::ScrollArea::both()
                    .id_salt("modal")
                    .auto_shrink(false)
                    .show(ui, |ui| self.modal_tab(ui, paint));
            }
            TAB_FRF => self.frf_tab(ui, paint),
            TAB_DAMPING => self.damping_tab(ui, paint),
            _ => {}
        }
    }

    fn modal_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let method_tip = self.tip("method");
        let mut state_space = self.shown.state_space;
        ui.horizontal(|ui| {
            let l = ui.label("Method:");
            let r = egui::ComboBox::from_id_salt("method")
                .selected_text(self.method().text())
                .width(ui.available_width() - 8.0)
                .truncate()
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state_space, false, Method::Classical.text());
                    ui.selectable_value(&mut state_space, true, Method::StateSpace.text());
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Method"));
            rich::tip(r, &method_tip);
        });
        if state_space != self.shown.state_space {
            self.handled();
            self.shown.state_space = state_space;
            self.selected = None;
            self.refresh_method();
        }
        let system = self.system().clone();
        let zf = system
            .has_friction()
            .then(|| friction_zeta(&system, &self.modal, self.shown.amplitude * 1e-3));
        let table = table_view(&self.modal, self.method(), zf.as_deref());
        let shown: Vec<usize> = (0..table.headers.len()).filter(|c| !table.hidden.contains(c)).collect();
        let mut clicked = None;
        egui::ScrollArea::vertical()
            .id_salt("modes table")
            .max_height(260.0)
            .show(ui, |ui| {
                egui::Grid::new("modes")
                    .striped(true)
                    .num_columns(shown.len())
                    .show(ui, |ui| {
                        for &c in &shown {
                            let r = ui.strong(table.headers[c]);
                            rich::tip(r, table.tips[c]);
                        }
                        ui.end_row();
                        for (r, row) in table.rows.iter().enumerate() {
                            let lit = self.selected == Some(r);
                            for (j, &c) in shown.iter().enumerate() {
                                let text = egui::RichText::new(&row[c]);
                                let text = if j == 0 {
                                    text.color(paint(&table.colors[r]))
                                } else {
                                    text
                                };
                                if ui.selectable_label(lit, text).clicked() {
                                    clicked = Some(r);
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(r) = clicked {
            self.selected = Some(r);
        }
        let note = modal_note(&system, &self.modal, self.method());
        rich::tip(rich::label(ui, &note, false), &self.tip("coupling"));
        let state_space = self.method() == Method::StateSpace;
        let theta = if self.shown.animate {
            std::f64::consts::TAU * MODE_ANIMATION_HZ * self.wall
        } else {
            0.0
        };
        let h = 300.0;
        if state_space {
            ui.columns(2, |cols| {
                self.shape_plot(&mut cols[0], h, theta, paint);
                self.phasor(&mut cols[1], h, theta, paint);
            });
        } else {
            self.shape_plot(ui, h, theta, paint);
        }
        let release_tip = self.tip(if state_space {
            "release.state_space"
        } else {
            "release.classical"
        });
        let amp_tip = self.tip("amplitude");
        ui.horizontal_wrapped(|ui| {
            if ui.checkbox(&mut self.shown.animate, "Animate mode shapes").changed() {
                self.handled();
            }
            let l = ui.label("Initial displacement:");
            rich::tip(l, &amp_tip);
            controls::Number::new("", &mut self.shown.amplitude, (0.001, 1000.0))
                .name("Initial displacement")
                .digits(3)
                .suffix(" mm")
                .tip(&amp_tip)
                .alone()
                .show(ui);
            let b = ui.button("Release selected mode");
            let clicked = b.clicked();
            rich::tip(b, &release_tip);
            if clicked {
                self.handled();
                self.release_mode();
            }
        });
    }

    fn shape_plot(&self, ui: &mut egui::Ui, h: f32, theta: f64, paint: &dyn Fn(&str) -> Color32) {
        let n = self.system().n();
        let lit = self.selected;
        let state_space = self.method() == Method::StateSpace;
        let xs: Vec<f64> = (0..=n).map(|i| i as f64).collect();
        let shapes: Vec<(Curve, Color32, Option<String>, bool)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(r, e)| {
                let mut y = vec![0.0];
                y.extend(rotate(e, theta).iter().map(|z| z.re));
                let mut color = paint(&e.color);
                let dim = lit.is_some_and(|l| l != r);
                if dim {
                    color = color.gamma_multiply(50.0 / 255.0);
                }
                (Curve::new(xs.clone(), y), color, e.legend.clone(), lit == Some(r))
            })
            .collect();
        let envelope = lit.filter(|_| state_space).and_then(|r| self.entries.get(r)).map(|e| {
            let mut mag = vec![0.0];
            mag.extend(e.shape.iter().map(|z| z.norm()));
            (
                Curve::new(xs.clone(), mag.clone()),
                Curve::new(xs.clone(), mag.iter().map(|m| -m).collect()),
            )
        });
        let names: Vec<String> = std::iter::once("ground".to_string())
            .chain((1..=n).map(|i| format!("m{i}")))
            .collect();
        let grey = paint("grey");
        still(
            ui,
            "mode shapes",
            h,
            "Position along chain (0 = ground)",
            "Normalized amplitude",
        )
        .legend()
        .x_names(&names)
        .show(ui, move |p| {
            p.set_plot_bounds_x(-0.05 * n as f64..=1.05 * n as f64);
            crate::plots::bounds_y(p, -1.1..=1.1);
            for (c, color, legend, wide) in &shapes {
                let name = legend.clone().unwrap_or_default();
                p.line(line(&name, c, *color, if *wide { 4.0 } else { 2.0 }, (false, false)));
                p.points(
                    crate::plots::dots_of(&name, plots::points(c, false, false), *color, 4.0, true)
                        .marked(MarkerShape::Square),
                );
            }
            if let Some((up, down)) = &envelope {
                p.line(dashed("", up, grey, 1.0, (false, false)));
                p.line(dashed("", down, grey, 1.0, (false, false)));
            }
        });
    }

    fn phasor(&self, ui: &mut egui::Ui, h: f32, theta: f64, paint: &dyn Fn(&str) -> Color32) {
        let entry = self.entries.get(self.selected.unwrap_or(0));
        let Some(entry) = entry else { return };
        let z = rotate(entry, theta);
        let masses: Vec<Color32> = (0..z.len()).map(|i| paint(&format!("mass.{i}"))).collect();
        let faint = paint("faint");
        let title = format!("Complex plane: {}", entry.key);
        crate::shown::record("label", &title);
        ui.label(egui::RichText::new(title).small());
        let side = (ui.available_width()).min(h - 90.0).max(120.0);
        let circle: Vec<[f64; 2]> = (0..=96)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 96.0;
                [a.cos(), a.sin()]
            })
            .collect();
        let zs = z.clone();
        let r = still(ui, "phasor", side, "Re", "Im")
            .with(|p| p.data_aspect(1.0).width(side))
            .show(ui, move |p| {
                p.set_plot_bounds_x(-1.15..=1.15);
                crate::plots::bounds_y(p, -1.15..=1.15);
                p.line(crate::plots::drawn_line(circle, faint, 1.5).styled(LineStyle::Dotted { spacing: 4.0 }));
                p.hline(egui_plot::HLine::new("", 0.0).color(faint).width(1.0));
                p.vline(VLine::new("", 0.0).color(faint).width(1.0));
                for (i, zi) in zs.iter().enumerate() {
                    p.line(crate::plots::line_of(
                        "",
                        vec![[0.0, 0.0], [zi.re, zi.im]],
                        masses[i],
                        2.0,
                    ));
                    p.points(crate::plots::dots_of("", vec![[zi.re, zi.im]], masses[i], 4.0, true));
                    p.points(crate::plots::dots_of("", vec![[zi.re, 0.0]], masses[i], 3.5, false));
                }
            });
        rich::tip(r.response, &self.tip("phasor"));
        egui::Grid::new("phasor table")
            .striped(true)
            .num_columns(3)
            .show(ui, |ui| {
                ui.strong("Mass");
                ui.strong("|ψ|");
                rich::tip(
                    ui.strong("Phase"),
                    "Phase of each mass relative to the largest one. 0° / 180° everywhere means a real mode; anything \
                 else means the masses peak at different times.",
                );
                ui.end_row();
                for (i, zi) in entry.shape.iter().enumerate() {
                    let mut phase = (zi.im.atan2(zi.re).to_degrees() * 10.0).round() / 10.0 + 0.0;
                    if phase == -180.0 {
                        phase = 180.0;
                    }
                    ui.colored_label(paint(&format!("mass.{i}")), format!("m{}", i + 1));
                    ui.label(format!("{:.3}", zi.norm()));
                    ui.label(format!("{phase:+.1}°"));
                    ui.end_row();
                }
            });
    }

    fn frf_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let n = self.system().n();
        let mut compare = self.compare;
        let r = ui.add_enabled(
            n > 1,
            egui::Checkbox::new(&mut compare, "Compare with the chain without its last mass (dashed)"),
        );
        rich::tip(r, &self.tip("compare"));
        if compare != self.compare {
            self.handled();
            self.compare = compare;
            self.refresh_frf();
        }
        if self.system().has_friction() {
            let r = rich::label(ui, &self.tip("friction_frf_note"), true);
            rich::tip(r, &self.tip("friction_frf"));
        }
        let Some(view) = self.frf.clone() else { return };
        if self.friction_curves.is_none()
            && let Some(args) = &view.friction
        {
            self.friction_curves = Some(friction_view(args));
        }
        let friction = self.friction_curves.clone().filter(|_| view.friction.is_some());
        let f = &view.freqs;
        let s = &self.sim.force.settings;
        let drive = drive_hz(s, self.sim.force.on, self.sim.force.frequency(None)).filter(|f| *f > 0.0);
        let force = paint("force");
        let curve_style = |c: &FrfCurve| -> (Color32, f32, Option<LineStyle>) {
            let color = paint(&c.color);
            match c.style {
                "dash" => (color, 1.5, Some(LineStyle::Dashed { length: 8.0 })),
                "dashdot" => (color, 2.0, Some(LineStyle::Dashed { length: 12.0 })),
                _ => (color, 2.0, None),
            }
        };
        let drawn =
            |freqs: &[f64], ys: &[f64], name: &str, style: (Color32, f32, Option<LineStyle>), logs: (bool, bool)| {
                // a friction curve breaks where a mass sticks: each finite run its own line
                let mut lines = Vec::new();
                let mut run: (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
                for (x, y) in freqs.iter().zip(ys) {
                    if y.is_finite() && (!logs.1 || *y > 0.0) {
                        run.0.push(*x);
                        run.1.push(*y);
                    } else if !run.0.is_empty() {
                        lines.push(std::mem::take(&mut run));
                    }
                }
                if !run.0.is_empty() {
                    lines.push(run);
                }
                lines
                    .into_iter()
                    .enumerate()
                    .map(|(k, (x, y))| {
                        let c = Curve::new(x, y);
                        let l = line(if k == 0 { name } else { "" }, &c, style.0, style.1, logs);
                        match style.2 {
                            Some(st) => l.styled(st),
                            None => l,
                        }
                    })
                    .collect::<Vec<_>>()
            };
        let mut mags = Vec::new();
        let mut phases = Vec::new();
        for c in &view.curves {
            let st = curve_style(c);
            mags.extend(drawn(
                f,
                &c.magnitude,
                c.name.as_deref().unwrap_or(""),
                st,
                (true, true),
            ));
            if let Some(p) = &c.phase {
                phases.extend(drawn(f, p, "", st, (true, false)));
            }
        }
        if let Some((ff, curves)) = &friction {
            for c in curves {
                let st = curve_style(c);
                mags.extend(drawn(
                    ff,
                    &c.magnitude,
                    c.name.as_deref().unwrap_or(""),
                    st,
                    (true, true),
                ));
                if let Some(p) = &c.phase {
                    phases.extend(drawn(ff, p, "", st, (true, false)));
                }
            }
        }
        let lines: Vec<(f64, Color32)> = view
            .mode_lines
            .iter()
            .map(|(f, role)| (f.log10(), paint(role)))
            .collect();
        let span = (view.span.0.log10(), view.span.1.log10());
        let total = ui.available_height().max(300.0);
        crate::shown::record("label", &view.title);
        ui.label(egui::RichText::new(&view.title).small());
        let drive_line = drive.map(f64::log10);
        still(ui, "frf magnitude", total * 0.62 - 24.0, "", &rich::plain(view.label)) // an axis takes no markup (#950 A11)
            .logs(true, true)
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(span.0..=span.1);
                for l in mags {
                    p.line(l);
                }
                for (x, c) in &lines {
                    p.vline(VLine::new("", *x).color(*c).styled(LineStyle::Dotted { spacing: 4.0 }));
                }
                if let Some(x) = drive_line {
                    p.vline(
                        VLine::new("", x)
                            .color(force)
                            .width(2.0)
                            .styled(LineStyle::Dashed { length: 8.0 }),
                    );
                }
            });
        still(ui, "frf phase", total * 0.33, "Frequency (Hz)", "Phase (deg)")
            .logs(true, false)
            .show(ui, move |p| {
                p.set_plot_bounds_x(span.0..=span.1);
                for l in phases {
                    p.line(l);
                }
                if let Some(x) = drive_line {
                    p.vline(
                        VLine::new("", x)
                            .color(force)
                            .width(2.0)
                            .styled(LineStyle::Dashed { length: 8.0 }),
                    );
                }
            });
    }

    fn damping_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let n = self.system().n();
        let tip = self.tip("damping");
        let mut swept = self.shown.swept;
        let mut curves = self.shown.curves;
        let mut clear = false;
        ui.horizontal_wrapped(|ui| {
            let l = ui.label("Damper:");
            let name = |i: usize| {
                format!(
                    "c{}: {} to m{}",
                    i + 1,
                    if i == 0 { "wall".into() } else { format!("m{i}") },
                    i + 1
                )
            };
            let r = egui::ComboBox::from_id_salt("damper")
                .selected_text(name(swept))
                .show_ui(ui, |ui| {
                    for i in 0..n {
                        ui.selectable_value(&mut swept, i, name(i));
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Damper"));
            rich::tip(r, &tip);
            let r = ui.checkbox(&mut curves, "Show the curves");
            rich::tip(r, &tip);
            clear = ui.button("Clear points").clicked();
        });
        if swept != self.shown.swept || curves != self.shown.curves {
            self.handled();
            self.shown.swept = swept;
            self.shown.curves = curves;
            self.damping_stale = true;
        }
        if clear {
            self.clear_points();
        }
        self.settle_damping(false);
        let Some(view) = self.damping.clone() else { return };
        let muted = paint("muted");
        let grey = paint("grey");
        let mut drawn = Vec::new();
        for m in &view.modes {
            let color = paint(&m.role);
            drawn.push((m.clone(), color));
        }
        let marker = view.marker.map(f64::log10);
        let (xr, yr) = ((view.x_range.0.log10(), view.x_range.1.log10()), view.y_range);
        let pad = 0.02 * (xr.1 - xr.0);
        let approx = view.modes.iter().any(|m| m.approx.is_some());
        crate::shown::record("label", &view.title);
        ui.label(egui::RichText::new(&view.title).small());
        let h = (ui.available_height() - 120.0).max(200.0);
        let response = still(ui, "damping", h, &rich::plain(&view.x_label), view.y_label)
            .logs(true, false)
            .x_unprefixed()
            .legend_top_left()
            .show(ui, move |p| {
                p.set_plot_bounds_x(xr.0 - pad..=xr.1 + pad);
                crate::plots::bounds_y(p, yr.0..=yr.1);
                for (m, color) in &drawn {
                    if let Some((c, z)) = &m.exact {
                        for l in finite_lines(c, z, *color, 1.5, None) {
                            p.line(l);
                        }
                    }
                    if let Some((c, z)) = &m.approx {
                        let z: Vec<f64> = z.iter().map(|v| v.min(APPROX_CAP)).collect();
                        for l in finite_lines(c, &z, *color, 1.0, Some(LineStyle::Dashed { length: 6.0 })) {
                            p.line(l);
                        }
                    }
                    if !m.earlier.0.is_empty() {
                        p.points(dots(
                            "",
                            &Curve::new(m.earlier.0.clone(), m.earlier.1.clone()),
                            *color,
                            3.5,
                            false,
                            (true, false),
                        ));
                    }
                    p.points(dots(
                        &m.label,
                        &Curve::new(m.now.0.clone(), m.now.1.clone()),
                        *color,
                        4.0,
                        true,
                        (true, false),
                    ));
                }
                if approx {
                    p.line(
                        crate::plots::line_of("Approximation", Vec::<[f64; 2]>::new(), grey, 1.5)
                            .styled(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if let Some(x) = marker {
                    p.vline(
                        VLine::new("", x)
                            .color(muted)
                            .styled(LineStyle::Dotted { spacing: 4.0 }),
                    );
                }
            });
        rich::tip(response.response, &tip);
        rich::label(ui, &view.note, false);
    }
}

/// A curve on a log-c axis, broken where it's not finite.
fn finite_lines(
    c: &[f64],
    z: &[f64],
    color: Color32,
    width: f32,
    style: Option<LineStyle>,
) -> Vec<egui_plot::Line<'static>> {
    let mut out = Vec::new();
    let mut run: Vec<[f64; 2]> = Vec::new();
    let mut flush = |run: &mut Vec<[f64; 2]>| {
        if run.len() > 1 {
            let l = crate::plots::line_of("", std::mem::take(run), color, width);
            out.push(match style {
                Some(s) => l.styled(s),
                None => l,
            });
        }
        run.clear();
    };
    for (x, y) in c.iter().zip(z) {
        if x.is_finite() && *x > 0.0 && y.is_finite() {
            run.push([x.log10(), *y]);
        } else {
            flush(&mut run);
        }
    }
    flush(&mut run);
    out
}

impl Default for SimProtoPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for SimProtoPage {
    crate::page_methods!(trials, tab_names, defaults, motion, scrub, step, pluck);

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.t();
        self.scrub = (!on && self.record.len() > 1).then_some(t);
    }

    fn reset(&mut self) {
        self.sim.force.switch_off();
        self.reset_run();
        self.running = false;
    }

    fn started(&self) -> bool {
        self.t() > 0.0
    }

    fn defaults(&mut self) {
        self.picked = 0;
        self.side = 0;
        self.apply_trial(&SimTrial::default());
        self.preset_note = None;
        self.running = false;
        self.trial_box.unpick();
    }

    /// m₁ held the plots' amplitude out, the rest of the chain in static balance.
    fn pluck_hold(&mut self) {
        self.chain_did(vec![ChainDid::Grabbed(0)]);
        self.drag_mass(0, 1e-3 * self.shown.amplitude);
    }

    fn pluck_release(&mut self) {
        self.chain_did(vec![ChainDid::LetGo(0)]);
    }

    fn set_tab(&mut self, i: usize) {
        self.tab = i.min(TABS.len() - 1);
        if self.tab == TAB_DAMPING {
            self.damping_stale = true;
            self.settle_damping(true);
        }
    }

    fn chain(&self) -> Option<&ChainSystem> {
        Some(self.system())
    }

    fn follow_chain(&mut self, system: &ChainSystem) {
        self.set_system(system.clone());
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.practice)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<SimTrial>()
            .expect("Simulation & modal analysis's setup is its state");
        self.apply_trial(t);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.t(), self.shown.speed))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.shown.speed = SPEEDS[i];
        true
    }

    fn frame(&mut self, dt: f64) {
        self.wall += dt;
        if !self.running || self.chain.held.is_some() {
            return;
        }
        let speed = self.shown.speed;
        let wanted = (dt * speed).min(0.25 * speed + 0.05);
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.t());
        crate::timing::stepping(|| self.advance(duration));
        let ran = self.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_run();
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = paint_of(theme);
        self.mass_colors = (0..MAX_DOF).map(|i| paint(&format!("mass.{i}"))).collect();
        self.force_color = paint("force");
        self.chain.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        present::left("sim proto controls")
            .resizable(true)
            .default_size(320.0)
            .size_range(280.0..=420.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("sim proto tabs")
            .resizable(true)
            .default_size(390.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::both()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| present::filled(ui, self.tab, |ui| self.tabs(ui, &paint)));
            });
        present::center(ui, |ui| self.center(ui, &paint));
        // Running, the shell repaints; paused, only the shapes turning and a value waiting to land need it.
        if self.tab == TAB_MODAL && self.shown.animate && !self.running {
            ui.ctx().request_repaint();
        }
        if self.tab == TAB_DAMPING && self.damping_stale && !self.landing.is_empty() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_secs_f64(TYPING_S));
        }
        self.refresh_practice();
    }
}
