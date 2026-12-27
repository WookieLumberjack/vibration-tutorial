//! Operational modal analysis, ported (#689 item 14, port step 3) from `gui/oma.py`: the chain shaken by forces
//! nobody measures, its modes found from the accelerometers' signals alone, as the record comes in.
//!
//! The chain is the course's (the Simulation page's), followed when it changes there; on this page it runs live
//! (`vib_models::live_oma::LiveOma`): random forces at every mass or one, white or low-passed, and a machine's sine on
//! m1 if one runs; m, k and c change as it runs, on the chain's handles and in the boxes, this page's copy only (the
//! record starts again on the new chain). Left: the chain's picked element, the test (where the forces act, their
//! spectrum, the machine, the accelerometers, the record's length, the block and the sensors' noise), then the Things
//! to try (`native/data/oma_page.json`, the Python's). Center: the chain beside the picked mass's free body (the
//! ambient force drawn, never measured), the speed, the clock, Record again and Fit now (SSI on the record so far),
//! the accelerometers' signals as they run (scrubbed when paused), and what the record is doing. Right: the Spectrum
//! (the singular values building block by block, the peaks and their EFDD bells, the harmonics crossed out; a click
//! adds or drops a peak), the Modes (each exact mode against EFDD's and SSI's, and one peak's bell and
//! autocorrelation), SSI's Stabilization diagram (a click uses or drops a pole) and Theory, which points to the
//! notes. The block and the noise reprocess the record without recording again; SSI runs once the record is in, or
//! on Fit now.
//!
//! What the page shows is `vib_models::oma_views`' (golden-checked against the Python); this binds the controls to
//! the state (`OmaState`) and draws. The forces and the sensors' noise are the port's own generator's, not NumPy's:
//! a record reads the same as the Python's only on average.
//!
//! Working on it: `tests/oma_page.rs` (every control named, a record building and its modes found, the live changes,
//! the accelerometers, peaks and poles picked, Fit now, the scrub, predictions after play, Defaults, a practice
//! setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{LineStyle, MarkerShape, PlotPoint, Text, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::identification::Stability;
use vib_models::live_oma::{Ambient, BLOCKS, LiveOma, MAX_STEPS, OmaProcessing};
use vib_models::oma::Colour;
use vib_models::oma_trials::{self as trials, OmaState, SEED, SPEEDS, TAB_MODES, TAB_SPECTRUM, TAB_STABILIZATION};
use vib_models::oma_views::{self as view, Analysis, HEADERS, SsiFit};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, Sensors};
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, dots, line, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/oma_page.json");
pub const TABS: [&str; 4] = ["Spectrum", "Modes", "Stabilization", "Theory"];
pub const CHAIN_NAME: &str = "The chain under test";
pub const FORCES_NAME: &str = "The forces on the picked mass";
pub const COLOURS: [Colour; 2] = [Colour::White, Colour::LowPass];
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 400.0; // s of run: two blocks in since the reader's change
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const STEP: f64 = 10.0; // s: a test's step's slice
const POLE_REACH_PX: f32 = 8.0; // how near a click must be to pick a pole
const PEAK_REACH: f64 = 0.04; // a click on s₁ within this fraction of a peak's frequency drops it; else adds one
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Setups to come back to, each set going at once. Once you've watched a record build, \
                          some ask you to predict what you'll see first.</p>";
const SPEED_TIP: &str = "<p>Simulated seconds per second. An hour's record takes 36 s at 100×; slow it to see the \
                         chain move.</p>";
const AGAIN_TIP: &str = "<p>Throw the record away and record again, the chain running on.</p>";
const FIT_TIP: &str = "<p>Run SSI-cov on the record so far (it runs on its own once the record is in).</p>";
const AUTO_TIP: &str = "<p>Forget the peaks and poles picked by hand: s₁'s most prominent peaks, and one pole from \
                        each column that stays stable over five orders or more.</p>";
const STRIP_TITLE: &str = "Recorded: the accelerations alone, never the forces";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
                      bar, or F1.</p>";

/// A handle's limits and feel (`GRIPS`).
pub fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.001, 1e5, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e9, 0.3, 0.0),
        _ => Grip::new("damping", 0.0, 1e7, 0.3, 0.002),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `OmaState`), its prediction left to the trial box: a
/// field it leaves out, the default's.
pub fn trial(v: &Value) -> OmaState {
    let d = OmaState::default();
    let f = |k: &str, x: f64| v[k].as_f64().unwrap_or(x);
    let u = |k: &str, x: usize| v[k].as_u64().map_or(x, |n| n as usize);
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let colour = match v["colour"].as_str() {
        Some("LOW_PASS") => Colour::LowPass,
        Some("WHITE") => Colour::White,
        _ => d.colour,
    };
    OmaState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        forces: u("forces", d.forces),
        colour,
        corner: f("corner", d.corner),
        machine_hz: f("machine_hz", d.machine_hz),
        machine_force: f("machine_force", d.machine_force),
        sensors: v["sensors"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_i64).collect())
            .unwrap_or_default(),
        duration: f("duration", d.duration),
        block: u("block", d.block),
        noise: f("noise", d.noise),
        mode: u("mode", d.mode),
        speed: f("speed", d.speed),
        tab: u("tab", d.tab),
        machine: v["machine"].as_str().unwrap_or_default().into(),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

/// What a control's change does to the run (`_on_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    /// The test or the processing: the run set to the state as it runs.
    Run,
    /// Only what's drawn (the tab, the speed, the mode whose fit is drawn).
    View,
}

/// What FDD and EFDD depend on: worked out again when it changes (`_analysis_now`'s key).
#[derive(Clone, Debug, PartialEq)]
struct AnalysisKey {
    records: usize,
    blocks: usize,
    processing: OmaProcessing,
    ambient: Ambient,
    peaks: Option<Vec<f64>>,
}

/// What SSI's fit depends on (`_ssi_wanted`).
#[derive(Clone, Debug, PartialEq)]
struct SsiKey {
    records: usize,
    done: bool,
    processing: OmaProcessing,
    ambient: Ambient,
    poles: Option<Vec<(usize, f64)>>,
}

pub struct OmaPage {
    pub live: LiveOma,
    pub state: OmaState,       // the controls' values, resolved, the run's chain in it
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<OmaState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    pub element: usize,
    handled_at: Option<f64>,
    grip_start: f64,
    /// s₁'s peaks picked by hand (Hz); None: automatic.
    pub peaks: Option<Vec<f64>>,
    /// SSI's poles picked by hand, (order, Hz); None: automatic.
    pub poles: Option<Vec<(usize, f64)>>,
    picks_for: usize, // the record the picks were made on
    analysis: Option<(AnalysisKey, Analysis)>,
    ssi: Option<SsiFit>,
    ssi_key: Option<SsiKey>,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the chain is drawn at, scrubbed back on the strip.
    pub scrub: Option<f64>,
    strip_y: SteadyRange,
    budget: Budget,
}

impl OmaPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/oma_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<OmaState> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let tips = data["tips"]
            .as_object()
            .map(|o| {
                o.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let chain = opening_chain();
        let start = trials::resolve(&OmaState::default(), &chain);
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: trials::live(&start, SEED).expect("the opening chain's run"),
            state: start,
            followed: chain.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            chain_view,
            element: 0,
            handled_at: None,
            grip_start: 0.0,
            peaks: None,
            poles: None,
            picks_for: usize::MAX,
            analysis: None,
            ssi: None,
            ssi_key: None,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            strip_y: SteadyRange::default(),
            budget: Budget::default(),
        };
        page.setup(&OmaState::default(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says on `system`, its run from rest, started if `start` (`_setup`).
    pub fn setup(&mut self, t: &OmaState, system: &ChainSystem, start: bool) {
        let resolved = trials::resolve(t, system);
        self.live = trials::live(&resolved, SEED).expect("a chain's run");
        self.state = OmaState {
            name: String::new(),
            note: String::new(),
            ..resolved
        };
        if self.element >= self.live.n() {
            self.element = 0; // as the Python's lists fill: a place past the end is the first
        }
        self.chain_view.set_masses(self.live.system.masses());
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.forget();
        self.scrub = None;
        self.strip_y.reset();
        self.running = start;
    }

    /// What was worked out from the run: worked out again (`_forget`).
    fn forget(&mut self) {
        self.analysis = None;
        self.ssi = None;
        self.ssi_key = None;
        self.peaks = None;
        self.poles = None;
    }

    /// A Thing to try on the chain the page has (or its own): set up as it says, and set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &OmaState) {
        let system = t.chain().unwrap_or_else(|| self.live.system.clone());
        self.setup(t, &system, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the run (a change, a grip, a pick).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a control's change does to the run (`_on_field`): resolved against the run's chain.
    pub fn changed(&mut self, what: Changed) {
        if what == Changed::View {
            return;
        }
        let system = self.live.system.clone();
        let state = trials::resolve(&self.state.with_system(&system), &system);
        self.state = state;
        if trials::configure(&mut self.live, &self.state).is_ok() {
            self.chain_view.set_masses(self.live.system.masses());
        }
        self.handled();
    }

    /// A live change of this page's chain, not the course's.
    pub fn change_chain(&mut self, system: &ChainSystem) {
        self.handled();
        if self.live.set_system(system).is_ok() {
            self.budget.forget();
            self.chain_view.set_masses(self.live.system.masses());
            self.state = self.state.with_system(&self.live.system);
        }
    }

    /// The picked element's mass, spring or damper set to `value`, as it runs.
    pub fn set_element(&mut self, name: &str, value: f64) {
        let s = &self.live.system;
        let (mut m, mut k, mut c) = (s.masses().to_vec(), s.stiffness().to_vec(), s.damping().to_vec());
        let i = self.element;
        match name {
            "mass" => m[i] = value,
            "stiffness" => k[i] = value,
            _ => c[i] = value,
        }
        let n = m.len();
        if let Ok(system) = ChainSystem::new(m, k, c, vec![0.0; n], 1.0) {
            self.change_chain(&system);
        }
    }

    fn element_value(&self, name: &str) -> f64 {
        let (s, i) = (&self.live.system, self.element);
        match name {
            "mass" => s.masses()[i],
            "stiffness" => s.stiffness()[i],
            _ => s.damping()[i],
        }
    }

    /// The course's chain, as the page shows when it's changed there: set up as the trial showing says (or as it
    /// opens), at rest (`set_system`).
    pub fn follow(&mut self, system: &ChainSystem) {
        self.followed = system.clone();
        let t = self
            .trial_box
            .picked
            .and_then(|i| self.trials.get(i).cloned())
            .unwrap_or_default();
        self.setup(&t, system, false);
    }

    /// Throw the record away and record again, the chain running on (`record_again`).
    pub fn record_again(&mut self) {
        self.handled();
        self.live.restart();
    }

    /// SSI on the record so far (`fit_now`).
    pub fn fit_now(&mut self) {
        self.handled();
        self.fit_ssi();
    }

    /// Forget the peaks and poles picked by hand (`auto_pick`).
    pub fn auto_pick(&mut self) {
        self.peaks = None;
        self.poles = None;
        self.ssi_key = None;
    }

    /// Back to rest at t = 0, nothing recorded, waiting (`reset`).
    fn reset_run(&mut self) {
        let _ = self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.forget();
        self.scrub = None;
        self.budget.forget();
        self.strip_y.reset();
        self.running = false;
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            let before = self.live.t;
            self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t <= before {
                break;
            }
        }
        self.after_step();
    }

    /// The picks by hand belong to the record they were made on (`_picks`).
    fn picks(&mut self) {
        if self.picks_for != self.live.records {
            self.picks_for = self.live.records;
            self.peaks = None;
            self.poles = None;
            self.ssi = None;
            self.ssi_key = None;
        }
    }

    /// FDD and EFDD on the blocks in, worked out again only when what they depend on changed (`_analysis_now`).
    pub fn analysis(&mut self) -> &Analysis {
        self.picks();
        let blocks = self.live.spectra().map_or(0, |s| s.blocks);
        let key = AnalysisKey {
            records: self.live.records,
            blocks,
            processing: self.live.processing,
            ambient: self.live.ambient.clone(),
            peaks: self.peaks.clone(),
        };
        if self.analysis.as_ref().is_none_or(|(k, _)| *k != key) {
            let a = view::analyze(&mut self.live, self.peaks.as_deref());
            self.analysis = Some((key, a));
        }
        &self.analysis.as_ref().expect("worked out above").1
    }

    fn ssi_wanted(&self) -> SsiKey {
        SsiKey {
            records: self.live.records,
            done: self.live.done(),
            processing: self.live.processing,
            ambient: self.live.ambient.clone(),
            poles: self.poles.clone(),
        }
    }

    fn fit_ssi(&mut self) {
        self.picks();
        self.ssi = view::ssi_fit(&self.live, self.poles.as_deref());
        self.ssi_key = Some(self.ssi_wanted());
    }

    /// SSI's fit: run on its own once the record is in; a Fit now's kept while the record goes on, till something
    /// it depends on changes (`_ssi_now`).
    pub fn ssi_now(&mut self) -> Option<&SsiFit> {
        self.picks();
        if self.ssi_key.as_ref() != Some(&self.ssi_wanted()) {
            if self.live.done() {
                self.fit_ssi();
            } else {
                self.ssi = None;
                self.ssi_key = None;
            }
        }
        self.ssi.as_ref()
    }

    /// A click on s₁ at `x` Hz: the peak near it dropped, or the highest line near it added (`_on_sv_click`).
    pub fn click_spectrum(&mut self, x: f64) {
        let a = self.analysis().clone();
        let Some(d) = &a.fdd else {
            return;
        };
        let mut peaks = match &self.peaks {
            Some(p) => p.clone(),
            None => a.modes.iter().map(|m| m.peak_hz).collect(),
        };
        let reach = PEAK_REACH * x.max(0.1);
        let near = peaks
            .iter()
            .enumerate()
            .filter(|(_, p)| (*p - x).abs() <= reach)
            .min_by(|a, b| (a.1 - x).abs().total_cmp(&(b.1 - x).abs()))
            .map(|(k, _)| k);
        if let Some(k) = near {
            peaks.remove(k);
        } else {
            let best = (0..d.freqs.len())
                .filter(|&l| d.freqs[l] >= x - reach && d.freqs[l] <= x + reach && d.freqs[l] > 0.0)
                .reduce(|a, b| if d.s[b][0] > d.s[a][0] { b } else { a });
            let Some(l) = best else {
                return;
            };
            peaks.push(d.freqs[l]);
        }
        self.handled();
        peaks.sort_by(f64::total_cmp);
        self.peaks = Some(peaks);
    }

    /// A pole clicked on the diagram: used if it wasn't, dropped if it was (`_on_pole_clicked`).
    pub fn toggle_pole(&mut self, order: usize, hz: f64) {
        let Some(ssi) = self.ssi_now().cloned() else {
            return;
        };
        let mut picked = match &self.poles {
            Some(p) => p.clone(),
            None => ssi
                .poles
                .iter()
                .map(|&(o, i)| (o, ssi.stab.stab.pole(o, i).norm() / std::f64::consts::TAU))
                .collect(),
        };
        if let Some(k) = picked
            .iter()
            .position(|(o, f)| *o == order && (f - hz).abs() <= 1e-6 * hz.max(1.0))
        {
            picked.remove(k);
        } else {
            picked.push((order, hz));
        }
        self.handled();
        self.poles = Some(picked);
        self.fit_ssi();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut names: Vec<String> = [
            "force",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "stab_new",
            "stab_freq",
            "stab_stable",
            "good",
            "fair",
            "poor",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend((0..8).map(|i| format!("mass.{i}")));
        names.extend((0..8).map(|i| format!("mode.{i}")));
        let roles: HashMap<String, Color32> = names
            .iter()
            .filter_map(|r| Some((r.clone(), color(theme.role(r)?)?)))
            .collect();
        move |name: &str| {
            roles
                .get(name)
                .copied()
                .unwrap_or(if dark { Color32::LIGHT_GRAY } else { Color32::DARK_GRAY })
        }
    }

    // ------------------------------------------------------------- the left: the controls

    /// A number box named `name`: whether it changed.
    #[allow(clippy::too_many_arguments)]
    fn spin(
        ui: &mut egui::Ui,
        name: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
        enabled: bool,
    ) -> bool {
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let r = ui.add_enabled(
            enabled,
            egui::DragValue::new(value)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        changed
    }

    /// A number box in a form's grid, labelled `label` and named `name`: whether it changed.
    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        name: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let r = ui
            .add(
                egui::DragValue::new(value)
                    .range(range.0..=range.1)
                    .speed(speed)
                    .max_decimals(digits)
                    .custom_formatter(move |v, _| box_text(v, digits))
                    .custom_parser(box_number)
                    .suffix(suffix),
            )
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A combo box of `items` (their names), named `name`: whether it changed.
    fn pick<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        name: &str,
        value: &mut T,
        items: &[T],
        text: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let before = *value;
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(text(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, text(*it));
                }
            })
            .response;
        let title = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "element",
            "element_m",
            "element_k",
            "element_c",
            "forces",
            "colour",
            "machine",
            "sensors",
            "duration",
            "block",
            "noise",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let n = self.live.n();
        let mut what = None;
        let mut next_chain = None;
        let mut element_change: Option<(&str, f64)> = None;
        ui.strong("The chain");
        egui::Grid::new("oma chain").num_columns(2).show(ui, |ui| {
            let l = ui.label("Masses:");
            let mut count = self.followed.n();
            let r = ui
                .add(egui::DragValue::new(&mut count).range(1..=MAX_DOF).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Masses"));
            rich::tip(r, DOF_TIP);
            if count != self.followed.n() {
                next_chain = self.followed.resized(count).ok();
            }
            ui.end_row();
            ui.label("Element:");
            let names: Vec<usize> = (0..n).collect();
            Self::pick(
                ui,
                "Element",
                &mut self.element,
                &names,
                |i| format!("m{0}, k{0}, c{0}", i + 1),
                &tips["element"],
            );
            ui.end_row();
            for (name, label, range, digits, suffix, key) in [
                ("mass", "Its mass m:", (0.001, 1e5), 3, " kg", "element_m"),
                ("stiffness", "Its spring k:", (0.01, 1e9), 1, " N/m", "element_k"),
                ("damping", "Its damper c:", (0.0, 1e7), 3, " N·s/m", "element_c"),
            ] {
                let mut v = self.element_value(name);
                let title = label.trim_end_matches(':');
                if Self::number(ui, label, title, &mut v, range, digits, suffix, &tips[key]) {
                    element_change = Some((name, v));
                }
            }
        });
        ui.separator();

        ui.strong("The test");
        egui::Grid::new("oma test").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            ui.label("Forces on:");
            let places: Vec<usize> = (0..=n).collect();
            if Self::pick(
                ui,
                "Forces on",
                &mut s.forces,
                &places,
                |i| if i == 0 { "every mass".into() } else { format!("m{i}") },
                &tips["forces"],
            ) {
                what = Some(Changed::Run);
            }
            ui.end_row();
            ui.label("Spectrum:");
            ui.horizontal(|ui| {
                if Self::pick(
                    ui,
                    "The forces' spectrum",
                    &mut s.colour,
                    &COLOURS,
                    |c| c.name().into(),
                    &tips["colour"],
                ) {
                    what = Some(Changed::Run);
                }
                ui.label("corner");
                let low = s.colour == Colour::LowPass;
                if Self::spin(
                    ui,
                    "The low-pass's corner",
                    &mut s.corner,
                    (0.05, 1e3),
                    2,
                    " Hz",
                    &tips["colour"],
                    low,
                ) {
                    what = Some(Changed::Run);
                }
            });
            ui.end_row();
            ui.label("Machine on m1:");
            ui.horizontal(|ui| {
                if Self::spin(
                    ui,
                    "The machine's frequency",
                    &mut s.machine_hz,
                    (0.0, 1e3),
                    3,
                    " Hz",
                    &tips["machine"],
                    true,
                ) {
                    what = Some(Changed::Run);
                }
                ui.label("at");
                let on = s.machine_hz > 0.0;
                if Self::spin(
                    ui,
                    "The machine's force",
                    &mut s.machine_force,
                    (0.0, 1e4),
                    2,
                    " N",
                    &tips["machine"],
                    on,
                ) {
                    what = Some(Changed::Run);
                }
            });
            ui.end_row();
            let l = ui.label("Accelerometers:");
            let r = ui
                .horizontal_wrapped(|ui| {
                    let ticked: Vec<bool> = (0..n)
                        .map(|i| s.sensors.is_empty() || s.sensors.contains(&(i as i64)))
                        .collect();
                    let mut now = ticked.clone();
                    for (i, on) in now.iter_mut().enumerate() {
                        let name = format!("An accelerometer on m{}", i + 1);
                        let r = ui.checkbox(on, format!("m{}", i + 1));
                        r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, *on, &name));
                        rich::tip(r, &tips["sensors"]);
                    }
                    if now != ticked && now.iter().any(|t| *t) {
                        // one at least: the last one stays
                        s.sensors = if now.iter().all(|t| *t) {
                            vec![]
                        } else {
                            (0..n).filter(|i| now[*i]).map(|i| i as i64).collect()
                        };
                        what = Some(Changed::Run);
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips["sensors"]);
            ui.end_row();
            if Self::number(
                ui,
                "Record:",
                "Record",
                &mut s.duration,
                (10.0, 20_000.0),
                0,
                " s",
                &tips["duration"],
            ) {
                what = Some(Changed::Run);
            }
            ui.label("Block:");
            if Self::pick(ui, "Block", &mut s.block, &BLOCKS, |b| b.to_string(), &tips["block"]) {
                what = Some(Changed::Run);
            }
            ui.end_row();
            if Self::number(
                ui,
                "Sensor noise:",
                "Sensor noise",
                &mut s.noise,
                (0.0, 500.0),
                1,
                " %",
                &tips["noise"],
            ) {
                what = Some(Changed::Run);
            }
        });
        rich::label(ui, &view::info(&self.live), true);
        if let Some(system) = next_chain {
            self.follow(&system);
        } else {
            if let Some((name, v)) = element_change {
                self.set_element(name, v);
            }
            if let Some(w) = what {
                self.changed(w);
            }
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            match run {
                Run::Trial(i) => {
                    let t = self.trials[i].clone();
                    self.apply_trial(&t);
                }
                Run::StartPlacing(..) | Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let element = self.element.min(self.live.n() - 1);
        let d = view::chain_view(&self.live, element, scrubbed);
        self.chain_view.fit(d.peak);
        self.chain_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        self.chain_view.sensors = Some(Sensors {
            on: d.sensors.clone(),
            fill: paint("strong"),
            edge: paint("background"),
        });
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            masses: ["mass.0", "mass.1", "mass.2", "mass.3"]
                .iter()
                .map(|r| paint(r))
                .collect(),
            force: paint("force"),
            grey: paint("grey"),
            muted: paint("muted"),
        };
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.target,
            force_scale: d.force_scale,
            ground: 0.0,
        };
        // the Python's center column: the body 3 parts, the strip 3, the rows between
        let parts = (ui.available_height() - 110.0).max(300.0) / 6.0;
        let height = (3.0 * parts).clamp(130.0, 300.0);
        let tip = self.tip("chain");
        let fb = view::free_body(&self.live, element, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                // the chain 3 parts to its free body's 2, as the Python's
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.chain_view.ui(ui, height, &state, &chain_paint, &tip)
                    })
                    .inner;
                let r = ui
                    .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                        free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                    })
                    .response;
                rich::tip(r, &forces_tip);
                did
            })
            .inner;
        self.hand(did);

        let mut again = false;
        let mut fit = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.speed;
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(before))
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        ui.selectable_value(&mut self.state.speed, s, speed_text(s));
                    }
                })
                .response;
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            rich::tip(speed, SPEED_TIP);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
            again = rich::tip(ui.button("Record again"), AGAIN_TIP).clicked();
            fit = rich::tip(ui.button("Fit now"), FIT_TIP).clicked();
        });
        if again {
            self.record_again();
        }
        if fit {
            self.fit_now();
        }
        self.strip(ui, 3.0 * parts, paint, scrubbed);
        rich::label(ui, &view::readout(&mut self.live), false);
    }

    fn hand(&mut self, did: Vec<ChainDid>) {
        for d in did {
            match d {
                ChainDid::Picked(i) => self.element = i.min(self.live.n() - 1),
                ChainDid::GripTaken(name, i) => {
                    self.element = i.min(self.live.n() - 1);
                    self.grip_start = self.element_value(name);
                }
                ChainDid::GripMoved(name, _, distance) => {
                    let v = grip(name).dragged(self.grip_start, distance);
                    self.set_element(name, v);
                }
                _ => {}
            }
        }
    }

    /// Each accelerometer's signal as it runs, the changes marked, where the record starts; paused, pressed to
    /// scrub.
    fn strip(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let sv = view::strip(&self.live);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("strip_plot");
        let y = if sv.top > 0.0 {
            self.strip_y.fit(-sv.top, sv.top)
        } else {
            self.strip_y.shown
        };
        let first = self.live.record.t.first().copied();
        ui.label(egui::RichText::new(STRIP_TITLE).small());
        crate::shown::record("label", STRIP_TITLE);
        let response = still(ui, "strip", height.max(90.0), "Time (s)", "Acceleration (m/s²)")
            .x_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(sv.span.0..=sv.span.1);
                if let Some((lo, hi)) = y {
                    p.set_plot_bounds_y(lo..=hi);
                }
                for m in &sv.marks {
                    p.vline(
                        VLine::new("change", *m)
                            .color(paint("grey"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if let Some(at) = sv.record_from {
                    p.vline(
                        VLine::new("", at)
                            .color(paint("muted"))
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                for (curve, role) in &sv.signals {
                    p.line(line("", curve, paint(role), 1.0, lin));
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some(at.x.clamp(first.max(sv.span.0), self.live.t));
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        ui.separator();
        match self.state.tab {
            TAB_SPECTRUM => self.spectrum_tab(ui, paint),
            TAB_MODES => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.modes_tab(ui, paint));
            }
            TAB_STABILIZATION => self.stabilization_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn spectrum_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let a = self.analysis().clone();
        let sv = view::spectrum_view(&self.live, &a);
        let tip = self.tip("spectrum_plot");
        let ly = (false, true);
        let (lo, hi) = (sv.floor.log10(), sv.top.log10());
        let h = (ui.available_height() - 60.0).max(260.0);
        let (strong, grey, muted, force) = (paint("strong"), paint("grey"), paint("muted"), paint("force"));
        let roles: Vec<Color32> = sv.bells.iter().map(|(_, r)| paint(r)).collect();
        let peak_roles: Vec<Color32> = sv.peaks.iter().map(|(_, _, r)| paint(r)).collect();
        let response = still(ui, "spectrum", h, "Frequency (Hz)", "Singular value")
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(sv.band.0..=sv.band.1);
                p.set_plot_bounds_y(lo..=hi);
                for ((curve, _), c) in sv.bells.iter().zip(&roles) {
                    p.line(line("", curve, *c, 0.0, ly).fill(lo as f32).fill_alpha(80.0 / 255.0));
                }
                p.line(line("s₁", &sv.first, strong, 2.0, ly));
                for (k, curve) in sv.rest.iter().enumerate() {
                    let name = if k == 0 { "s₂, s₃, …" } else { "" };
                    p.line(line(name, curve, grey, 1.0, ly));
                }
                for (k, f) in sv.exact.iter().enumerate() {
                    p.vline(
                        VLine::new("", *f)
                            .color(muted)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                    let label = (k + 1).to_string();
                    crate::shown::record("label", &label);
                    p.text(Text::new("", PlotPoint::new(*f, lo + 0.95 * (hi - lo)), label).color(muted));
                }
                for ((f, s, _), c) in sv.peaks.iter().zip(&peak_roles) {
                    p.points(dots("", &Curve::point(*f, *s), *c, 4.5, false, ly));
                }
                for (f, s, label) in &sv.harmonics {
                    p.points(
                        dots("", &Curve::point(*f, *s), force, 7.0, false, ly)
                            .shape(MarkerShape::Cross)
                            .radius(7.0),
                    );
                    crate::shown::record("label", label);
                    let align = if *f > 0.6 * sv.band.1 {
                        egui::Align2::RIGHT_BOTTOM
                    } else {
                        egui::Align2::LEFT_BOTTOM
                    };
                    p.text(
                        Text::new("", PlotPoint::new(*f, s.log10()), label.as_str())
                            .color(force)
                            .anchor(align),
                    );
                }
                (p.response().clicked(), p.pointer_coordinate())
            });
        rich::tip(response.response.clone(), &tip);
        let (clicked, at) = response.inner;
        if clicked && let Some(at) = at {
            self.click_spectrum(at.x);
        }
        rich::label(ui, &sv.note, true);
    }

    fn modes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let a = self.analysis().clone();
        let ssi = self.ssi_now().cloned();
        let mv = view::modes_view(&self.live, &a, ssi.as_ref());
        let table_tip = self.tip("modes_table");
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("oma modes table")
                    .num_columns(HEADERS.len())
                    .spacing([8.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in HEADERS {
                            ui.label(egui::RichText::new(h).strong().small());
                        }
                        ui.end_row();
                        for row in &mv.rows {
                            for (text, role, tip) in row {
                                let mut t = egui::RichText::new(text);
                                if let Some(role) = role {
                                    t = t.color(paint(role));
                                }
                                let r = ui.label(t);
                                if !tip.is_empty() {
                                    r.on_hover_text(tip);
                                }
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        r.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::Role::Grid,
                true,
                "The modes found by EFDD and SSI against the exact ones",
            )
        });
        rich::tip(r, &table_tip);
        rich::label(ui, &mv.note, true);
        let mode_tip = self.tip("mode");
        ui.horizontal(|ui| {
            ui.label("EFDD of peak:");
            let r = ui.add(
                egui::DragValue::new(&mut self.state.mode)
                    .range(1..=mv.count.max(1))
                    .speed(0.05),
            );
            r.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "The peak whose EFDD fit is drawn")
            });
            rich::tip(r, &mode_tip);
        });
        let ev = view::efdd_view(&a, self.state.mode);
        let role = paint(&ev.role);
        let efdd_tip = self.tip("efdd_plot");
        let ly = (false, true);
        let lin = (false, false);
        let grey = paint("grey");
        // its decades only: in 110 px pyqtgraph thins its labels, egui's 1-2-5 would crowd
        let response = still(ui, "bell", 110.0, "Frequency (Hz)", "s₁")
            .logs(false, true)
            .decades()
            .show(ui, |p| {
                p.line(line("", &ev.near, grey, 1.0, ly));
                p.line(line("", &ev.bell, role, 2.0, ly));
            });
        rich::tip(response.response, &efdd_tip);
        let strong = paint("strong");
        let mirror = Curve::new(ev.envelope.x.clone(), ev.envelope.y.iter().map(|y| -y).collect());
        let response = still(ui, "correlation", 150.0, "Lag (s)", "Autocorrelation")
            .x_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=ev.span);
                p.line(line("", &ev.correlation, strong, 1.5, lin));
                p.line(dashed("", &ev.envelope, role, 1.0, lin));
                p.line(dashed("", &mirror, role, 1.0, lin));
                p.points(dots("", &ev.extremes, role, 3.5, false, lin));
            });
        rich::tip(response.response, &efdd_tip);
        rich::label(ui, &ev.note, true);
    }

    fn stabilization_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let a = self.analysis().clone();
        let ssi = self.ssi_now().cloned();
        let view = view::ssi_view(&self.live, &a, ssi.as_ref());
        let diagram = view.diagram.as_ref();
        let lin = (false, false);
        let h = (ui.available_height() - 80.0).max(260.0);
        let colors = [
            (Stability::New, "new", paint("stab_new"), true),
            (Stability::Frequency, "f held", paint("stab_freq"), false),
            (Stability::Stable, "f and ζ held", paint("stab_stable"), true),
        ];
        let tip = self.tip("stabilization_plot");
        let response = still(ui, "stabilization", h, "Frequency (Hz)", "Model order")
            .legend()
            .show(ui, |p| {
                if let Some(d) = diagram {
                    let pad = 0.02 * (d.band.1 - d.band.0);
                    p.set_plot_bounds_x(d.band.0 - pad..=d.band.1 + pad);
                    p.set_plot_bounds_y(-0.02 * (d.top + 1) as f64..=1.02 * (d.top + 1) as f64);
                    p.line(line("", &d.indicator, paint("grey"), 1.0, lin));
                    for (r, f) in view.exact.iter().enumerate() {
                        if d.band.0 <= *f && *f <= d.band.1 {
                            p.vline(
                                VLine::new("", *f)
                                    .color(paint(&format!("mode.{}", r % 8)))
                                    .style(LineStyle::Dotted { spacing: 3.0 }),
                            );
                        }
                    }
                }
                // every status in the legend from the start, as the Python's
                for (status, name, c, filled) in &colors {
                    let curve = diagram
                        .and_then(|d| d.points.iter().find(|(s, _, _)| s == status))
                        .map(|(_, curve, _)| curve.clone())
                        .unwrap_or_default();
                    let mut points = dots(name, &curve, *c, 3.5, *filled, lin);
                    if *status == Stability::Frequency {
                        points = points.shape(MarkerShape::Cross).radius(4.0);
                    }
                    p.points(points);
                }
                let used = diagram.map(|d| d.used.clone()).unwrap_or_default();
                p.points(dots("used", &used, paint("force"), 7.0, false, lin));
                (p.response().clicked(), p.response().interact_pointer_pos())
            });
        rich::tip(response.response.clone(), &tip);
        let (clicked, at) = response.inner;
        if clicked
            && let Some(at) = at
            && let Some(d) = diagram
        {
            let mut best: Option<(f32, usize, f64)> = None;
            for (_, curve, ids) in &d.points {
                for ((x, y), (order, _)) in curve.x.iter().zip(&curve.y).zip(ids) {
                    let pos = response.transform.position_from_point(&PlotPoint::new(*x, *y));
                    let dist = pos.distance(at);
                    if dist <= POLE_REACH_PX && best.is_none_or(|b| dist < b.0) {
                        best = Some((dist, *order, *x));
                    }
                }
            }
            if let Some((_, order, x)) = best {
                self.toggle_pole(order, x);
            }
        }
        let mut auto = false;
        ui.horizontal_wrapped(|ui| {
            auto = rich::tip(ui.button("Pick automatically"), AUTO_TIP).clicked();
        });
        if auto {
            self.auto_pick();
        }
        rich::label(ui, &view.note, true);
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for OmaPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for OmaPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn chain(&self) -> Option<&ChainSystem> {
        Some(&self.followed)
    }

    fn follow_chain(&mut self, system: &ChainSystem) {
        self.follow(system);
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.followed = opening_chain();
        let chain = self.followed.clone();
        self.setup(&OmaState::default(), &chain, false);
        self.state.tab = tab;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the ambient force.".into()
    }

    fn scrub(&self) -> Option<f64> {
        self.scrub
    }

    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        Some(&mut self.trial_box)
    }

    fn trial_names(&self) -> Vec<String> {
        self.trials.iter().map(|t| t.name.clone()).collect()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i].clone();
        self.apply_trial(&t);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        let run = self.trial_box.step(by);
        self.act(run.into_iter().collect());
    }

    fn tab_names(&self) -> Vec<String> {
        TABS.iter().map(|t| t.to_string()).collect()
    }

    fn set_tab(&mut self, i: usize) {
        self.state.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    /// A practice problem's setup (or Defaults'): its chain handed to the course, then the settings, at rest
    /// (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<OmaState>()
            .expect("Operational modal analysis's setup is its state")
            .clone();
        self.trial_box.unpick();
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.live.system.clone(),
        };
        self.setup(&t, &system, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, self.state.speed))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.state.speed = SPEEDS[i];
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * self.state.speed;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.advance(duration, MAX_STEPS));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("oma controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("oma tabs")
            .resizable(true)
            .default_size(470.0)
            .size_range(340.0..=680.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
