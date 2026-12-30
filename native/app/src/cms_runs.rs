//! The Substructuring page's two live tabs (`gui/cms_time.py`, `gui/cms_recovery.py`): the full chain and the
//! reduced model stepped side by side under one force at the tip, each exactly (`vib_models::cms_response`), drawn
//! as two chains one above the other at the same scale, with time histories under them.
//!
//! *Time response* plots the tip and each interface, full and reduced, and their difference. *Back expansion* runs
//! the reduced model with its interior recovered three ways (`vib_models::back_expansion`): it plots one interior
//! mass (what the boundary drags along and what the modes add), each recovery's error, and the force in one of
//! the substructure's springs; the lower chain shows the recovery picked, its recovered masses hollow.
//!
//! Both share the force controls, speed and window (`Drive`, the Python's `CMSRunView`). A new model (method, cut,
//! modes kept, or chain) starts both from rest; the same model again (a theme change) keeps the motion going. They
//! run while their tab shows and the run bar runs them (`CmsPage`: they open at rest, a trial starts them, #950 B6).

use crate::plots::Styled;
use std::collections::VecDeque;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle};
use vib_models::back_expansion::{RECOVERIES, RecoveryResponse, recovery_name};
use vib_models::cms_response::CmsResponse;
use vib_models::forcing::{ForceController, ForceKind, ForceSettings};
use vib_models::modal::ModalResult;
use vib_models::plot::Curve;
use vib_models::substructure::CmsModel;
use vib_models::text::{fmt_with, number};

use crate::chain_drawn::{ChainPaint, ChainState, ChainView};
use crate::plots::{dashed, line, still};
use crate::rich;
use crate::sim_drawn::thinned;

pub const KINDS: [ForceKind; 3] = [ForceKind::Step, ForceKind::Harmonic, ForceKind::Pulse];
const KIND_NAMES: [&str; 3] = ["Step (constant)", "Harmonic", "Rectangular pulse"]; // `k.value.split("  ")[0]`
pub const SPEEDS: [f64; 5] = [0.1, 0.25, 0.5, 1.0, 2.0];
const MIN_SPAN: f64 = 1e-9; // m; smaller motions are float noise
const CAPACITY: usize = 200_000; // samples kept (`SampleBuffer`'s)
const CHAIN_PX: f32 = 120.0;

/// The model a run was made for: a run made for the same one keeps going (`_model_key`).
type Key = (Vec<f64>, Vec<f64>, Vec<f64>, &'static str, Vec<usize>, Vec<usize>);

fn key_of(m: &CmsModel) -> Key {
    let s = &m.system;
    (
        s.masses().to_vec(),
        s.stiffness().to_vec(),
        s.damping().to_vec(),
        m.method,
        m.boundary.clone(),
        m.substructures.iter().map(|sub| sub.n_kept).collect(),
    )
}

/// A length as the notes under the plots write it (`_fmt`).
fn meters(v: f64) -> String {
    fmt_with(v, "m", 3, "m", "n", false)
}

fn sig(v: f64) -> String {
    number(v, 3)
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = v.fold((0.0, 0usize), |(s, c), x| (s + x * x, c + 1));
    if count == 0 { 0.0 } else { (sum / count as f64).sqrt() }
}

fn peak(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0f64, |m, x| m.max(x.abs()))
}

/// Recent samples, a row of columns a time, the oldest half dropped when full (`SampleBuffer`).
#[derive(Default)]
struct Buffer {
    rows: VecDeque<(f64, Vec<f64>)>,
}

impl Buffer {
    fn clear(&mut self) {
        self.rows.clear();
    }

    fn push(&mut self, t: f64, row: Vec<f64>) {
        if self.rows.len() >= CAPACITY {
            self.rows.drain(..CAPACITY / 2);
        }
        self.rows.push_back((t, row));
    }

    /// The last `seconds` of samples: their times and rows.
    fn window(&self, seconds: f64) -> (Vec<f64>, Vec<&Vec<f64>>) {
        let end = self.rows.back().map_or(0.0, |r| r.0);
        let start = self.rows.partition_point(|r| r.0 < end - seconds);
        self.rows.range(start..).map(|(t, r)| (*t, r)).unzip()
    }
}

/// The force at the tip, the speed and the plot window: what both runs share (`CMSRunView`).
pub struct Drive {
    pub force: ForceController,
    pub speed: f64,
    pub window: f64, // s
    target: f64,     // simulated time to catch up to
    tune: Vec<(String, f64)>,
}

impl Drive {
    fn new() -> Self {
        Self {
            force: ForceController::new(ForceSettings {
                kind: ForceKind::Step,
                amplitude: 10.0,
                freq_hz: 1.0,
                pulse_duration: 0.05,
                ..ForceSettings::default()
            }),
            speed: 1.0,
            window: 5.0,
            target: 0.0,
            tune: Vec::new(),
        }
    }

    /// The natural frequencies to tune the harmonic force to: the full chain's, then the reduced model's.
    fn tune_to(&mut self, model: &CmsModel, full: &ModalResult) {
        self.tune.clear();
        for (r, m) in full.modes.iter().enumerate() {
            if m.fn_hz() > 0.0 {
                self.tune
                    .push((format!("Mode {} true ({} Hz)", r + 1, number(m.fn_hz(), 4)), m.fn_hz()));
            }
        }
        for (r, f) in model.fn_hz().into_iter().enumerate() {
            if f > 0.0 {
                self.tune.push((
                    format!("Mode {} {} ({} Hz)", r + 1, model.short_name(), number(f, 4)),
                    f,
                ));
            }
        }
    }

    /// Its kind: a new kind switches the force off (`_apply`).
    pub fn set_kind(&mut self, kind: ForceKind) {
        if kind != self.force.settings.kind {
            self.force.switch_off();
        }
        self.force.settings.kind = kind;
    }

    /// The button: fire a pulse, or switch the force on or off (`_on_button`).
    pub fn press(&mut self) {
        if self.force.settings.kind == ForceKind::Pulse {
            self.force.fire_pulse();
        } else if self.force.on {
            self.force.switch_off();
        } else {
            self.force.switch_on();
        }
    }

    fn button_text(&self) -> &'static str {
        if self.force.settings.kind == ForceKind::Pulse {
            "Fire pulse"
        } else if self.force.on {
            "Stop force"
        } else {
            "Apply force"
        }
    }

    /// How far to advance for `duration` s more, from `t`: at most a quarter second behind (`step`).
    fn advance_by(&mut self, duration: f64, t: f64) -> f64 {
        self.target = (self.target + duration).min(t + 0.25 + duration);
        self.target - t
    }

    /// The controls row; whether Reset was pressed.
    fn ui(&mut self, ui: &mut egui::Ui, id: &str) -> bool {
        let mut reset = false;
        ui.horizontal_wrapped(|ui| {
            let s = &self.force.settings;
            let now = KINDS.iter().position(|k| *k == s.kind).unwrap_or(0);
            let l = ui.label("Force at tip:");
            let mut picked = now;
            egui::ComboBox::from_id_salt((id, "kind"))
                .selected_text(KIND_NAMES[now])
                .show_ui(ui, |ui| {
                    for (k, name) in KIND_NAMES.iter().enumerate() {
                        ui.selectable_value(&mut picked, k, *name);
                    }
                })
                .response
                .labelled_by(l.id)
                .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Force at tip"));
            if picked != now {
                self.set_kind(KINDS[picked]);
            }
            let mut amplitude = self.force.settings.amplitude;
            ui.add(
                egui::DragValue::new(&mut amplitude)
                    .range(-1e5..=1e5)
                    .custom_formatter(|v, _| number(v, 4))
                    .suffix(" N")
                    .speed(0.1),
            )
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Force amplitude"));
            self.force.settings.amplitude = amplitude;
            match self.force.settings.kind {
                ForceKind::Harmonic => {
                    let l = ui.label("at");
                    let mut f = self.force.settings.freq_hz;
                    ui.add(
                        egui::DragValue::new(&mut f)
                            .range(0.001..=1000.0)
                            .custom_formatter(|v, _| number(v, 4))
                            .suffix(" Hz")
                            .speed(0.01),
                    )
                    .labelled_by(l.id)
                    .widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Force frequency"));
                    let mut tuned = None;
                    egui::ComboBox::from_id_salt((id, "tune"))
                        .selected_text("Tune to…")
                        .show_ui(ui, |ui| {
                            for (name, hz) in &self.tune {
                                if ui.selectable_label(false, name).clicked() {
                                    tuned = Some(*hz);
                                }
                            }
                        })
                        .response
                        .on_hover_text("Drive at a natural frequency of the full model or of the reduced one")
                        .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Tune to"));
                    self.force.settings.freq_hz = tuned.unwrap_or(f);
                }
                ForceKind::Pulse => {
                    let l = ui.label("for");
                    let mut d = self.force.settings.pulse_duration;
                    ui.add(
                        egui::DragValue::new(&mut d)
                            .range(1e-4..=10.0)
                            .custom_formatter(|v, _| number(v, 4))
                            .suffix(" s")
                            .speed(0.001),
                    )
                    .labelled_by(l.id)
                    .widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Pulse duration"));
                    self.force.settings.pulse_duration = d;
                }
                _ => {}
            }
            if ui
                .add(egui::Button::new(self.button_text()).min_size(egui::vec2(130.0, 0.0)))
                .clicked()
            {
                self.press();
            }
            if ui
                .button("Reset")
                .on_hover_text("Both models back to rest, force off")
                .clicked()
            {
                reset = true;
            }
            let l = ui.label("Speed:");
            let mut speed = self.speed;
            egui::ComboBox::from_id_salt((id, "speed"))
                .selected_text(crate::sdof_page::speed_text(speed))
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        ui.selectable_value(&mut speed, s, crate::sdof_page::speed_text(s));
                    }
                })
                .response
                .labelled_by(l.id)
                .on_hover_text("Simulation speed (× real time)")
                .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            self.speed = speed;
            let l = ui.label("Window:");
            ui.add(
                egui::DragValue::new(&mut self.window)
                    .range(0.1..=60.0)
                    .custom_formatter(|v, _| number(v, 4))
                    .suffix(" s")
                    .speed(0.1),
            )
            .labelled_by(l.id)
            .on_hover_text("Plot window")
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Plot window"));
        });
        reset
    }
}

pub fn chain_paint(paint: &dyn Fn(&str) -> Color32) -> ChainPaint {
    ChainPaint {
        structure: paint("structure"),
        masses: (0..crate::coupling_page::MAX_DOF)
            .map(|i| paint(&format!("mass.{i}")))
            .collect(),
        force: paint("force"),
        grey: paint("grey"),
        muted: paint("muted"),
    }
}

/// A chain's title, then the chain.
fn chain_ui(ui: &mut egui::Ui, view: &mut ChainView, title: &str, state: &ChainState, paint: &ChainPaint, tip: &str) {
    ui.label(egui::RichText::new(title).strong());
    view.ui(ui, CHAIN_PX, state, paint, tip);
}

/// The x range a window of `w` s shows, ending at `end`.
fn span(end: f64, w: f64) -> (f64, f64) {
    let x0 = if end > w { (end - w).max(0.0) } else { 0.0 };
    (x0, x0 + w)
}

fn curve_of(t: &[f64], rows: &[&Vec<f64>], keep: &[usize], col: impl Fn(&Vec<f64>) -> f64) -> Curve {
    Curve::new(
        keep.iter().map(|&i| t[i]).collect(),
        keep.iter().map(|&i| col(rows[i])).collect(),
    )
}

// ------------------------------------------------------------- Time response

/// The Time response tab (`CMSTimeView`): two chains (full above, reduced below), and the tip and interfaces in time.
pub struct TimeRun {
    pub drive: Drive,
    pub sim: Option<CmsResponse>,
    key: Option<Key>,
    header: String,
    dofs: Vec<usize>, // the plotted masses: the tip, then each interface
    record: Buffer,   // per plotted mass: full, then reduced
    full_view: ChainView,
    red_view: ChainView,
    titles: (String, String),
}

impl TimeRun {
    pub fn new() -> Self {
        Self {
            drive: Drive::new(),
            sim: None,
            key: None,
            header: String::new(),
            dofs: vec![0],
            record: Buffer::default(),
            full_view: ChainView::default(),
            red_view: ChainView::default(),
            titles: (String::new(), String::new()),
        }
    }

    /// A new reduced model, or none and why: restarts from rest unless it's the same model as before (`set_model`).
    pub fn set_model(&mut self, model: Option<&CmsModel>, full: &ModalResult, reason: &str) {
        let key = model.map(key_of);
        if key.is_some() && key == self.key {
            return;
        }
        self.key = key;
        let Some(model) = model else {
            self.sim = None;
            self.header = vib_models::text::tint("poor", reason, true);
            self.record.clear();
            return;
        };
        let on = self.drive.force.on;
        let Ok(mut sim) = CmsResponse::new(model.clone(), self.drive.force.clone(), None) else {
            return;
        };
        sim.reset();
        self.drive.force = sim.force.clone();
        if on {
            self.drive.force.switch_on();
        }
        self.drive.target = 0.0;
        self.record.clear();
        let n = model.system.n();
        self.dofs = std::iter::once(n - 1)
            .chain(model.boundary[..model.boundary.len() - 1].iter().copied())
            .collect();
        for view in [&mut self.full_view, &mut self.red_view] {
            view.set_masses(model.system.masses());
            view.gain = 10.0;
        }
        let nr = model.n_red();
        self.titles = (
            format!("Full model: {n} DOFs"),
            format!(
                "{} reduced model: {nr} DOF{} ({} modal + {} boundary)",
                model.name(),
                if nr != 1 { "s" } else { "" },
                model.n_modal(),
                model.boundary.len()
            ),
        );
        self.header = format!(
            "<b>The {} model against the full chain, in time.</b> The same force acts at the tip (m{n}) of both; each \
             is stepped exactly, so any difference is the reduction error. Change the modes kept on the left and \
             watch the two lock together.",
            model.name()
        );
        self.drive.tune_to(model, full);
        self.sim = Some(sim);
    }

    /// Both models back to rest, the force off (`reset`).
    pub fn reset(&mut self) {
        if let Some(sim) = &mut self.sim {
            sim.force = self.drive.force.clone();
            sim.reset();
            self.drive.force = sim.force.clone();
        }
        self.drive.target = 0.0;
        self.record.clear();
    }

    /// On by `duration` s of simulated time (`step`).
    pub fn step(&mut self, duration: f64) {
        let Some(sim) = &mut self.sim else { return };
        let by = self.drive.advance_by(duration, sim.t);
        sim.force = self.drive.force.clone();
        let s = sim.advance(by);
        self.drive.force = sim.force.clone();
        for (k, &t) in s.t.iter().enumerate() {
            let row = self
                .dofs
                .iter()
                .map(|&d| s.x_full[k][d])
                .chain(self.dofs.iter().map(|&d| s.x_reduced[k][d]))
                .collect();
            self.record.push(t, row);
        }
    }

    pub fn t(&self) -> f64 {
        self.sim.as_ref().map_or(0.0, |s| s.t)
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, tip: &str, paint: &dyn Fn(&str) -> Color32) {
        rich::tip(rich::painted(ui, &self.header, false, paint), tip);
        if self.drive.ui(ui, "time") {
            self.reset();
        }
        let Some(sim) = &self.sim else { return };
        let (t, rows) = self.record.window(self.drive.window);
        let k = self.dofs.len();
        let (x_now, r_now) = (sim.x_full(), sim.x_reduced());
        let top = peak(x_now.iter().chain(&r_now).copied()).max(peak(rows.iter().flat_map(|r| r.iter().copied())));
        let n = sim.model.system.n();
        let short = sim.model.short_name().to_string();
        let f = self.drive.force.value();
        let amp = self.drive.force.settings.amplitude.abs();
        let chains = chain_paint(paint);
        for (view, x, title) in [
            (&mut self.full_view, &x_now, &self.titles.0),
            (&mut self.red_view, &r_now, &self.titles.1),
        ] {
            view.fit(top);
            let state = ChainState {
                x,
                force: f,
                target: n - 1,
                force_scale: amp,
                ground: 0.0,
            };
            chain_ui(ui, view, title, &state, &chains, tip);
        }
        let width = ui.available_width().max(200.0) as usize;
        let owned: Vec<Vec<f64>> = rows.iter().map(|r| (*r).clone()).collect();
        let keep = thinned(&owned, 2 * width);
        let mut lines = Vec::new();
        let mut errors = Vec::new();
        for (j, &d) in self.dofs.iter().enumerate() {
            let where_ = if j == 0 { "tip" } else { "interface" };
            let mass = paint(&format!("mass.{d}"));
            let red = if j == 0 { paint("strong") } else { mass };
            let full_c = curve_of(&t, &rows, &keep, |r| r[j]);
            let red_c = curve_of(&t, &rows, &keep, |r| r[k + j]);
            lines.push(line(
                &format!("x{} ({where_}) full", d + 1),
                &full_c,
                mass,
                1.0,
                (false, false),
            ));
            lines.push(dashed(&format!("x{} {short}", d + 1), &red_c, red, 1.0, (false, false)));
            let e = curve_of(&t, &rows, &keep, |r| r[k + j] - r[j]);
            errors.push((e, mass)); // its line built in its own plot, which keeps it (`plots::keep`)
        }
        let end = t.last().copied().unwrap_or(0.0);
        let (x0, x1) = span(end, self.drive.window);
        let xspan = peak(rows.iter().flat_map(|r| r.iter().copied())).max(MIN_SPAN) * 1.05;
        let espan = peak(rows.iter().flat_map(|r| (0..k).map(|j| r[k + j] - r[j]))).max(MIN_SPAN * 1e-3) * 1.05;
        let height = ((ui.available_height() - 50.0) * 0.5).max(120.0);
        let faint = paint("faint");
        still(ui, "cms time x", height * 1.2, "", "Displacement (m)")
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                crate::plots::bounds_y(p, -xspan..=xspan);
                p.hline(HLine::new("", 0.0).color(faint).width(1.0));
                for l in lines {
                    p.line(l);
                }
            });
        still(ui, "cms time e", height * 0.8, "Time (s)", "Reduced − full (m)").show(ui, move |p| {
            p.set_plot_bounds_x(x0..=x1);
            crate::plots::bounds_y(p, -espan..=espan);
            p.hline(HLine::new("", 0.0).color(faint).width(1.0));
            for (e, mass) in &errors {
                p.line(line("", e, *mass, 1.0, (false, false)));
            }
        });
        if t.len() > 1 {
            let tip_full: Vec<f64> = rows.iter().map(|r| r[0]).collect();
            let tip_err: Vec<f64> = rows.iter().map(|r| r[k] - r[0]).collect();
            let full_rms = rms(tip_full.iter().copied());
            let rel = if full_rms > MIN_SPAN {
                rms(tip_err.iter().copied()) / full_rms
            } else {
                0.0
            };
            let interfaces = if k > 1 {
                format!(
                    ", {} at the interface{}",
                    meters(peak(rows.iter().flat_map(|r| (1..k).map(|j| r[k + j] - r[j])))),
                    if k > 2 { "s" } else { "" }
                )
            } else {
                String::new()
            };
            let note = format!(
                "Over the last {} s: tip error {}% RMS of the full model's tip motion; largest |error| {} at the \
                 tip{interfaces}.   t = {:.2} s",
                sig(self.drive.window.min(t[t.len() - 1] - t[0])),
                sig(100.0 * rel),
                meters(peak(tip_err.iter().copied())),
                sim.t
            );
            rich::label(ui, &note, true);
        }
    }
}

// ------------------------------------------------------------- Back expansion

/// The Back expansion tab (`BackExpansionView`): the true and the back-expanded chain, and one interior mass and
/// spring in time.
pub struct RecoveryRun {
    pub drive: Drive,
    pub sim: Option<RecoveryResponse>,
    key: Option<Key>,
    header: String,
    record: Buffer, // the chain, the reduced coordinates, the enhanced interior
    full_view: ChainView,
    rec_view: ChainView,
    pub mass: Option<usize>,   // the interior mass plotted (0-based)
    pub spring: Option<usize>, // a spring of its substructure (0-based element)
    pub shown: usize,          // which recovery the lower chain shows (`RECOVERIES`)
}

impl RecoveryRun {
    pub fn new() -> Self {
        Self {
            drive: Drive::new(),
            sim: None,
            key: None,
            header: String::new(),
            record: Buffer::default(),
            full_view: ChainView::default(),
            rec_view: ChainView::default(),
            mass: None,
            spring: None,
            shown: 0,
        }
    }

    pub fn set_model(&mut self, model: Option<&CmsModel>, full: &ModalResult, reason: &str) {
        let key = model.map(key_of);
        if key.is_some() && key == self.key {
            return;
        }
        self.key = key;
        let Some(model) = model else {
            self.sim = None;
            self.header = vib_models::text::tint("poor", reason, true);
            self.record.clear();
            return;
        };
        let on = self.drive.force.on;
        let Ok(mut sim) = RecoveryResponse::new(model.clone(), self.drive.force.clone(), None) else {
            return;
        };
        sim.reset();
        self.drive.force = sim.run.force.clone();
        if on {
            self.drive.force.switch_on();
        }
        self.drive.target = 0.0;
        self.record.clear();
        let interior = sim.recovery.interior.clone();
        for view in [&mut self.full_view, &mut self.rec_view] {
            view.set_masses(model.system.masses());
            view.gain = 10.0;
        }
        self.rec_view.recovered = interior.clone();
        // the mass plotted kept if it's still interior, else the first; its spring kept if it's still its own
        self.mass = self.mass.filter(|m| interior.contains(m)).or(interior.first().copied());
        let previous = self.spring;
        self.spring = None;
        self.fill_springs(&sim, previous);
        let sub_word = if model.substructures.len() > 1 {
            "each substructure's"
        } else {
            "the substructure's"
        };
        let rows = if model.free() {
            "x<sub>i</sub> = R x<sub>b</sub> + (Φ<sub>ik</sub> − RΦ<sub>bk</sub>) q"
        } else {
            "x<sub>i</sub> = Ψ x<sub>b</sub> + Φ<sub>k</sub> q"
        };
        let ni = interior.len();
        self.header = if ni > 0 {
            format!(
                "<b>Back expansion: the interior, recovered after the coupled solve.</b> The {} model solves only for \
                 its {} reduced coordinates [q, x<sub>b</sub>]; the {ni} interior mass{} (hollow) are recovered from \
                 them with {sub_word} own rows of T, {rows}, or from x<sub>b</sub> alone, or by re-solving the \
                 interior with x<sub>b</sub>(t) imposed.",
                model.name(),
                model.n_red(),
                if ni != 1 { "es" } else { "" }
            )
        } else {
            "<b>Back expansion.</b> Every mass is a boundary DOF of this model, so the coupled solve already gives \
             them all: there is no interior to recover. Remove a cut on the left."
                .to_string()
        };
        self.drive.tune_to(model, full);
        self.sim = Some(sim);
    }

    /// The springs of the plotted mass's substructure: each element, and its name.
    fn springs(&self) -> Vec<(usize, String)> {
        let (Some(sim), Some(d)) = (&self.sim, self.mass) else {
            return Vec::new();
        };
        let Some(s) = sim.recovery.owner(d) else {
            return Vec::new();
        };
        sim.run.model.substructures[s]
            .elements
            .iter()
            .map(|&e| {
                let left = if e == 0 { "ground".to_string() } else { format!("m{e}") };
                (e, format!("Spring k{} ({left}–m{})", e + 1, e + 1))
            })
            .collect()
    }

    /// The spring plotted: `keep` if it's of the mass's substructure, else the one on the mass's left
    /// (`_fill_springs`).
    fn fill_springs(&mut self, sim: &RecoveryResponse, keep: Option<usize>) {
        let Some(d) = self.mass else {
            self.spring = None;
            return;
        };
        let els = sim
            .recovery
            .owner(d)
            .map(|s| sim.run.model.substructures[s].elements.clone())
            .unwrap_or_default();
        self.spring = keep.filter(|e| els.contains(e)).or(Some(d));
    }

    /// Plot interior mass `mass` (0-based) and, if given, spring `spring` (0-based element) (`select`).
    pub fn select(&mut self, mass: usize, spring: Option<usize>) {
        let Some(sim) = self.sim.take() else { return };
        if sim.recovery.interior.contains(&mass) {
            self.mass = Some(mass);
            self.fill_springs(&sim, None);
            if let Some(e) = spring {
                let els = sim
                    .recovery
                    .owner(mass)
                    .map(|s| sim.run.model.substructures[s].elements.clone())
                    .unwrap_or_default();
                if els.contains(&e) {
                    self.spring = Some(e);
                }
            }
        }
        self.sim = Some(sim);
    }

    pub fn reset(&mut self) {
        if let Some(sim) = &mut self.sim {
            sim.run.force = self.drive.force.clone();
            sim.reset();
            self.drive.force = sim.run.force.clone();
        }
        self.drive.target = 0.0;
        self.record.clear();
    }

    pub fn t(&self) -> f64 {
        self.sim.as_ref().map_or(0.0, |s| s.run.t)
    }

    pub fn step(&mut self, duration: f64) {
        let Some(sim) = &mut self.sim else { return };
        let by = self.drive.advance_by(duration, sim.run.t);
        sim.run.force = self.drive.force.clone();
        let s = sim.record(by);
        self.drive.force = sim.run.force.clone();
        let interior = &sim.recovery.interior;
        for (k, &t) in s.t.iter().enumerate() {
            let row = s.x_full[k]
                .iter()
                .chain(&s.r[k])
                .copied()
                .chain(interior.iter().map(|&i| s.x_enhanced[k][i]))
                .collect();
            self.record.push(t, row);
        }
    }

    /// Each recovery's displacements of the whole chain from the reduced coordinates `r` and the enhanced interior
    /// `xe`, None where it has none (`_recovered`).
    fn recovered(sim: &RecoveryResponse, r: &[f64], xe: &[f64]) -> [Option<Vec<f64>>; 3] {
        let rec = &sim.recovery;
        let coupled = rec.coupled(r);
        let mut enhanced = coupled.clone();
        for (a, &i) in rec.interior.iter().enumerate() {
            enhanced[i] = xe[a];
        }
        [Some(coupled), rec.boundary_only(r), Some(enhanced)]
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, tip: &str, paint: &dyn Fn(&str) -> Color32) {
        rich::tip(rich::painted(ui, &self.header, false, paint), tip);
        if self.drive.ui(ui, "recovery") {
            self.reset();
        }
        let springs = self.springs();
        let Some(sim) = self.sim.take() else { return };
        let model = &sim.run.model;
        // the picks: the interior mass, its spring, and the recovery the lower chain shows
        let (mut mass_to, mut spring_to, mut shown_to) = (None, None, None);
        ui.horizontal_wrapped(|ui| {
            let l = ui.label("Interior mass:");
            let name = |i: usize| {
                let s = sim.recovery.owner(i).map_or('?', |s| model.substructures[s].name);
                format!("m{} (in {s})", i + 1)
            };
            egui::ComboBox::from_id_salt("recovery mass")
                .selected_text(self.mass.map(name).unwrap_or_default())
                .show_ui(ui, |ui| {
                    for &i in &sim.recovery.interior {
                        if ui.selectable_label(self.mass == Some(i), name(i)).clicked() {
                            mass_to = Some(i);
                        }
                    }
                })
                .response
                .labelled_by(l.id)
                .on_hover_text("The interior mass whose recovered motion is plotted")
                .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Interior mass"));
            let l = ui.label("Spring:");
            let now = springs
                .iter()
                .find(|(e, _)| Some(*e) == self.spring)
                .map(|(_, n)| n.clone());
            egui::ComboBox::from_id_salt("recovery spring")
                .selected_text(now.unwrap_or_default())
                .show_ui(ui, |ui| {
                    for (e, name) in &springs {
                        if ui.selectable_label(self.spring == Some(*e), name).clicked() {
                            spring_to = Some(*e);
                        }
                    }
                })
                .response
                .labelled_by(l.id)
                .on_hover_text("A spring of the same substructure, whose force is recovered")
                .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Spring"));
            let l = ui.label("Lower chain:");
            egui::ComboBox::from_id_salt("recovery chain")
                .selected_text(recovery_name(RECOVERIES[self.shown]))
                .show_ui(ui, |ui| {
                    for (k, key) in RECOVERIES.iter().enumerate() {
                        if ui.selectable_label(self.shown == k, recovery_name(key)).clicked() {
                            shown_to = Some(k);
                        }
                    }
                })
                .response
                .labelled_by(l.id)
                .on_hover_text("Which recovery the lower chain shows")
                .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Lower chain"));
        });
        if let Some(i) = mass_to {
            self.mass = Some(i);
            self.fill_springs(&sim, None);
        }
        if let Some(e) = spring_to {
            self.spring = Some(e);
        }
        if let Some(k) = shown_to {
            self.shown = k;
        }
        self.draw(ui, &sim, tip, paint);
        self.sim = Some(sim);
    }

    fn draw(&mut self, ui: &mut egui::Ui, sim: &RecoveryResponse, tip: &str, paint: &dyn Fn(&str) -> Color32) {
        let model = &sim.run.model;
        let rec = &sim.recovery;
        let (n, nr) = (model.system.n(), model.n_red());
        let (d, e) = (self.mass, self.spring);
        // the chains, now
        let now = Self::recovered(
            sim,
            &sim.r(),
            &rec.interior.iter().map(|&i| sim.x_enhanced()[i]).collect::<Vec<_>>(),
        );
        let x_rec = now[self.shown].clone().unwrap_or_else(|| sim.run.x_reduced());
        let x_true = sim.run.x_full();
        let (t, rows) = self.record.window(self.drive.window);
        let top =
            peak(x_true.iter().chain(&x_rec).copied()).max(peak(rows.iter().flat_map(|r| r[..n].iter().copied())));
        let f = self.drive.force.value();
        let amp = self.drive.force.settings.amplitude.abs();
        let chains = chain_paint(paint);
        let lower = format!(
            "Back-expanded from the {} coupled solve: boundary solved, interior recovered — {}",
            model.short_name(),
            recovery_name(RECOVERIES[self.shown]).to_lowercase()
        );
        for (view, x, title) in [
            (&mut self.full_view, &x_true, format!("Full model: {n} DOFs, the truth")),
            (&mut self.rec_view, &x_rec, lower),
        ] {
            view.fit(top);
            let state = ChainState {
                x,
                force: f,
                target: n - 1,
                force_scale: amp,
                ground: 0.0,
            };
            chain_ui(ui, view, &title, &state, &chains, tip);
        }
        let (Some(d), Some(e)) = (d, e) else {
            if d.is_none() {
                rich::label(ui, "No interior masses to recover.", true);
            }
            return;
        };
        if t.is_empty() {
            return;
        }
        // each sample: the truth, the reduced coordinates, the enhanced interior
        let samples: Vec<(&[f64], &[f64], &[f64])> =
            rows.iter().map(|r| (&r[..n], &r[n..n + nr], &r[n + nr..])).collect();
        let recs: Vec<[Option<Vec<f64>>; 3]> = samples.iter().map(|(_, r, xe)| Self::recovered(sim, r, xe)).collect();
        let true_x: Vec<f64> = samples.iter().map(|s| s.0[d]).collect();
        let coupled: Vec<f64> = recs.iter().map(|r| r[0].as_ref().map_or(0.0, |x| x[d])).collect();
        let from_b: Vec<f64> = samples.iter().map(|s| rec.from_boundary(s.1)[d]).collect();
        let from_q: Vec<f64> = samples.iter().map(|s| rec.from_modes(s.1)[d]).collect();
        let true_f: Vec<f64> = samples.iter().map(|s| rec.spring_forces(s.0)[e]).collect();
        let has: Vec<bool> = (0..3).map(|k| recs[0][k].is_some()).collect();
        let errs: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                recs.iter()
                    .zip(&true_x)
                    .map(|(r, tx)| r[k].as_ref().map_or(0.0, |x| x[d] - tx))
                    .collect()
            })
            .collect();
        let forces: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                recs.iter()
                    .map(|r| r[k].as_ref().map_or(0.0, |x| rec.spring_forces(x)[e]))
                    .collect()
            })
            .collect();
        // the curves, thinned to the plot's width
        let width = ui.available_width().max(200.0) as usize;
        let cols: Vec<Vec<f64>> = (0..t.len())
            .map(|i| vec![true_x[i], coupled[i], from_b[i], from_q[i], true_f[i]])
            .collect();
        let keep = thinned(&cols, 2 * width);
        let c = |v: &[f64]| {
            Curve::new(
                keep.iter().map(|&i| t[i]).collect(),
                keep.iter().map(|&i| v[i]).collect(),
            )
        };
        let cb = !model.free();
        let parts = if cb {
            ("Ψ x<sub>b</sub>", "Φ<sub>k</sub> q")
        } else {
            ("R x<sub>b</sub>", "(Φ<sub>ik</sub> − RΦ<sub>bk</sub>) q")
        };
        let m = format!("x{}", d + 1);
        let mass_color = paint(&format!("mass.{d}"));
        let spring_color = paint(&format!("mass.{e}"));
        let (strong, muted, faint) = (paint("strong"), paint("muted"), paint("faint"));
        let rec_colors = [strong, paint("fair"), paint("fit")];
        let lin = (false, false);
        // each plot's series built inside it, so it keeps its own (built before, the first plot shown took them all)
        let x_lines = || {
            vec![
                line(&format!("{m} true"), &c(&true_x), mass_color, 1.0, lin),
                dashed(&format!("{m} recovered = sum of:"), &c(&coupled), strong, 1.0, lin),
                line(
                    &rich::plain(&format!("{}{}", parts.0, if cb { " (= boundary only)" } else { "" })),
                    &c(&from_b),
                    muted,
                    1.0,
                    lin,
                )
                .styled(LineStyle::Dotted { spacing: 4.0 }),
                line(&rich::plain(parts.1), &c(&from_q), paint("mode.4"), 1.0, lin)
                    .styled(LineStyle::Dashed { length: 8.0 }),
            ]
        };
        let rec_line = |k: usize, v: &[f64]| {
            let l = line(recovery_name(RECOVERIES[k]), &c(v), rec_colors[k], 1.0, lin);
            if k == 0 {
                l.styled(LineStyle::Dashed { length: 6.0 })
            } else {
                l
            }
        };
        let e_lines = || -> Vec<_> { (0..3).filter(|&k| has[k]).map(|k| rec_line(k, &errs[k])).collect() };
        let f_lines = || {
            let mut f = vec![line(&format!("k{} true", e + 1), &c(&true_f), spring_color, 1.0, lin)];
            f.extend((0..3).filter(|&k| has[k]).map(|k| rec_line(k, &forces[k])));
            f
        };
        type Lines<'l> = &'l dyn Fn() -> Vec<egui_plot::Line<'static>>;
        let (x_lines, e_lines, f_lines): (Lines, Lines, Lines) = (&x_lines, &e_lines, &f_lines);
        let end = t[t.len() - 1];
        let (x0, x1) = span(end, self.drive.window);
        let xs = [&true_x, &coupled, &from_b, &from_q]
            .iter()
            .map(|v| peak(v.iter().copied()))
            .fold(MIN_SPAN, f64::max);
        let es = (0..3)
            .filter(|&k| has[k])
            .map(|k| peak(errs[k].iter().copied()))
            .fold(MIN_SPAN * 1e-3, f64::max);
        let fs = (0..3)
            .filter(|&k| has[k])
            .map(|k| peak(forces[k].iter().copied()))
            .fold(peak(true_f.iter().copied()).max(1e-9), f64::max);
        let height = ((ui.available_height() - 50.0) / 3.0).max(110.0);
        let springs = self.springs();
        let spring_title = springs
            .iter()
            .find(|(s, _)| *s == e)
            .map(|(_, n)| n.clone())
            .unwrap_or_default();
        for (id, title, y_label, x_label, lines, s) in [
            (
                "cms rec x",
                format!("Interior mass m{}", d + 1),
                "Displacement (m)",
                "",
                x_lines,
                xs,
            ),
            ("cms rec e", String::new(), "Error (m)", "", e_lines, es),
            ("cms rec f", spring_title, "Force (N)", "Time (s)", f_lines, fs),
        ] {
            if !title.is_empty() {
                ui.label(egui::RichText::new(title).strong());
            }
            // its key above it: a legend inside a plot this short covers most of it
            still(ui, id, height, x_label, y_label)
                .legend_above()
                .show(ui, move |p| {
                    p.set_plot_bounds_x(x0..=x1);
                    let pad = 0.05 * s;
                    crate::plots::bounds_y(p, -s - pad..=s + pad);
                    p.hline(HLine::new("", 0.0).color(faint).width(1.0));
                    for l in lines() {
                        p.line(l);
                    }
                });
        }
        let rel = |err: &[f64], reference: &[f64]| {
            let r = rms(reference.iter().copied());
            if r <= 0.0 || r < 1e-12 * peak(reference.iter().copied()).max(1.0) {
                "–".to_string()
            } else {
                format!("{}%", sig(100.0 * rms(err.iter().copied()) / r))
            }
        };
        let ferrs: Vec<Vec<f64>> = (0..3)
            .map(|k| forces[k].iter().zip(&true_f).map(|(a, b)| a - b).collect())
            .collect();
        let parts: Vec<String> = (0..3)
            .filter(|&k| has[k])
            .map(|k| {
                let name = recovery_name(RECOVERIES[k]);
                let name = name.split(" (").next().unwrap_or(name).to_lowercase();
                format!(
                    "{name} <b>{}</b> / <b>{}</b>",
                    rel(&errs[k], &true_x),
                    rel(&ferrs[k], &true_f)
                )
            })
            .collect();
        let b = &rec.boundary;
        let (mut xb_err, mut xb_true) = (Vec::new(), Vec::new());
        for (s, r) in samples.iter().zip(&recs) {
            let coupled = r[0].as_ref().expect("the coupled solve always recovers");
            for &j in b {
                xb_err.push(coupled[j] - s.0[j]);
                xb_true.push(s.0[j]);
            }
        }
        let xb_rel = rms(xb_err.iter().copied()) / rms(xb_true.iter().copied()).max(1e-300);
        let missing = if has[1] {
            ""
        } else {
            " (no boundary-only recovery: K<sub>ii</sub> is singular)"
        };
        let note = format!(
            "RMS error over the last {} s, of x{} / of the force in k{}: {}{missing}. Boundary motion x<sub>b</sub> \
             from the coupled solve: {}% (largest |error| {}): the only error left in the enhanced recovery.   t = \
             {:.2} s",
            sig(self.drive.window.min(end - t[0])),
            d + 1,
            e + 1,
            parts.join(", "),
            sig(100.0 * xb_rel),
            meters(peak(xb_err.iter().copied())),
            sim.run.t
        );
        rich::label(ui, &note, true);
    }
}

impl Default for TimeRun {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for RecoveryRun {
    fn default() -> Self {
        Self::new()
    }
}
