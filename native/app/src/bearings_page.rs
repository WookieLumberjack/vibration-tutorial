//! Bearings, ported (#689 item 14, port step 3): the Jeffcott rotor run live in plain journal bearings or in active
//! magnetic bearings, journal A watched in its bearing, as `gui/bearings.py` is. The run is
//! `vib_models::live_bearing`'s; what each panel shows is `vib_models::bearings`'s (golden-checked against the
//! Python); this binds the controls to the state (`BearingsTrial`) and draws.
//!
//! Left: the rotor (the bearings, the speed it heads for, the part picked and its boxes), then the Things to try
//! (`native/data/bearings_page.json`, the Python's). Center: journal A in its bearing, the clearance magnified (press
//! the journal and drag to push it), the film's pressure round it or the magnets' currents, beside the journal cut
//! free; the run's speed and clock; the journal's place against time, each change marked; and what it's doing now.
//! Right: Fluid film (the locus, a point per held speed, the theory's curve asked for, and the film's eight
//! coefficients now), Magnetic (the dynamic stiffness, a spring and a damper per shaking frequency, the theory asked
//! for) and Theory, which points to the notes. A magnet's journal landing on its backup bearing stops the run; Start
//! runs it again from rest, the points kept.
//!
//! Working on it: `tests/bearings_page.rs` runs it headless (a held speed's locus point, a box changed as it runs, a
//! push by hand, the shaker's point, a landing, another rotor, a practice setup, every control named).

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::time::Instant;

use eframe::egui::{self, Color32, Pos2, Sense, Stroke, pos2, vec2};
use egui_plot::{HLine, VLine};
use faer::c64;
use serde_json::Value;
use vib_models::bearings::{self, BodyView, FilmView};
use vib_models::bearings_trials::{BearingsTrial, PLAYBACK, REAL_TIME, SHAKE, TAB_FILM, TAB_MAGNET};
use vib_models::free_body::ArrowScale;
use vib_models::live_bearing::LiveBearing;
use vib_models::plot::Curve;
use vib_models::rotor_modes::{JOURNAL, MAGNETIC};
use vib_models::rotor_system::RotorSystem;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dashed, dots, line, still};
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/bearings_page.json");
/// The rotors the page offers, in its order (`bearings_trials.PRESETS`).
pub const PRESETS: [&str; 2] = [JOURNAL, MAGNETIC];
pub const TABS: [&str; 3] = ["Fluid film", "Magnetic", "Theory"];
pub const STRIP_SECONDS: f64 = 5.0;
const STEP: f64 = 0.02; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.1; // s between rewrites of the readout, the coefficients and the free body's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const SPEED_RANGE: (f64, f64) = (0.0, 20000.0);
const SHAKE_RANGE: (f64, f64) = (1.0, 2000.0);
const PRESET_WIDTH: f32 = 170.0; // px: the bearings' box

// The body's geometry, in clearances (`gui/bearing_view.py`'s)
const JOURNAL_R: f64 = 2.0; // the journal's radius
const BORE: f64 = JOURNAL_R + 1.0;
const PRESSURE_ROOM: f64 = 1.2; // how far out the largest pressure reaches
const MAGNET_IN: f64 = BORE + 0.25;
const MAGNET_OUT: f64 = BORE + 1.25;
const MAGNET_HALF: f64 = 0.55;
const REACH: f64 = MAGNET_OUT + 0.2;
const BODY_TIP: &str = "<p>Journal A in its bearing, seen end on along the shaft, the shaft turning counterclockwise. \
The gap is magnified: the journal touches the bore when its center is a whole clearance off. <b>Press the journal and \
drag</b> to push it, and let go.</p><p>Round an oil film, its pressure at the bearing's middle, pushing the journal \
where it's high: highest just past the narrowest gap, none where the oil would be pulled apart. Round a magnetic \
bearing, its four magnets, each filled as far as its coil carries of twice the bias current.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `BearingsTrial`; no trial sets a whole rotor).
pub fn trial(v: &Value) -> BearingsTrial {
    let o = |k: &str| v[k].as_f64();
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    let d = BearingsTrial::default();
    BearingsTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        preset: v["preset"].as_str().unwrap_or(JOURNAL).into(),
        length: o("length"),
        diameter: o("diameter"),
        position: o("position"),
        disc_mass: o("disc_mass"),
        internal_damping: o("internal_damping"),
        kx: o("kx"),
        ky: o("ky"),
        cx: o("cx"),
        target_rpm: o("target_rpm"),
        top_rpm: o("top_rpm"),
        rotor: None,
        bearing_length: o("bearing_length"),
        bearing_diameter: o("bearing_diameter"),
        clearance: o("clearance"),
        viscosity: o("viscosity"),
        kp: o("kp"),
        ki: o("ki"),
        kd: o("kd"),
        bias: o("bias"),
        amplifier_hz: o("amplifier_hz"),
        element: u("element", d.element),
        tab: u("tab", d.tab),
        theory: v["theory"].as_bool().unwrap_or(false),
        shaking: v["shaking"].as_bool().unwrap_or(false),
        shake_hz: o("shake_hz").unwrap_or(d.shake_hz),
        playback: u("playback", REAL_TIME),
        ramp: o("ramp").unwrap_or(d.ramp),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// "n points landed. ", or nothing for none.
fn landed(n: usize) -> String {
    match n {
        0 => String::new(),
        1 => "1 point landed. ".into(),
        n => format!("{n} points landed. "),
    }
}

/// What dragging the journal did this frame.
pub enum BodyDid {
    Pushed(f64, f64), // the drag from where it was pressed, in clearances
    LetGo,
}

pub struct BearingsPage {
    pub live: LiveBearing,
    pub system: RotorSystem,  // the rotor as changed
    loaded: BearingsTrial,    // the setup the rotor came from (its fields the boxes don't show)
    pub state: BearingsTrial, // the controls' values over it: what Defaults and a practice spec read
    opening: BearingsTrial,
    pub trials: Vec<BearingsTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    arrows: ArrowScale,
    sizes: Vec<String>, // the free-body diagram's sizes as last written
    sizes_at: f64,
    readout: String,
    film_now: Option<FilmView>, // the film's coefficients and note, as last written
    text_at: f64,
    handled_at: Option<f64>,
    grip: Option<(f64, f64)>, // where the journal was pressed, in clearances, while it's held
    here: (f64, f64),         // the journal's center, as drawn
    pub scrub: Option<f64>,
    budget: Budget,
    pub error: Option<String>,
}

impl BearingsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/bearings_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<BearingsTrial> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let tips = data["tips"]
            .as_object()
            .expect("tips")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect();
        let first = trials[0].clone();
        let system = first.system();
        let mut live = LiveBearing::new(system.clone(), 0.0).expect("the first trial's rotor");
        live.live.trip = Some(vib_models::bearings_trials::TRIP);
        let mut page = Self {
            live,
            system,
            loaded: first.clone(),
            state: first.clone(),
            opening: first.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            arrows: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            readout: String::new(),
            film_now: None,
            text_at: f64::NEG_INFINITY,
            handled_at: None,
            grip: None,
            here: (0.0, 0.0),
            scrub: None,
            budget: Budget::default(),
            error: None,
        };
        page.apply(&first);
        page.opening = BearingsTrial {
            name: String::new(),
            note: String::new(),
            ..first
        };
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    fn report<T>(&mut self, r: vib_models::Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.error = Some(e.to_string());
                None
            }
        }
    }

    /// A setup: the rotor as `t` says, from rest (not started).
    fn apply(&mut self, t: &BearingsTrial) {
        self.loaded = t.clone();
        self.state = BearingsTrial {
            name: String::new(),
            note: String::new(),
            rotor: None,
            target_rpm: Some(t.running_rpm()),
            ..t.clone()
        };
        self.system = t.system();
        self.handled_at = None;
        self.start();
    }

    /// A trial: set up and running.
    pub fn apply_trial(&mut self, t: &BearingsTrial) {
        self.apply(t);
        self.running = true;
    }

    /// From rest, as the controls say (running if it was, held there if not): its scales start again.
    fn start(&mut self) {
        self.live.live.set_ramp(self.state.ramp);
        let r = self.live.start(self.system.clone(), 0.0);
        self.report(r);
        self.live.set_speed(self.state.running_rpm());
        self.shake();
        self.arrows.reset();
        self.scrub = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.write_texts();
    }

    /// From rest again, the points kept.
    fn restart(&mut self) {
        let (loci, stiffness) = (self.live.watch.loci.clone(), self.live.watch.stiffness.clone());
        self.start();
        self.live.watch.loci.splice(0..0, loci);
        self.live.watch.stiffness.splice(0..0, stiffness);
    }

    fn shake(&mut self) {
        let amplitude = if self.state.shaking { SHAKE } else { 0.0 };
        self.live.shake(c64::new(amplitude, 0.0), self.state.shake_hz);
    }

    /// The page's state: the controls over the loaded setup, the rotor as changed if it has been.
    pub fn practice(&self) -> BearingsTrial {
        let state = BearingsTrial {
            rotor: None,
            ..self.state.clone()
        };
        let own = state.system();
        BearingsTrial {
            rotor: (self.system != own).then(|| self.system.clone()),
            ..state
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// A change as it runs: the motion carries on.
    pub fn set_system(&mut self, system: RotorSystem) {
        if system == self.system {
            return;
        }
        self.system = system.clone();
        let r = self.live.set_system(system);
        self.report(r);
    }

    /// Another rotor: as it comes, from rest, the page's views kept and the tab turned to its bearings'.
    fn change_preset(&mut self) {
        let fresh = BearingsTrial {
            preset: self.state.preset.clone(),
            ..BearingsTrial::default()
        };
        let system = fresh.system();
        let s = &self.state;
        let tab = if s.tab != TAB_FILM && s.tab != TAB_MAGNET {
            s.tab
        } else if system.bearing_a.magnet.is_some() {
            TAB_MAGNET
        } else {
            TAB_FILM
        };
        self.loaded = BearingsTrial {
            theory: s.theory,
            shaking: s.shaking,
            shake_hz: s.shake_hz,
            element: s.element,
            tab,
            playback: s.playback,
            ..fresh.clone()
        };
        self.state = BearingsTrial {
            target_rpm: Some(fresh.running_rpm()),
            ..self.loaded.clone()
        };
        self.system = system;
        self.start();
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices; a grip
    /// held or a trip stops it there.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 && self.grip.is_none() && !self.live.live.tripped {
            let slice = (end - self.live.t()).min(STEP) + 1e-12;
            let before = self.live.t();
            let r = self.live.advance(slice);
            if self.report(r).is_none() || self.live.t() <= before {
                break; // the rotor steps on its own grid: what's left is under one of its steps
            }
        }
        self.after_run(true);
    }

    /// After a stretch of run: a trip stops it, as a machine's protection would; the reader may have played; the
    /// texts follow.
    fn after_run(&mut self, now: bool) {
        if self.live.live.tripped && self.running {
            self.running = false;
            self.scrub = Some(self.live.t());
        }
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
        if now || self.live.t() - self.text_at >= TEXT_EVERY || self.live.t() < self.text_at {
            self.write_texts();
        }
    }

    fn write_texts(&mut self) {
        self.readout = bearings::readout(&self.live);
        self.film_now = Some(bearings::fluid_film(&self.live, false));
        self.text_at = self.live.t();
    }

    pub fn clear_points(&mut self) {
        self.live.clear_points();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "energy.potential",
            "energy.dissipated",
            "energy.friction",
            "energy.added",
        ]
        .iter()
        .filter_map(|r| Some((r.to_string(), color(theme.role(r)?)?)))
        .collect();
        move |name: &str| {
            roles
                .get(name)
                .copied()
                .unwrap_or(if dark { Color32::LIGHT_GRAY } else { Color32::DARK_GRAY })
        }
    }

    // ------------------------------------------------------------- the left: the controls

    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let r = ui.add(
            egui::DragValue::new(value)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        // named as the Python's box is, its label without the colon
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.strong("Rotor");
        let mut preset_changed = false;
        let mut speed_changed = false;
        let mut edit: Option<(usize, f64)> = None;
        let boxes = bearings::element_boxes(&self.system, self.state.element);
        let (preset_tip, speed_tip, element_tip) = (self.tip("preset"), self.tip("speed"), self.tip("element"));
        egui::Grid::new("rotor").num_columns(2).show(ui, |ui| {
            let l = ui.label("Bearings:");
            let before = self.state.preset.clone();
            let r = ui
                .scope(|ui| {
                    ui.set_max_width(PRESET_WIDTH);
                    egui::ComboBox::from_id_salt("preset")
                        .selected_text(self.state.preset.as_str())
                        .width(PRESET_WIDTH)
                        .truncate()
                        .show_ui(ui, |ui| {
                            for p in PRESETS {
                                ui.selectable_value(&mut self.state.preset, p.to_string(), p);
                            }
                        })
                        .response
                })
                .inner
                .labelled_by(l.id);
            rich::tip(r, &preset_tip);
            preset_changed = self.state.preset != before;
            ui.end_row();
            let mut rpm = self.state.running_rpm();
            if Self::number(ui, "Speed:", &mut rpm, SPEED_RANGE, 0, " rpm", &speed_tip) {
                self.state.target_rpm = Some(rpm.round());
                speed_changed = true;
            }
            let l = ui.label("Picked:");
            let r = egui::ComboBox::from_id_salt("element")
                .selected_text(bearings::ELEMENTS[self.state.element.min(1)])
                .show_ui(ui, |ui| {
                    for (i, n) in bearings::ELEMENTS.iter().enumerate() {
                        ui.selectable_value(&mut self.state.element, i, *n);
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &element_tip);
            ui.end_row();
            for (i, b) in boxes.iter().enumerate() {
                let mut v = b.value;
                if Self::number(ui, b.label, &mut v, (b.low, b.high), b.decimals, b.unit, b.tip) {
                    let d = 10f64.powi(b.decimals as i32);
                    edit = Some((i, (v * d).round() / d));
                }
            }
        });
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
        }
        if preset_changed {
            self.handled();
            self.change_preset();
        } else if speed_changed {
            self.handled();
            self.live.set_speed(self.state.running_rpm());
        }
        if let Some((which, value)) = edit {
            self.handled();
            let s = bearings::edited(&self.system, self.state.element, which, value);
            self.set_system(s);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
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
                Run::StartPlacing(..) => self.running = false,
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let scrubbed = self.scrub.filter(|t| *t < live.t() - 1e-9);
        let body = bearings::body(live, scrubbed);
        let phase = bearings::phase(live, scrubbed);
        let bias = self.system.bearing_a.magnet.map_or(0.0, |m| m.bias);
        let fb = bearings::free_body(live, Some(&mut self.arrows), scrubbed);
        let t = scrubbed.unwrap_or(live.t());
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || self.sizes.len() != plane_body::rows(&fb).len()
            || t < self.sizes_at
        {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        let height = (ui.available_height() * 0.5).clamp(220.0, 420.0);
        let width = ui.available_width();
        let forces_tip = self.tip("forces");
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.body_view(ui, height, &body, phase, bias, paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    plane_free_body(
                        ui,
                        height,
                        &fb,
                        &self.sizes,
                        "The forces on journal A",
                        &forces_tip,
                        paint,
                    )
                });
                did
            })
            .inner;
        for d in did {
            match d {
                BodyDid::Pushed(dx, dy) => self.push(dx, dy),
                BodyDid::LetGo => self.let_go(),
            }
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("playback")
                .selected_text(speed_text(PLAYBACK[self.state.playback]))
                .show_ui(ui, |ui| {
                    for (i, s) in PLAYBACK.iter().enumerate() {
                        ui.selectable_value(&mut self.state.playback, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t(), 4)),
                None => format!("t = {} s", number(self.live.t(), 4)),
            };
            ui.label(clock);
        });
        self.strip(ui, paint, scrubbed);
        rich::label(ui, &self.readout.clone(), false);
    }

    /// Push journal A by a drag of `dx + i dy` clearances.
    pub fn push(&mut self, dx: f64, dy: f64) {
        self.scrub = None;
        self.handled();
        let force = bearings::hand_force(&self.system, c64::new(dx, dy));
        self.live.hand(force);
    }

    pub fn let_go(&mut self) {
        self.live.hand(c64::new(0.0, 0.0));
    }

    /// Whether the journal is held by the reader's grip.
    pub fn held(&self) -> bool {
        self.grip.is_some()
    }

    /// Journal A in its bearing (`gui/bearing_view.py`): the bore and the clearance the journal's center can reach,
    /// the journal with its tick and recent path, the film's pressure round the bore or the four magnets' currents.
    fn body_view(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        b: &BodyView,
        phase: f64,
        bias: f64,
        paint: &dyn Fn(&str) -> Color32,
    ) -> Vec<BodyDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "Journal A in its bearing"));
        let per = (rect.width().min(rect.height()) as f64 / (2.0 * REACH)).max(1.0);
        let c = rect.center();
        let to_screen = |x: f64, y: f64| pos2(c.x + (x * per) as f32, c.y - (y * per) as f32);
        let from_screen = |p: Pos2| (((p.x - c.x) as f64) / per, ((c.y - p.y) as f64) / per);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, paint("background"));
        let ring = |r: f64, x: f64, y: f64, n: usize| -> Vec<Pos2> {
            (0..=n)
                .map(|k| {
                    let a = TAU * k as f64 / n as f64;
                    to_screen(x + r * a.cos(), y + r * a.sin())
                })
                .collect()
        };
        let force = paint("force");
        if b.film {
            let n = b.theta.len();
            if n > 1 {
                let out: Vec<f64> = b
                    .pressure
                    .iter()
                    .map(|p| BORE + if b.peak > 0.0 { PRESSURE_ROOM * p / b.peak } else { 0.0 })
                    .collect();
                let at = |k: usize, r: f64| to_screen(r * b.theta[k % n].cos(), r * b.theta[k % n].sin());
                let mut mesh = egui::Mesh::default();
                let fill = force.gamma_multiply(0.35);
                for k in 0..=n {
                    mesh.colored_vertex(at(k, BORE), fill);
                    mesh.colored_vertex(at(k, out[k % n]), fill);
                }
                for k in 0..n as u32 {
                    let i = 2 * k;
                    mesh.add_triangle(i, i + 1, i + 2);
                    mesh.add_triangle(i + 1, i + 3, i + 2);
                }
                painter.add(egui::Shape::mesh(mesh));
                let outer: Vec<Pos2> = (0..=n).map(|k| at(k, out[k % n])).collect();
                painter.add(egui::Shape::line(outer, Stroke::new(1.5, force)));
            }
        } else {
            let strong = Stroke::new(1.5, paint("strong"));
            let level = force.gamma_multiply(0.6);
            for (k, current) in b.currents.iter().enumerate() {
                let share = if bias > 0.0 { current / (2.0 * bias) } else { 0.0 };
                let magnet = |share: f64| {
                    let depth = (MAGNET_OUT - MAGNET_IN) * share.clamp(0.0, 1.0);
                    let (a, e, h) = (MAGNET_IN, MAGNET_IN + depth, MAGNET_HALF);
                    let (x0, y0, x1, y1) = match k {
                        0 => (a, -h, e, h),
                        1 => (-e, -h, -a, h),
                        2 => (-h, a, h, e),
                        _ => (-h, -e, h, -a),
                    };
                    egui::Rect::from_two_pos(to_screen(x0, y0), to_screen(x1, y1))
                };
                painter.rect_filled(magnet(share), 0.0, level);
                painter.rect_stroke(magnet(1.0), 0.0, strong, egui::StrokeKind::Middle);
            }
        }
        painter.add(egui::Shape::line(
            ring(BORE, 0.0, 0.0, 120),
            Stroke::new(2.0, paint("strong")),
        ));
        painter.extend(egui::Shape::dotted_line(
            &ring(1.0, 0.0, 0.0, 120),
            paint("faint"),
            3.0,
            0.6,
        ));
        let trail: Vec<Pos2> = b
            .trail_x
            .iter()
            .zip(&b.trail_y)
            .map(|(x, y)| to_screen(*x, *y))
            .collect();
        if trail.len() > 1 {
            painter.add(egui::Shape::line(trail, Stroke::new(1.5, paint("mass.1"))));
        }
        let mass = paint("mass.0");
        painter.add(egui::Shape::line(ring(JOURNAL_R, b.x, b.y, 72), Stroke::new(2.0, mass)));
        let tip_end = to_screen(b.x + JOURNAL_R * phase.cos(), b.y + JOURNAL_R * phase.sin());
        painter.line_segment([to_screen(b.x, b.y), tip_end], Stroke::new(2.0, mass));
        painter.circle_filled(to_screen(b.x, b.y), 3.5, mass);
        self.here = (b.x, b.y);

        let mut did = Vec::new();
        if response.drag_started()
            && let Some(p) = response.interact_pointer_pos()
        {
            let (x, y) = from_screen(p);
            if (x - self.here.0).hypot(y - self.here.1) <= JOURNAL_R {
                self.grip = Some((x, y));
            }
        }
        if let Some((gx, gy)) = self.grip {
            if response.dragged()
                && let Some(p) = response.interact_pointer_pos()
            {
                let (x, y) = from_screen(p);
                did.push(BodyDid::Pushed(x - gx, y - gy));
            }
            if response.drag_stopped() || !response.dragged() {
                self.grip = None;
                did.push(BodyDid::LetGo);
            }
        }
        rich::tip(response, BODY_TIP);
        did
    }

    fn strip(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let sv = bearings::strip(live, STRIP_SECONDS);
        let end = sv.t.last().copied().unwrap_or(0.0).max(STRIP_SECONDS);
        let marks: Vec<f64> = live
            .live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let lin = (false, false);
        let x = Curve::new(sv.t.clone(), sv.x);
        let y = Curve::new(sv.t, sv.y);
        let h = (ui.available_height() - 40.0).clamp(110.0, 320.0);
        let scrub_at = scrubbed.or(self.scrub);
        let response = still(ui, "journal", h, "Time (s)", "Journal A (µm)")
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x((end - STRIP_SECONDS)..=end);
                p.line(line("x", &x, paint("mass.0"), 1.5, lin));
                p.line(line("y", &y, paint("mass.1"), 1.5, lin));
                for m in &marks {
                    p.vline(
                        VLine::new("change", *m)
                            .color(paint("faint"))
                            .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("strip_plot"));
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = live.live.record.t.first()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), live.t()));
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
            TAB_FILM => self.film_tab(ui, paint),
            TAB_MAGNET => self.magnet_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p><p>They are the Python app's, exported as HTML (<i>scripts/export_notes.py</i>).</p>",
                    false,
                );
            }
        }
    }

    fn film_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (theory_tip, clear_tip) = (self.tip("theory"), self.tip("clear"));
        ui.horizontal_wrapped(|ui| {
            rich::tip(ui.checkbox(&mut self.state.theory, "Show the theory"), &theory_tip);
            if rich::tip(ui.button("Clear points"), &clear_tip).clicked() {
                self.clear_points();
            }
        });
        let fv = bearings::fluid_film(&self.live, self.state.theory);
        let lin = (false, false);
        let split = |stale: bool| {
            let pick = |v: &[f64]| -> Vec<f64> {
                v.iter()
                    .zip(&fv.stale)
                    .filter(|(_, s)| **s == stale)
                    .map(|(x, _)| *x)
                    .collect()
            };
            Curve::new(pick(&fv.x), pick(&fv.y))
        };
        let (old, new) = (split(true), split(false));
        let circle = Curve::new(
            (0..=120).map(|k| (TAU * k as f64 / 120.0).cos()).collect(),
            (0..=120).map(|k| (TAU * k as f64 / 120.0).sin()).collect(),
        );
        let theory = Curve::new(fv.theory_x.clone(), fv.theory_y.clone());
        let now = Curve::new(vec![fv.now.0], vec![fv.now.1]);
        let h = (ui.available_height() - 150.0).clamp(240.0, 420.0);
        let response = still(ui, "locus", h, "Sideways (clearances)", "Up (clearances)")
            .x_unprefixed()
            .y_unprefixed()
            .with(|p| p.data_aspect(1.0))
            .show(ui, |p| {
                p.set_plot_bounds_x(-1.07..=1.07);
                p.set_plot_bounds_y(-1.07..=1.07);
                p.line(line("", &circle, paint("strong"), 1.5, lin));
                if !theory.x.is_empty() {
                    p.line(dashed("", &theory, paint("mass.1"), 1.5, lin));
                }
                p.points(dots("", &old, paint("muted"), 4.5, true, lin));
                p.points(dots("", &new, paint("mass.0"), 4.5, true, lin));
                p.points(dots("", &now, paint("force"), 4.5, false, lin));
            });
        rich::tip(response.response, &self.tip("locus_plot"));
        let now = match (&self.film_now, self.running) {
            (Some(kept), true) => kept.clone(),
            _ => fv.clone(),
        };
        coefficients(ui, &now);
        let note = now.note;
        let text = if note.is_empty() {
            "Hold a speed a second: the journal's place lands here.".to_string()
        } else {
            note
        };
        rich::label(ui, &format!("{}{text}", landed(fv.rpm.len())), false);
    }

    fn magnet_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (shaking_tip, hz_tip, theory_tip) = (self.tip("shaking"), self.tip("shake_hz"), self.tip("theory"));
        let (was_shaking, was_hz) = (self.state.shaking, self.state.shake_hz);
        ui.horizontal_wrapped(|ui| {
            rich::tip(ui.checkbox(&mut self.state.shaking, "Shake journal A"), &shaking_tip);
            let r = ui.add(
                egui::DragValue::new(&mut self.state.shake_hz)
                    .range(SHAKE_RANGE.0..=SHAKE_RANGE.1)
                    .speed(1.0)
                    .max_decimals(0)
                    .custom_formatter(|v, _| box_text(v, 0))
                    .custom_parser(box_number)
                    .suffix(" Hz"),
            );
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Shaking frequency"));
            rich::tip(r, &hz_tip);
            rich::tip(ui.checkbox(&mut self.state.theory, "Show the theory"), &theory_tip);
        });
        self.state.shake_hz = self.state.shake_hz.round();
        if self.state.shaking != was_shaking || self.state.shake_hz != was_hz {
            self.handled();
            self.shake();
        }
        let mv = bearings::magnetic(&self.live, self.state.theory);
        let lx = (true, false);
        let split = |values: &[f64], stale: bool| {
            let pick = |v: &[f64]| -> Vec<f64> {
                v.iter()
                    .zip(&mv.stale)
                    .filter(|(_, s)| **s == stale)
                    .map(|(x, _)| *x)
                    .collect()
            };
            Curve::new(pick(&mv.hz), pick(values))
        };
        let (lo, hi) = (bearings::SHAKE_HZ.0.log10(), bearings::SHAKE_HZ.1.log10());
        let pad = 0.02 * (hi - lo);
        let h = ((ui.available_height() - 90.0) * 0.5).clamp(140.0, 300.0);
        let tip = self.tip("stiffness_plot");
        let k = still(ui, "spring", h, "Frequency (Hz)", "Spring k (N/m)")
            .logs(true, false)
            .show(ui, |p| {
                p.set_plot_bounds_x((lo - pad)..=(hi + pad));
                if !mv.theory_hz.is_empty() {
                    let c = Curve::new(mv.theory_hz.clone(), mv.theory_k.clone());
                    p.line(dashed("", &c, paint("mass.1"), 1.5, lx));
                }
                p.points(dots("", &split(&mv.k, true), paint("muted"), 4.5, true, lx));
                p.points(dots("", &split(&mv.k, false), paint("mass.0"), 4.5, true, lx));
            });
        rich::tip(k.response, &tip);
        // the damper's scale: its points and the theory where it damps (below the band the integral's negative
        // damping runs off far below them)
        let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let top = [max(&mv.c), max(&mv.theory_c), 1.0].into_iter().fold(0.0, f64::max);
        let low = [min(&mv.c), -0.5 * top].into_iter().fold(f64::INFINITY, f64::min);
        let (y0, y1) = (low.max(-2.0 * top), 1.15 * top);
        let ypad = 0.02 * (y1 - y0);
        let c = still(ui, "damper", h, "Frequency (Hz)", "Damper c (N·s/m)")
            .logs(true, false)
            .show(ui, |p| {
                p.set_plot_bounds_x((lo - pad)..=(hi + pad));
                p.set_plot_bounds_y((y0 - ypad)..=(y1 + ypad));
                p.hline(HLine::new("", 0.0).color(paint("muted")).width(1.0));
                for at in [mv.band.0, mv.band.1] {
                    if at.is_finite() && at > 0.0 {
                        p.vline(
                            VLine::new("", at.log10())
                                .color(paint("force"))
                                .width(1.0)
                                .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                        );
                    }
                }
                if !mv.theory_hz.is_empty() {
                    let c = Curve::new(mv.theory_hz.clone(), mv.theory_c.clone());
                    p.line(dashed("", &c, paint("mass.1"), 1.5, lx));
                }
                p.points(dots("", &split(&mv.c, true), paint("muted"), 4.5, true, lx));
                p.points(dots("", &split(&mv.c, false), paint("mass.0"), 4.5, true, lx));
            });
        rich::tip(c.response, &tip);
        let n = mv.hz.len();
        let lead = if n > 0 {
            landed(n)
        } else {
            "Shake journal A: half a second later its point lands. ".into()
        };
        rich::label(ui, &format!("{lead}{}", mv.note), true);
    }
}

/// The film's eight coefficients now, as `bearings::coefficients`' table: a row each of k and c, x then y (none for
/// a rotor not on oil).
fn coefficients(ui: &mut egui::Ui, v: &FilmView) {
    if v.k.iter().flatten().all(|x| *x == 0.0) {
        return;
    }
    egui::Grid::new("coefficients")
        .num_columns(4)
        .spacing(vec2(8.0, 0.0))
        .show(ui, |ui| {
            for (name, m, unit, scale) in [("k", v.k, "kN/m", 1e-3), ("c", v.c, "N·s/m", 1.0)] {
                for (row, a) in m.iter().zip(["x", "y"]) {
                    rich::label(ui, &format!("{name}<sub>{a}x</sub>, {name}<sub>{a}y</sub>"), false);
                    for value in row {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(number(scale * value, 3));
                        });
                    }
                    ui.label(unit);
                    ui.end_row();
                }
            }
        });
}

impl Default for BearingsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for BearingsPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        if on && self.live.live.tripped {
            // tripped or landed: Start runs it again from rest, the points kept
            self.restart();
        }
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        // from rest again, held there until started; the points kept
        self.running = false;
        self.restart();
    }

    fn started(&self) -> bool {
        self.live.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let setup = self.opening.clone(); // the tab too, as the Python's load_setup sets it
        self.error = None;
        self.apply(&setup);
        self.running = false;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The journal pushed aside by a hand, held while P is down.
    fn pluck_hold(&mut self) {
        self.push(0.2, 0.0);
        self.running = true; // a push shows only while it runs
    }

    fn pluck_release(&mut self) {
        self.let_go();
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

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<BearingsTrial>()
            .expect("the Bearings page's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t(), PLAYBACK[self.state.playback]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&PLAYBACK, speed) else {
            return false;
        };
        self.state.playback = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        if self.grip.is_some() {
            self.scrub = None;
        }
        let wanted = dt * PLAYBACK[self.state.playback];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t());
        let r = crate::timing::stepping(|| self.live.advance(duration));
        self.report(r);
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_run(false);
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        egui::Panel::left("bearings controls")
            .resizable(true)
            .default_size(255.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("bearings tabs")
            .resizable(true)
            .default_size(420.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
