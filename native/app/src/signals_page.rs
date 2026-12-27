//! Signals & spectra, ported (#689 item 14, port step 3) from `gui/signals.py` and `gui/signals_view.py`: a body
//! shaken or struck, an accelerometer on it, sampled and analyzed live.
//!
//! The body is a mass on its spring and damper with an accelerometer on it, stepped as it runs
//! (`vib_models::live_signals::LiveSignals`). A shaker drives it (two tones, a chirp, a random force) and a hammer
//! strikes it (click the mass, *Hit*, or at each block's start); m, k and c change as it runs, on the body's grips and
//! in the boxes. Both channels are sampled as it runs, and the analyzer builds the spectrum by hand: the samples fall
//! as dots on the block filling now, the window drawn over it; when it's full it joins the average, read against the
//! truth (each tone's true value, a random force's or a triggered blow's true spectrum through the body, the noise's
//! expected level). Left: the body, the force, the analyzer, then the Things to try (`native/data/signals_page.json`,
//! the Python's). Center: the body (`drawn::BodyView` with its accelerometer, a press striking it) and the forces on
//! it, the run's speed and clock, the block filling, the readout and the spectrum. Right: the Windows compared, the
//! Spectrogram (filling as each block lands), the Transducers (the accelerometer's band, its mass on the body) and
//! Theory, which points to the notes.
//!
//! What the page shows is `vib_models::signals_views`' (golden-checked against the Python); this binds the controls to
//! the state (`SignalsState`) and draws. The run's noise is the port's own generator, not NumPy's: a noisy trial reads
//! the same as the Python's only on average.
//!
//! Working on it: `tests/signals_page.rs` (every control named, blocks joining the average, a strike, the grips, a
//! live change, aliasing and the filter, the spectrogram, predictions after play, Defaults, a practice setup).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, Stroke};
use egui_plot::{LineStyle, MarkerShape, PlotImage, PlotPoint, PlotPoints, Polygon, VLine};
use serde_json::Value;
use vib_models::free_body::{ArrowScale, FreeBody};
use vib_models::live_signals::{CHANNELS, Channel, DRIVES, Drive, LiveSignals};
use vib_models::plot::Curve;
use vib_models::signals::{WINDOWS, Window};
use vib_models::signals_views::{
    self as view, BLOCKS, SCALES, SPAN, Scale, SignalsState, Start, TAB_SENSORS, TAB_SPECTROGRAM, TAB_WINDOWS,
};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::drawn::{Accelerometer, BodyView, Did, Paint, free_body_named};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, SteadyRange, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::{SPEEDS, grip, speed_text};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/signals_page.json");
pub const TABS: [&str; 4] = ["Windows", "Spectrogram", "Transducers", "Theory"];
const STEP: f64 = 0.5; // s: a test's step's slice (the Python page's STEP)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const BLOW_SHOWN: f64 = 0.12; // s (on screen, at the run's speed) the hammer's arrow shows after a blow
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const SPEED: usize = 3; // 1×
const BODY_NAME: &str = "The body on its spring and damper, an accelerometer on it";
const FORCES_NAME: &str = "The forces on the body";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the body and the analyzer, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// What a control belongs to: the body, the force, the analyzer (each changes the run), or the view alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    Body,
    Force,
    Analyzer,
    View,
}

/// A trial from the exported JSON (`core/plain.py`'s form of `SignalsState`): its state, name and note.
pub fn trial(v: &Value) -> (SignalsState, String, String) {
    let n = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("{k}"));
    let u = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("{k}")) as usize;
    let b = |k: &str| v[k].as_bool().unwrap_or_else(|| panic!("{k}"));
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    let t = SignalsState {
        mass: n("mass"),
        stiffness: n("stiffness"),
        damping: n("damping"),
        sensor_mass: n("sensor_mass"),
        sensor_hz: n("sensor_hz"),
        sensor_zeta: n("sensor_zeta"),
        drive: match v["drive"].as_str() {
            Some("NONE") => Drive::None,
            Some("TONES") => Drive::Tones,
            Some("CHIRP") => Drive::Chirp,
            Some("NOISE") => Drive::Noise,
            d => panic!("a drive {d:?}"),
        },
        f1: n("f1"),
        force1: n("force1"),
        f2: n("f2"),
        force2: n("force2"),
        sweep: n("sweep"),
        random: n("random"),
        hammer: n("hammer"),
        tip: n("tip"),
        auto_hit: b("auto_hit"),
        fs: n("fs"),
        filtered: b("filtered"),
        noise: n("noise"),
        block: u("block"),
        window: match v["window"].as_str() {
            Some("RECTANGULAR") => Window::Rectangular,
            Some("HANN") => Window::Hann,
            Some("FLAT_TOP") => Window::FlatTop,
            w => panic!("a window {w:?}"),
        },
        overlap: n("overlap"),
        averages: u("averages"),
        channel: match v["channel"].as_str() {
            Some("ACCELERATION") => Channel::Acceleration,
            Some("FORCE") => Channel::Force,
            c => panic!("a channel {c:?}"),
        },
        scale: match v["scale"].as_str() {
            Some("AMPLITUDE") => Scale::Amplitude,
            Some("PSD") => Scale::Psd,
            s => panic!("a scale {s:?}"),
        },
        zoom: b("zoom"),
        tab: u("tab"),
        start: match v["start"].as_str() {
            None => None,
            Some("SETTLED") => Some(Start::Settled),
            Some("RUN") => Some(Start::Run),
            s => panic!("a start {s:?}"),
        },
    };
    (t, s("name"), s("note"))
}

/// The spectrogram's picture as last made: what it was made from (the last block's time, how many, the theme).
struct Picture {
    key: (u64, usize, String),
    texture: egui::TextureHandle,
}

pub struct SignalsPage {
    pub live: LiveSignals,
    pub state: SignalsState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<SignalsState>,
    pub names: Vec<String>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub speed: usize,
    pub body: BodyView,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    time_y: SteadyRange,
    budget: Budget,
    picture: Option<Picture>,
}

impl SignalsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/signals_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let parsed: Vec<(SignalsState, String, String)> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            parsed.iter().map(|t| t.1.clone()).collect(),
            parsed.iter().map(|t| t.2.clone()).collect(),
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
        let mut body = BodyView::default();
        body.name = BODY_NAME;
        body.strikes = true;
        body.tip = Some(data["tips"]["body"].as_str().unwrap_or_default().to_string());
        let state = SignalsState::default();
        let mut page = Self {
            live: view::live(&state),
            state,
            names: parsed.iter().map(|t| t.1.clone()).collect(),
            trials: parsed.into_iter().map(|t| t.0).collect(),
            trial_box,
            tips,
            running: false,
            speed: SPEED,
            body,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            time_y: SteadyRange::default(),
            budget: Budget::default(),
            picture: None,
        };
        page.show_system();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// A setup: the body, the force and the analyzer as it says, the run from rest (or the tones settled), then
    /// started if it says how (`apply_trial`).
    pub fn apply_trial(&mut self, t: &SignalsState) {
        self.state = SignalsState { start: None, ..*t }; // how it starts is the trial's, not a control's
        self.live = view::live(t);
        self.show_system();
        self.running = false;
        self.handled_at = None;
        self.arrows.reset();
        self.time_y.reset();
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        if t.start.is_some() {
            self.running = true;
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The body's drawing to the controls: its labels, and the accelerometer's size on it (`_show_system`).
    fn show_system(&mut self) {
        let s = &self.state;
        self.body.set_values(s.mass, s.stiffness, s.damping, None);
    }

    /// What a control's change does to the run (`_on_field`).
    pub fn changed(&mut self, what: Changed) {
        match what {
            Changed::View => return,
            Changed::Body => self.show_system(),
            Changed::Force => {}
            Changed::Analyzer => self.time_y.reset(),
        }
        self.handled();
        view::configure(&mut self.live, &self.state);
    }

    /// A blow from the hammer now; it sets the run going (`hit`).
    pub fn hit(&mut self) {
        self.handled();
        self.live.hit();
        self.running = true;
    }

    /// Back to rest at t = 0, the analyzer emptied, waiting (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows.reset();
        self.time_y.reset();
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.running = false;
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            self.live.run((end - self.live.t).min(STEP) + 1e-12);
        }
        self.after_step();
    }

    /// Whether the reader has handled the run (a blow, a change, a grip).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut roles: HashMap<String, Color32> = [
            "force",
            "fit",
            "mass.0",
            "mass.1",
            "mode.1",
            "mode.3",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
        ]
        .iter()
        .filter_map(|r| Some((r.to_string(), color(theme.role(r)?)?)))
        .collect();
        if let Some([r, g, b, a]) = theme.rgba("band_shade") {
            roles.insert("band".into(), Color32::from_rgba_unmultiplied(r, g, b, a));
        }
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
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A combo box of `items` (their names), named `label`, in a form's grid: whether it changed.
    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut T,
        items: &[T],
        name: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(name(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, name(*it));
                }
            })
            .response
            .labelled_by(l.id);
        let title = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "mass",
            "stiffness",
            "damping",
            "drive",
            "f1",
            "force1",
            "f2",
            "force2",
            "sweep",
            "random",
            "hammer",
            "tip",
            "hit",
            "auto_hit",
            "fs",
            "filtered",
            "block",
            "window",
            "overlap",
            "averages",
            "noise",
            "channel",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        let mut hit = false;
        ui.strong("The body");
        egui::Grid::new("body").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut body = Self::number(ui, "Mass m:", &mut s.mass, (0.01, 1e4), 3, " kg", &tips["mass"]);
            body |= Self::number(
                ui,
                "Stiffness k:",
                &mut s.stiffness,
                (0.01, 1e8),
                1,
                " N/m",
                &tips["stiffness"],
            );
            body |= Self::number(
                ui,
                "Damping c:",
                &mut s.damping,
                (0.0, 1e6),
                3,
                " N·s/m",
                &tips["damping"],
            );
            if body {
                what = Some(Changed::Body);
            }
        });
        rich::label(ui, &view::info(&self.state), true);
        ui.separator();

        ui.strong("The force");
        egui::Grid::new("force").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut force = Self::combo(
                ui,
                "Shaker:",
                &mut s.drive,
                &DRIVES,
                |d| d.name().into(),
                &tips["drive"],
            );
            let (tones, chirp) = (s.drive == Drive::Tones, s.drive == Drive::Chirp);
            if tones || chirp {
                let (first, second) = if chirp {
                    ("From f₁:", "To f₂:")
                } else {
                    ("f₁:", "f₂:")
                };
                force |= Self::number(ui, first, &mut s.f1, (0.1, 1e5), 2, " Hz", &tips["f1"]);
                force |= Self::number(ui, "Force F₁:", &mut s.force1, (0.0, 1e4), 4, " N", &tips["force1"]);
                force |= Self::number(ui, second, &mut s.f2, (0.1, 1e5), 2, " Hz", &tips["f2"]);
            }
            if tones {
                force |= Self::number(ui, "Force F₂:", &mut s.force2, (0.0, 1e4), 4, " N", &tips["force2"]);
            }
            if chirp {
                force |= Self::number(ui, "Sweep time:", &mut s.sweep, (0.01, 100.0), 2, " s", &tips["sweep"]);
            }
            if s.drive == Drive::Noise {
                force |= Self::number(ui, "RMS:", &mut s.random, (0.0, 1e4), 3, " N", &tips["random"]);
            }
            force |= Self::number(ui, "Hammer:", &mut s.hammer, (0.0, 1e5), 1, " N", &tips["hammer"]);
            force |= Self::number(ui, "Tip T:", &mut s.tip, (0.0001, 0.1), 4, " s", &tips["tip"]);
            if force {
                what = Some(Changed::Force);
            }
        });
        ui.horizontal_wrapped(|ui| {
            if rich::tip(ui.button("Hit"), &tips["hit"]).clicked() {
                hit = true;
            }
            let r = ui.checkbox(&mut self.state.auto_hit, "At each block's start");
            if rich::tip(r, &tips["auto_hit"]).changed() {
                what = Some(Changed::Force);
            }
        });
        ui.separator();

        ui.strong("The analyzer");
        let mut analyzer = false;
        egui::Grid::new("analyzer").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            analyzer |= Self::number(ui, "Sample rate fₛ:", &mut s.fs, (16.0, 65536.0), 1, " Hz", &tips["fs"]);
        });
        let r = ui.checkbox(&mut self.state.filtered, "Anti-alias filter");
        analyzer |= rich::tip(r, &tips["filtered"]).changed();
        egui::Grid::new("analyzer 2").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            analyzer |= Self::combo(ui, "Block N:", &mut s.block, &BLOCKS, |b| b.to_string(), &tips["block"]);
            analyzer |= Self::combo(
                ui,
                "Window:",
                &mut s.window,
                &WINDOWS,
                |w| w.name().into(),
                &tips["window"],
            );
            analyzer |= Self::number(ui, "Overlap:", &mut s.overlap, (0.0, 75.0), 0, " %", &tips["overlap"]);
            let l = ui.label("Averages:");
            let r = ui
                .add(egui::DragValue::new(&mut s.averages).range(1..=1000).speed(0.2))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Averages"));
            analyzer |= rich::tip(r, &tips["averages"]).changed();
            ui.end_row();
            analyzer |= Self::number(ui, "Noise RMS:", &mut s.noise, (0.0, 1e3), 4, " m/s²", &tips["noise"]);
            analyzer |= Self::combo(
                ui,
                "Channel:",
                &mut s.channel,
                &CHANNELS,
                |c| c.name().into(),
                &tips["channel"],
            );
        });
        rich::label(ui, &view::acquisition_note(&self.state), true);
        if analyzer {
            what = Some(Changed::Analyzer);
        }
        if let Some(w) = what {
            self.changed(w);
        }
        if hit {
            self.hit();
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
                    let t = self.trials[i];
                    self.apply_trial(&t);
                }
                Run::StartPlacing(..) | Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        // the body's scale: the largest swing of the last second
        let from = live.trace.window_start(1.0);
        let peak = live.trace.column(0, from).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        self.body.fit(peak, !self.running);
        let since = live.blows.back().map_or(f64::INFINITY, |b| live.t - b);
        self.body.accelerometer = Some(Accelerometer {
            ratio: self.state.sensor_mass / self.state.mass,
            blow: (0.0..BLOW_SHOWN * SPEEDS[self.speed]).contains(&since),
            force: paint("force"),
        });
        let fb: FreeBody = view::free_body(live, Some(&mut self.arrows));
        let t = live.t;
        if !self.running
            || t - self.labels_at >= TEXT_EVERY
            || self.labels.len() != fb.arrows.len() + 1
            || t < self.labels_at
        {
            self.labels = crate::plane_body::sizes(&fb); // 0 where it's only rounding left over
            self.labels_at = t;
        }
        let body_paint = Paint {
            structure: paint("structure"),
            mass: paint("mass.0"),
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
        };
        // the Python's center column: the body 2 parts, the time plot 2, the spectrum 3, the rows between
        let parts = (ui.available_height() - 150.0).max(350.0) / 7.0;
        let height = (2.0 * parts).clamp(150.0, 260.0);
        let width = ui.available_width();
        let x = self.live.x[0];
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.body.ui(ui, height, x, None, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                });
                did
            })
            .inner;
        self.hand(did);
        if std::mem::take(&mut self.body.struck) {
            self.hit();
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(SPEEDS[self.speed]))
                .show_ui(ui, |ui| {
                    for (i, s) in SPEEDS.iter().enumerate() {
                        ui.selectable_value(&mut self.speed, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            ui.label(format!("t = {} s", number(self.live.t, 4)));
        });
        self.time_plot(ui, 2.0 * parts, paint);
        rich::label(ui, &view::readout(&self.live, &self.state), false);
        let mut view_changed = false;
        ui.horizontal_wrapped(|ui| {
            let zoom = ui.checkbox(
                &mut self.state.zoom,
                format!("Close up: the last {} samples", view::CLOSE_UP),
            );
            rich::tip(zoom, &self.tip("zoom"));
            let l = ui.label("Spectrum as:");
            let before = self.state.scale;
            let r = egui::ComboBox::from_id_salt("scale")
                .selected_text(before.name())
                .show_ui(ui, |ui| {
                    for s in SCALES {
                        ui.selectable_value(&mut self.state.scale, s, s.name());
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Spectrum as"));
            rich::tip(r, &self.tip("scale"));
            view_changed = self.state.scale != before;
        });
        if view_changed {
            self.changed(Changed::View);
        }
        let h = (ui.available_height() - 60.0).max(120.0);
        self.spectrum_plot(ui, h, paint);
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::GripTaken(name) => self.grip_start = *self.field(name),
                Did::GripMoved(name, distance) => {
                    *self.field(name) = grip(name).dragged(self.grip_start, distance);
                    self.changed(Changed::Body);
                }
                Did::Grabbed | Did::Pulled(_) | Did::LetGo => {} // a press on the mass strikes it, not plucks it
            }
        }
    }

    fn field(&mut self, name: &str) -> &mut f64 {
        match name {
            "mass" => &mut self.state.mass,
            "stiffness" => &mut self.state.stiffness,
            _ => &mut self.state.damping,
        }
    }

    /// The block filling: the analog signal, the samples on it, the window over the block, the blows.
    fn time_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let tv = view::time_view(&self.live, &self.state);
        let y = self.time_y.fit(-tv.peak, tv.peak);
        let lin = (false, false);
        let pad = 0.01 * (tv.span.1 - tv.span.0);
        let (x0, x1) = (tv.span.0 - pad, tv.span.1 + pad);
        let y_label = format!("{} ({})", tv.label, tv.units);
        let response = still(ui, "time", h.max(90.0), "Time (s)", &y_label).show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            plots::y_range(p, y);
            p.line(line("", &tv.analog, paint("grey"), 1.0, lin));
            if tv.dots {
                p.points(dots("", &tv.samples, paint("mass.0"), 2.0, true, lin));
            } else {
                p.line(line("", &tv.samples, paint("mass.0"), 1.5, lin));
            }
            for c in [&tv.upper, &tv.lower] {
                p.line(dashed("", c, paint("fit"), 1.2, lin));
            }
            p.points(dots("", &tv.blows, paint("force"), 5.0, true, lin).shape(MarkerShape::Down));
        });
        rich::tip(response.response, &self.tip("time"));
    }

    /// The spectrum: the analyzer's average, the truth, the noise's level, the true tones, the band the filter cuts.
    fn spectrum_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let sv = view::spectrum_view(&self.live, &self.state);
        let logs = (false, true);
        let y_label = format!("{} ({})", sv.label, sv.units);
        let (nyquist, (lo, hi), band) = (sv.nyquist, sv.y_range, sv.band);
        let shade = paint("band");
        // the truth, the noise and the tones are in the legend only when drawn (`_legend`)
        let named = |name: &'static str, c: &Curve| if c.x.is_empty() { "" } else { name };
        let (truth_name, noise_name, tones_name) = (
            named("the truth", &sv.truth),
            named("the noise's expected level", &sv.noise),
            named("the true tones", &sv.tones),
        );
        let response = still(ui, "spectrum", h, "Frequency (Hz)", &y_label)
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=nyquist);
                p.set_plot_bounds_y(lo..=hi);
                if let Some((a, b)) = band {
                    let pts = vec![[a, lo], [b, lo], [b, hi], [a, hi]];
                    p.polygon(
                        Polygon::new("", PlotPoints::from(pts))
                            .fill_color(shade)
                            .stroke(Stroke::NONE),
                    );
                }
                p.line(dashed(truth_name, &sv.truth, paint("strong"), 1.5, logs));
                p.line(line(noise_name, &sv.noise, paint("grey"), 1.5, logs).style(LineStyle::Dotted { spacing: 4.0 }));
                p.line(line("the analyzer's average", &sv.spectrum, paint("mass.0"), 1.5, logs));
                p.points(dots(tones_name, &sv.tones, paint("force"), 5.5, false, logs));
            });
        rich::tip(response.response, &self.tip("spectrum"));
        rich::label(ui, &sv.note, true);
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, theme: &ThemeData) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        ui.separator();
        match self.state.tab {
            TAB_WINDOWS => self.windows_tab(ui, paint),
            TAB_SPECTROGRAM => self.spectrogram_tab(ui, paint, theme),
            TAB_SENSORS => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.sensors_tab(ui, paint));
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn windows_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let wv = view::windows_view(&self.state);
        let colors = [paint("grey"), paint("mass.0"), paint("mode.3")];
        let lin = (false, false);
        let width = |i: usize| if i == wv.current { 2.5 } else { 1.0 };
        let faint = paint("faint");
        let h = (ui.available_height() - 200.0).max(200.0);
        let response = still(ui, "kernels", h, "Offset from the tone (lines)", "Level (dB)")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(-SPAN..=SPAN);
                p.set_plot_bounds_y(-120.0..=5.0);
                for x in [-0.5, 0.5] {
                    p.vline(VLine::new("", x).color(faint).style(LineStyle::Dotted { spacing: 3.0 }));
                }
                for (i, (c, w)) in wv.kernels.iter().zip(WINDOWS).enumerate() {
                    p.line(line(w.name(), c, colors[i], width(i), lin));
                }
            });
        rich::tip(response.response, &self.tip("windows"));
        still(ui, "shapes", 110.0, "Sample / N", "w").show(ui, |p| {
            for (i, c) in wv.shapes.iter().enumerate() {
                p.line(line("", c, colors[i], width(i), lin));
            }
        });
        rich::label(ui, &wv.note, true);
    }

    /// The spectrogram's picture: a row a line, a column a block, through the theme's colors (background → mode 1
    /// → force, as the Python's color map), remade only when a block lands or the theme changes.
    fn spectrogram_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, theme: &ThemeData) {
        let sg = view::spectrogram_view(&self.live, &self.state);
        let key = (
            self.live.history.back().map_or(0, |b| b.0.to_bits()),
            self.live.history.len(),
            theme.name.clone(),
        );
        if sg.image.is_empty() {
            self.picture = None;
        } else if self.picture.as_ref().is_none_or(|p| p.key != key) {
            let stops = [paint("background"), paint("mode.1"), paint("force")];
            let (rows, cols) = (sg.image.len(), sg.image[0].len());
            let mut pixels = Vec::with_capacity(rows * cols);
            for row in sg.image.iter().rev() {
                // the texture's top row is the highest line
                for v in row {
                    pixels.push(colormap(&stops, *v));
                }
            }
            let image = egui::ColorImage::new([cols, rows], pixels);
            let texture = ui
                .ctx()
                .load_texture("spectrogram", image, egui::TextureOptions::NEAREST);
            self.picture = Some(Picture { key, texture });
        }
        let h = (ui.available_height() - 60.0).max(200.0);
        let (x, _, w, top) = sg.rect;
        let nyquist = sg.nyquist;
        let picture = self.picture.as_ref().map(|p| p.texture.id());
        let response = still(ui, "spectrogram", h, "Time (s)", "Frequency (Hz)").show(ui, move |p| {
            if let Some(id) = picture {
                p.set_plot_bounds_x(x..=x + w);
                p.image(PlotImage::new(
                    "",
                    id,
                    PlotPoint::new(x + w / 2.0, top / 2.0),
                    egui::vec2(w as f32, top as f32),
                ));
            }
            if picture.is_none() {
                p.set_plot_bounds_x(0.0..=1.0); // pyqtgraph's empty view
            }
            p.set_plot_bounds_y(0.0..=nyquist);
        });
        rich::tip(response.response, &self.tip("spectrogram"));
        rich::label(ui, &sg.note, true);
    }

    fn sensors_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let tips: Vec<String> = ["sensor_mass", "sensor_hz", "sensor_zeta"]
            .iter()
            .map(|k| self.tip(k))
            .collect();
        ui.strong("The accelerometer");
        let mut changed = false;
        egui::Grid::new("sensor").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            changed |= Self::number(
                ui,
                "Its mass mₛ:",
                &mut s.sensor_mass,
                (0.0001, 10.0),
                4,
                " kg",
                &tips[0],
            );
            changed |= Self::number(ui, "Its fₙ:", &mut s.sensor_hz, (1.0, 1e6), 1, " Hz", &tips[1]);
            changed |= Self::number(ui, "Its damping ζ:", &mut s.sensor_zeta, (0.001, 2.0), 3, "", &tips[2]);
        });
        if changed {
            self.changed(Changed::Body);
        }
        let sv = view::sensor_view(&self.state);
        let ll = (true, true);
        let band = paint("band");
        let (lo, hi) = (0.95f64.log10(), 1.05f64.log10());
        let response = still(ui, "ratio", 220.0, "f / fₙ (the sensor's)", "Reading / truth")
            .logs(true, true)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(-2.0..=2.0);
                p.set_plot_bounds_y(-2.0..=2.0);
                let pts = vec![[-2.0, lo], [2.0, lo], [2.0, hi], [-2.0, hi]];
                p.polygon(
                    Polygon::new("", PlotPoints::from(pts))
                        .fill_color(band)
                        .stroke(Stroke::NONE),
                );
                p.line(line("accelerometer", &sv.accelerometer, paint("mass.0"), 2.0, ll));
                p.line(line("seismometer", &sv.seismometer, paint("mass.1"), 2.0, ll));
                p.points(dots("", &sv.tones, paint("force"), 4.5, false, ll));
            });
        rich::tip(response.response, &self.tip("sensors"));
        still(ui, "lag", 130.0, "f / fₙ (the sensor's)", "Accelerometer's lag (°)")
            .logs(true, false)
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(-2.0..=2.0);
                p.set_plot_bounds_y(-9.0..=189.0);
                p.line(line("", &sv.lag, paint("mass.0"), 1.5, (true, false)));
            });
        rich::label(ui, &sv.note, true);
    }
}

/// `v` (0 … 1) through three colors evenly spaced, as pyqtgraph's `ColorMap`.
fn colormap(stops: &[Color32; 3], v: f64) -> Color32 {
    let v = v.clamp(0.0, 1.0) as f32;
    let (a, b, u) = if v < 0.5 {
        (stops[0], stops[1], 2.0 * v)
    } else {
        (stops[1], stops[2], 2.0 * v - 1.0)
    };
    let mix = |p: u8, q: u8| (p as f32 + (q as f32 - p as f32) * u).round() as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

impl Default for SignalsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for SignalsPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.apply_trial(&SignalsState::default());
        self.state.tab = tab;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: click the mass to strike it. Space starts the signal.".into()
    }

    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        Some(&mut self.trial_box)
    }

    fn trial_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i];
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
            .downcast_ref::<SignalsState>()
            .expect("Signals & spectra's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, SPEEDS[self.speed]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.speed = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * SPEEDS[self.speed];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.run(duration));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("signals controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("signals tabs")
            .resizable(true)
            .default_size(430.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint, theme));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
