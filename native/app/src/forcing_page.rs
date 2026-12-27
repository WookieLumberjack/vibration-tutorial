//! Forcing an oscillator, ported (#689 item 14, port step 3): Transient response and Periodic forcing as one page,
//! on the live mass, as `gui/forcing.py` is. The mass and its run are `vib_models::live_forcing`'s; what each panel
//! shows is `vib_models::forcing_views`' (golden-checked against the Python); this binds the controls to the state
//! (`ForcingTrial`) and draws.
//!
//! Left: the oscillator (m, k, c), the one-off force *Apply* fires from that moment (a hit, a push held until *Let
//! go*, a ramp, a rectangular or half-sine pulse), the periodic force the *Wave* button switches on, then the Things
//! to try (`native/data/forcing_page.json`, the Python's). Center: the mass on its spring and damper (the Single
//! oscillator's `drawn::BodyView`: pluck it, or drag its grips to change m, k and c as it runs) with the forces on
//! it, the run's speed and clock, the displacement and the force against time, and what acts now. Right: the
//! Convolution (Duhamel's integral at an instant, from the run's record; paused, at the scrubbed time), the Pulse
//! spectrum (built by hand: each pulse applied from rest lands its peak), the Harmonics (the wave's and the
//! response's lines, from the steady run) and Theory, which points to the notes.
//!
//! Working on it: `tests/forcing_page.rs` runs it headless (a hit and a second, a push let go, a pulse landing its
//! peak, a wave's harmonics, the convolution, a pluck, the grips, a trial's prediction after play, Defaults, every
//! control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, MarkerShape, VLine};
use serde_json::Value;
use vib_models::forcing_trials::{ForcingTrial, Start, TAB_CONV, TAB_HARM, TAB_PULSE};
use vib_models::forcing_views::{
    RATIOS, SPECTRUM_KINDS, conv_view, drive_note, harmonics_view, info, pulse_view, stems,
};
use vib_models::free_body::{Also, ArrowScale, FreeBody, one_mass};
use vib_models::grips::Grip;
use vib_models::live_forcing::{self as lf, F, Harmonics, LiveForcing, PulsePeak, X};
use vib_models::periodic::{WAVES, Wave};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};
use vib_models::transient::{KINDS, PulseKind};

use crate::controls::action_toggle;
use crate::data::ThemeData;
use crate::drawn::{BodyView, Did, Paint, free_body};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Ask, Run, TrialBox};

/// How far P pulls the mass (m): the pluck the body is scaled for (`drawn::PLUCK_GAIN`).
const PLUCK_M: f64 = 0.02;

pub(crate) const DATA: &str = include_str!("../../data/forcing_page.json");
pub const TABS: [&str; 4] = ["Convolution", "Pulse spectrum", "Harmonics", "Theory"];
pub use crate::sdof_page::SPEEDS;
pub const STRIP_SECONDS: f64 = 8.0; // the time plots' window
const PEAK_SECONDS: f64 = 3.0; // the body's scale fits the largest swing this recent
const MEASURE_EVERY: f64 = 0.25; // s of run between the harmonics' and the pulses' looks
const STEP: f64 = 0.05; // s: a test's step's slice (the Python's LivePage.STEP)
const TEXT_EVERY: f64 = 0.25; // s between rewrites of the free-body diagram's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
/// The Convolution tab's τ axis runs this far past now, from the integral's start, and steps on only when now
/// passes its end (the Python's `TAU_HEADROOM`).
const TAU_HEADROOM: f64 = 1.25;
/// The readout under the plots: room for its longest texts, two lines.
const READOUT_PX: f32 = 40.0;

const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the oscillator, some ask you to predict what you'll see first.</p>";

/// Each pulse kind's marker on the spectrum (the Python's square, circle and triangle).
fn marker(kind: PulseKind) -> MarkerShape {
    match kind {
        PulseKind::Rectangle => MarkerShape::Square,
        PulseKind::HalfSine => MarkerShape::Circle,
        _ => MarkerShape::Down,
    }
}

/// The Single oscillator's grips.
fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.01, 1e4, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e8, 0.3, 0.0),
        _ => Grip::new("damping", 0.01, 1e6, 0.3, 0.02),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `ForcingTrial`).
pub fn trial(v: &Value) -> ForcingTrial {
    let d = ForcingTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let u = |k: &str, dv: usize| v[k].as_u64().map_or(dv, |n| n as usize);
    ForcingTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mass: f("mass", d.mass),
        stiffness: f("stiffness", d.stiffness),
        damping: f("damping", d.damping),
        kind: v["kind"].as_str().and_then(PulseKind::from_name).unwrap_or(d.kind),
        amplitude: f("amplitude", d.amplitude),
        duration: f("duration", d.duration),
        wave: v["wave"].as_str().and_then(Wave::from_name).unwrap_or(d.wave),
        wave_amplitude: f("wave_amplitude", d.wave_amplitude),
        freq_hz: f("freq_hz", d.freq_hz),
        duty: f("duty", d.duty),
        harmonics: u("harmonics", d.harmonics),
        tune: u("tune", d.tune),
        tab: u("tab", d.tab),
        theory: v["theory"].as_bool().unwrap_or(false),
        start: match v["start"].as_u64() {
            Some(0) => Some(Start::Apply),
            Some(1) => Some(Start::Wave),
            _ => None,
        },
    }
}

/// A field a grip or a box sets.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Mass,
    Stiffness,
    Damping,
}

impl Field {
    fn named(name: &str) -> Self {
        match name {
            "mass" => Field::Mass,
            "stiffness" => Field::Stiffness,
            _ => Field::Damping,
        }
    }

    fn get(self, t: &mut ForcingTrial) -> &mut f64 {
        match self {
            Field::Mass => &mut t.mass,
            Field::Stiffness => &mut t.stiffness,
            Field::Damping => &mut t.damping,
        }
    }
}

/// What a control changed this frame (`_on_field`'s groups).
#[derive(Clone, Copy, PartialEq)]
enum Changed {
    System,
    Wave,
}

pub struct ForcingPage {
    pub live: LiveForcing,
    pub state: ForcingTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<ForcingTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub body: BodyView,
    pub speed: usize,
    pub wave_on: bool,
    pub peaks: Vec<PulsePeak>, // the pulses that landed on the spectrum
    pending: Vec<usize>,       // pulses applied (their index in `live.pushes`), waiting a period to land
    pub harmonics: Option<Harmonics>,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    measured_at: f64,
    tau_shown: Option<(f64, f64)>, // the Convolution tab's τ axis
    budget: Budget,
    pub scrub: Option<f64>,
}

impl ForcingPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/forcing_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<ForcingTrial> = list.iter().map(trial).collect();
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
        let state = ForcingTrial::default();
        let mut page = Self {
            live: LiveForcing::new(state.oscillator(), lf::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            body: BodyView::default(),
            speed: 3,
            wave_on: false,
            peaks: Vec::new(),
            pending: Vec::new(),
            harmonics: None,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            measured_at: -1.0,
            tau_shown: None,
            budget: Budget::default(),
            scrub: None,
        };
        page.push_system();
        page.reset_run();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// A setup: the oscillator and the forces as it says, the run from rest, then the force fired or the wave
    /// switched on (`apply_trial`).
    pub fn apply_trial(&mut self, t: &ForcingTrial) {
        self.state = ForcingTrial {
            name: String::new(),
            note: String::new(),
            start: None, // what the controls hold: how it starts is the trial's
            ..t.clone()
        };
        self.wave_on = false;
        self.peaks.clear();
        self.push_system();
        self.reset_run();
        match t.start {
            Some(Start::Apply) => self.apply_force(),
            Some(Start::Wave) => self.set_wave(true),
            None => {}
        }
        self.handled_at = None; // the trial's own start isn't the reader's handling
    }

    /// Back to rest at t = 0, every force off, waiting; the spectrum's points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.live.set_params(self.state.oscillator());
        self.live.since = 0.0;
        self.live.edits.clear();
        self.wave_on = false;
        self.pending.clear();
        self.harmonics = None;
        self.scrub = None;
        self.arrows.reset();
        self.measured_at = -1.0;
        self.labels_at = f64::NEG_INFINITY;
        self.tau_shown = None;
        self.budget.forget();
        self.running = false;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Tuned, the frequency box shows f<sub>n</sub>/n (`_sync_freq`).
    fn sync_freq(&mut self) {
        if self.state.tune > 0 {
            self.state.freq_hz = self.state.wave_hz();
        }
    }

    /// The live mass to the controls: m, k and c changed as it runs, and the wave (tuned to f<sub>n</sub>) with them
    /// (`_push_system`).
    fn push_system(&mut self) {
        let s = &self.state;
        self.live.set_params(s.oscillator());
        self.body.set_values(s.mass, s.stiffness, s.damping, None);
        self.sync_freq();
        if self.wave_on {
            self.live.set_wave(Some(self.state.forcing()));
        }
    }

    /// What a control's change does (`_on_field`).
    fn changed(&mut self, what: Changed) {
        match what {
            Changed::System => {
                self.handled();
                self.push_system();
            }
            Changed::Wave => {
                self.sync_freq();
                if self.wave_on {
                    self.handled();
                    self.live.set_wave(Some(self.state.forcing()));
                }
            }
        }
    }

    /// Fire the one-off force from now (`apply_force`).
    pub fn apply_force(&mut self) {
        self.handled();
        self.scrub = None;
        let i = self.live.apply(self.state.pulse());
        if self.state.kind != PulseKind::Impulse {
            self.pending.push(i);
        }
        self.running = true;
    }

    /// End a push or a ramp being held (`_on_let_go_force`).
    pub fn let_go_force(&mut self) {
        self.handled();
        self.live.release();
    }

    /// The wave on from now, or off (`_on_wave_on`).
    pub fn set_wave(&mut self, on: bool) {
        self.handled();
        self.scrub = None;
        self.wave_on = on;
        self.live.set_wave(on.then(|| self.state.forcing()));
        self.harmonics = None;
        if on {
            self.running = true;
        }
    }

    /// Land the pulses a period past their end, and measure the wave's harmonics (every MEASURE_EVERY s of run, or
    /// at once with `force`).
    fn measure(&mut self, force: bool) {
        if !force && self.live.t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = self.live.t;
        let live = &self.live;
        let mut landed = Vec::new();
        self.pending.retain(|&i| {
            let push = &live.pushes[i];
            if !(push.quiet && push.alone) {
                return false;
            }
            match lf::pulse_peak(live, push) {
                Some(peak) => {
                    landed.push(peak);
                    false
                }
                None => true,
            }
        });
        self.peaks
            .extend(landed.into_iter().filter(|p| SPECTRUM_KINDS.contains(&p.kind)));
        if self.live.wave.is_some() {
            self.harmonics = lf::harmonics(&self.live, self.state.harmonics);
        }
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
        while self.live.t < end - 1e-9 && self.live.held_at.is_none() {
            self.live.advance((end - self.live.t).min(STEP) + 1e-12);
            self.measure(true); // each slice measured, as the Python's `_measure_stepped`
        }
        self.after_step();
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
            "fit",
            "background",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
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
        enabled: bool,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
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
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut T,
        all: &[T],
        text: fn(T) -> &'static str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(text(before))
            .width(170.0)
            .show_ui(ui, |ui| {
                for v in all {
                    ui.selectable_value(value, *v, text(*v));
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

    fn controls(&mut self, ui: &mut egui::Ui, force: Color32) {
        let tips: HashMap<&str, String> = [
            "mass",
            "stiffness",
            "damping",
            "kind",
            "amplitude",
            "duration",
            "apply",
            "let_go",
            "wave",
            "wave_amplitude",
            "freq",
            "duty",
            "tune",
            "wave_on",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        ui.strong("Oscillator");
        egui::Grid::new("oscillator").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut system = Self::number(ui, "Mass m:", &mut s.mass, (0.01, 1e4), 3, " kg", &tips["mass"], true);
            system |= Self::number(
                ui,
                "Stiffness k:",
                &mut s.stiffness,
                (0.01, 1e8),
                2,
                " N/m",
                &tips["stiffness"],
                true,
            );
            system |= Self::number(
                ui,
                "Damping c:",
                &mut s.damping,
                (0.0, 1e6),
                3,
                " N·s/m",
                &tips["damping"],
                true,
            );
            if system {
                what = Some(Changed::System);
            }
        });
        rich::label(ui, &info(&self.state.oscillator()), true);
        ui.separator();

        ui.strong("A force");
        let (mut apply, mut let_go) = (false, false);
        egui::Grid::new("a force").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            Self::combo(ui, "Kind:", &mut s.kind, &KINDS, PulseKind::label, &tips["kind"]);
            let hit = s.kind == PulseKind::Impulse;
            let (label, unit) = if hit {
                ("Impulse I:", " N·s")
            } else {
                ("Force F:", " N")
            };
            Self::number(
                ui,
                label,
                &mut s.amplitude,
                (-1e6, 1e6),
                4,
                unit,
                &tips["amplitude"],
                true,
            );
            if s.kind.has_duration() {
                let label = if s.kind == PulseKind::Ramp {
                    "Rise time T:"
                } else {
                    "Length T:"
                };
                Self::number(
                    ui,
                    label,
                    &mut s.duration,
                    (0.001, 100.0),
                    4,
                    " s",
                    &tips["duration"],
                    true,
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            let r = ui.add(egui::Button::new("Apply").min_size(egui::vec2(70.0, 28.0)));
            apply = r.clicked();
            rich::tip(r, &tips["apply"]);
            let r = ui.add_enabled(self.live.holding(), egui::Button::new("Let go"));
            let_go = r.clicked();
            rich::tip(r, &tips["let_go"]);
        });
        ui.separator();

        ui.strong("A periodic force");
        egui::Grid::new("a periodic force").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut wave = Self::combo(ui, "Wave:", &mut s.wave, &WAVES, Wave::label, &tips["wave"]);
            let blows = s.wave == Wave::Impulses;
            let (label, unit) = if blows {
                ("Each blow I:", " N·s")
            } else {
                ("Height F:", " N")
            };
            wave |= Self::number(
                ui,
                label,
                &mut s.wave_amplitude,
                (0.0, 1e6),
                4,
                unit,
                &tips["wave_amplitude"],
                true,
            );
            let tuned = s.tune > 0;
            wave |= Self::number(
                ui,
                "Frequency f₀:",
                &mut s.freq_hz,
                (0.01, 1e3),
                4,
                " Hz",
                &tips["freq"],
                !tuned,
            );
            let l = ui.label("f₀ = fₙ /");
            let mut tune = s.tune as f64;
            let r = ui
                .add(
                    egui::DragValue::new(&mut tune)
                        .range(0.0..=9.0)
                        .speed(0.05)
                        .max_decimals(0)
                        .custom_formatter(|v, _| if v < 0.5 { "off".into() } else { format!("{v:.0}") })
                        .custom_parser(|t| {
                            if t.trim() == "off" {
                                Some(0.0)
                            } else {
                                t.trim().parse().ok()
                            }
                        }),
                )
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "f₀ = fₙ /"));
            if r.changed() {
                s.tune = tune.round() as usize;
                wave = true;
            }
            rich::tip(r, &tips["tune"]);
            ui.end_row();
            if s.wave == Wave::Pulses {
                wave |= Self::number(ui, "Duty d:", &mut s.duty, (0.01, 0.99), 2, "", &tips["duty"], true);
            }
            if wave {
                what = what.or(Some(Changed::Wave));
            }
        });
        let mut on = self.wave_on;
        let r = action_toggle(ui, &mut on, "Switch the wave on", "Wave on: click to stop", force);
        rich::tip(r, &tips["wave_on"]);
        if let Some(w) = what {
            self.changed(w);
        }
        if apply {
            self.apply_force();
        }
        if let_go {
            self.let_go_force();
        }
        if on != self.wave_on {
            self.set_wave(on);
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
                Run::StartPlacing(..) => self.running = false, // the line is placed on the displacement's plot
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The swing at the scrubbed instant, or now.
    fn x_at(&self, scrubbed: Option<f64>) -> f64 {
        match scrubbed {
            Some(s) => self.live.record.interp(X, s).unwrap_or(0.0),
            None => self.live.x(),
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let live = &self.live;
        let t = live.t;
        let r = &live.record;
        let from = r.window_start(PEAK_SECONDS);
        let mut peak = r.rows.range(from..).fold(0.0f64, |m, row| m.max(row[X].abs()));
        if let Some(h) = live.held_at {
            peak = peak.max(h.abs());
        }
        if self.running || self.scrub.is_some() {
            self.body.fit(peak, !self.running);
        }
        let x = self.x_at(scrubbed);
        let osc = live.osc;
        let also = Also {
            drive: live.force_now(),
            hand: live.held_at.map(|h| osc.stiffness() * h),
            ..Also::default()
        };
        let fb: FreeBody = one_mass(
            osc.stiffness(),
            osc.damping(),
            live.x(),
            live.v(),
            also,
            Some((&mut self.arrows, t)),
        );
        if !self.running
            || t - self.labels_at >= TEXT_EVERY
            || self.labels.len() != fb.arrows.len() + 1
            || t < self.labels_at
        {
            self.labels = fb
                .arrows
                .iter()
                .chain([&fb.net])
                .map(|a| fmt(a.value.abs(), "N"))
                .collect();
            self.labels_at = t;
        }
        let height = (ui.available_height() * 0.32).clamp(150.0, 260.0);
        let body_paint = Paint {
            structure: paint("structure"),
            mass: paint("mass.0"),
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
        };
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.56 * width, height), |ui| {
                        self.body.ui(ui, height, x, None, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body(ui, height, &fb, &self.labels, paint)
                });
                did
            })
            .inner;
        self.hand(did);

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
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            ui.label(self.clock(scrubbed));
        });
        let rest = ui.available_height() - 2.0 * ui.spacing().item_spacing.y - READOUT_PX;
        self.strips(ui, (rest * 0.62).max(110.0), (rest * 0.38).max(70.0), paint, scrubbed);
        rich::label(ui, &drive_note(&self.live), false);
    }

    /// The run's clock (paused and scrubbed, the instant shown and where it's paused).
    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        match scrubbed {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
            None => format!("t = {} s", number(self.live.t, 4)),
        }
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let x = self.live.x();
                    self.body.start_pluck(x);
                    self.live.hold(x);
                }
                Did::Pulled(x) => self.live.hold(x),
                Did::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *Field::named(name).get(&mut self.state),
                Did::GripMoved(name, distance) => {
                    *Field::named(name).get(&mut self.state) = grip(name).dragged(self.grip_start, distance);
                    self.changed(Changed::System);
                }
            }
        }
    }

    fn placement_span(&self) -> Option<(f64, f64)> {
        let i = self.trial_box.asking?;
        match &self.trial_box.asks[i] {
            Some(Ask::Placement { span, .. }) => Some(*span),
            _ => None,
        }
    }

    fn strips(&mut self, ui: &mut egui::Ui, h: f32, hf: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let from = live.record.window_start(STRIP_SECONDS);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let x = Curve::new(t.clone(), live.record.column(X, from));
        let f = Curve::new(t, live.record.column(F, from));
        let hits: Vec<f64> = live
            .hits
            .iter()
            .map(|(th, _)| *th)
            .filter(|th| *th >= end - STRIP_SECONDS)
            .collect();
        let hits = Curve::new(hits.clone(), vec![0.0; hits.len()]);
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let placing = self.trial_box.placing.and_then(|_| self.placement_span());
        let guessed = self.trial_box.guessed;
        let mark = |p: &mut egui_plot::PlotUi| {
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
        };
        let tips = (self.tip("x_plot"), self.tip("f_plot"));
        let mut plot = still(ui, "strip", h, "Time (s)", "Displacement x (m)");
        if let Some(span) = placing {
            plot = plot.with(|p| p.include_y(span.0).include_y(span.1));
        }
        let response = plot.show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            if let Some((lo, hi)) = placing {
                p.set_plot_bounds_y(lo..=hi); // the curve hidden while the reader guesses
            } else {
                p.line(line("x", &x, paint("mass.0"), 1.0, lin));
            }
            mark(p);
            if let Some(g) = self.trial_box.placing.or(guessed) {
                p.hline(
                    HLine::new("your guess", g)
                        .color(paint("fit"))
                        .width(2.0)
                        .style(egui_plot::LineStyle::Dashed { length: 8.0 }),
                );
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &tips.0);
        let first = response.inner;
        let response = still(ui, "force strip", hf, "Time (s)", "Force f (N)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.line(line("f", &f, paint("force"), 1.0, lin));
            p.points(dots("", &hits, paint("force"), 5.0, true, lin).shape(MarkerShape::Up));
            mark(p);
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &tips.1);
        let (pointer, pressed) = first;
        if pressed
            && self.trial_box.placing.is_some()
            && let Some(at) = pointer
        {
            let (lo, hi) = placing.unwrap_or((0.0, 1.0));
            self.trial_box.placing = Some(at.y.clamp(lo, hi));
            return;
        }
        for (pointer, pressed) in [first, response.inner] {
            if pressed
                && !self.running
                && let Some(at) = pointer
                && let Some(first) = self.live.record.t.front()
            {
                self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
            }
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
            TAB_CONV => self.conv_tab(ui, paint),
            TAB_PULSE => self.pulse_tab(ui, paint),
            TAB_HARM => self.harm_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    fn conv_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let at = self.scrub.filter(|_| !self.running);
        let conv = lf::convolution(&self.live, at);
        let v = conv_view(conv.as_ref(), &self.live.osc);
        // τ from the integral's start to TAU_HEADROOM past now, stepping on only when now passes its end
        if let (Some(lo), Some(hi)) = (v.force.x.first(), v.force.x.last()) {
            let (lo, hi) = (*lo, *hi);
            let renew = match self.tau_shown {
                None => true,
                Some((a, b)) => a != lo || hi > b || hi - lo < 0.5 * (b - a),
            };
            if renew {
                self.tau_shown = Some((lo, lo + (hi - lo).max(1e-9) * TAU_HEADROOM));
            }
        }
        let tau = self.tau_shown.filter(|_| !v.force.is_empty());
        let lin = (false, false);
        let tip = self.tip("conv");
        let h = ((ui.available_height() - 70.0) / 2.0).max(120.0);
        let response = still(ui, "convolution", h, "τ (s)", "f(τ), and h(t − τ) scaled (N)")
            .legend()
            .show(ui, |p| {
                if let Some((a, b)) = tau {
                    p.set_plot_bounds_x(a..=b);
                }
                p.line(line("the force f(τ)", &v.force, paint("force"), 2.0, lin));
                p.line(line("h(t − τ), flipped and slid", &v.h, paint("mass.0"), 2.0, lin));
                p.points(dots("", &v.hits, paint("force"), 5.0, true, lin).shape(MarkerShape::Up));
            });
        rich::tip(response.response, &tip);
        let flat = v.product.y.iter().all(|y| *y == 0.0); // only hits: nothing to integrate
        let response = still(ui, "product", h, "τ (s)", "f(τ) h(t − τ) (m/s)").show(ui, |p| {
            if let Some((a, b)) = tau {
                p.set_plot_bounds_x(a..=b);
            }
            if flat {
                p.set_plot_bounds_y(0.0..=1.0); // in m/s, the line along the bottom, as the Python's
            }
            p.line(
                line("", &v.product, paint("mass.1"), 1.5, lin)
                    .fill(0.0)
                    .fill_alpha(0.35),
            );
        });
        rich::tip(response.response, &tip);
        rich::label(ui, &v.note, true);
    }

    fn pulse_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Clear points")
                .on_hover_text("Forget the landed pulses.")
                .clicked()
            {
                self.peaks.clear();
            }
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
        });
        let v = pulse_view(&self.peaks, self.state.oscillator().zeta(), self.state.theory);
        let lx = (true, false);
        let h = (ui.available_height() - 70.0).max(200.0);
        let tip = self.tip("pulse");
        let response = still(ui, "pulse spectrum", h, "T / Tₙ", "Peak / static")
            .logs(true, false)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(RATIOS.0.log10()..=RATIOS.1.log10());
                for (i, (kind, curve)) in v.theory.iter().enumerate() {
                    let _ = kind;
                    p.line(line("", curve, paint(&format!("mass.{i}")), 1.5, lx));
                }
                for (i, (kind, curve)) in v.points.iter().enumerate() {
                    p.points(
                        dots(kind.label(), curve, paint(&format!("mass.{i}")), 4.5, true, lx).shape(marker(*kind)),
                    );
                }
            });
        rich::tip(response.response, &tip);
        rich::label(ui, &v.note, true);
    }

    fn harm_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        let harmonics_tip = self.tip("harmonics");
        let mut count_changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Harmonics:");
            let mut n = self.state.harmonics as f64;
            let r = ui.add(
                egui::DragValue::new(&mut n)
                    .range(1.0..=50.0)
                    .speed(0.1)
                    .max_decimals(0),
            );
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Harmonics shown"));
            if r.changed() {
                self.state.harmonics = n.round() as usize;
                count_changed = true;
            }
            rich::tip(r, &harmonics_tip);
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
        });
        if count_changed && self.live.wave.is_some() {
            self.harmonics = lf::harmonics(&self.live, self.state.harmonics);
        }
        let osc = self.state.oscillator();
        let wave = self.live.wave.unwrap_or_else(|| self.state.forcing());
        let v = harmonics_view(
            self.harmonics.as_ref(),
            &osc,
            &wave,
            self.state.harmonics,
            self.state.theory,
        );
        let top = (self.state.harmonics as f64 * wave.freq_hz).max(1.5 * v.natural_hz) * 1.05;
        let lin = (false, false);
        let tip = self.tip("harm");
        let h = ((ui.available_height() - 70.0) / 2.0).max(120.0);
        let fn_line = |p: &mut egui_plot::PlotUi| {
            p.vline(
                VLine::new("", v.natural_hz)
                    .color(paint("faint"))
                    .width(1.0)
                    .style(egui_plot::LineStyle::Dotted { spacing: 3.0 }),
            );
        };
        let stem_lines = |p: &mut egui_plot::PlotUi, c: &Curve, role: &str| {
            let (xs, ys) = stems(&c.x, &c.y, 0.0);
            let top = c.y.iter().fold(0.0f64, |m, y| m.max(y.abs()));
            for (x, y) in xs.chunks(2).zip(ys.chunks(2)) {
                if y.iter().all(|y| y.abs() <= 1e-9 * top) {
                    continue; // a zero-height stem: nothing, as the Python's, not a dot
                }
                p.line(line("", &Curve::new(x.to_vec(), y.to_vec()), paint(role), 3.0, lin));
            }
        };
        let response = still(ui, "force harmonics", h, "Frequency (Hz)", "Force's harmonics (N)").show(ui, |p| {
            p.set_plot_bounds_x(-0.02 * top..=top);
            stem_lines(p, &v.force, "force");
            p.points(dots("", &v.force_series, paint("strong"), 3.5, false, lin));
            fn_line(p);
        });
        rich::tip(response.response, &tip);
        let response = still(
            ui,
            "response harmonics",
            h,
            "Frequency (Hz)",
            "Response's harmonics (m)",
        )
        .show(ui, |p| {
            p.set_plot_bounds_x(-0.02 * top..=top);
            p.line(dashed("", &v.receptance, paint("grey"), 1.0, lin));
            stem_lines(p, &v.response, "mass.0");
            p.points(dots("", &v.response_series, paint("strong"), 3.5, false, lin));
            fn_line(p);
        });
        rich::tip(response.response, &tip);
        rich::label(ui, &v.note, true);
    }
}

impl Default for ForcingPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for ForcingPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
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
        self.apply_trial(&ForcingTrial::default());
        self.state.tab = tab;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    fn pluck_hold(&mut self) {
        self.hand(vec![Did::Grabbed, Did::Pulled(PLUCK_M)]);
        self.body.start_pluck(PLUCK_M);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![Did::LetGo]);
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
            .downcast_ref::<ForcingTrial>()
            .expect("Forcing an oscillator's setup is its state");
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
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.measure(false);
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("forcing controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, paint("force")));
            });
        present::right("forcing tabs")
            .resizable(true)
            .default_size(430.0)
            .size_range(320.0..=640.0)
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
