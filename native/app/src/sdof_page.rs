//! The Single oscillator, ported (#689 item 14, port step 2): one mass on a spring and a damper, running live and
//! changed as it runs, as `gui/sdof.py` is. Its run, recorder, sweep and scrub are `vib_models::sdof_session`'s;
//! what each panel shows is `vib_models::sdof`'s and `damping`'s views (golden-checked against the Python); this
//! binds the controls to the state (`SdofTrial`) and draws.
//!
//! Left: the oscillator (m, k, c, the damper's law), the drive, then the Things to try (`native/data/sdof_page.json`,
//! the Python's). Center: the mass on its spring and damper (pluck it; its grips set m, k and c as it runs) with
//! its free-body diagram, the run's speed and clock, and the time plots, a dashed line where something changed.
//! Right: the tabs: Energy, Frequency response (built by dwelling or sweeping), Loop & loss, Poles & phase plane
//! (drag a pole: k and c follow), and Theory, which points to the notes.
//!
//! Working on it: `tests/sdof_page.rs` runs it headless (the run, a pluck, a grip, a trial, a sweep landing points,
//! predictions after play, every control named). Not yet here: Practice and Defaults (shell-wide, next), and the
//! frame budget (this page is cheap).

use std::collections::HashMap;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, Line, PlotPoints, Points, Polygon, VLine};
use faer::c64;
use serde_json::Value;
use vib_models::damping::{self, role as law_role};
use vib_models::damping_models::Model;
use vib_models::free_body::{Also, ArrowScale, FreeBody, one_mass};
use vib_models::grips::Grip;
use vib_models::live_mass::{DriveKind, F, Row, V, X, energy_view, ring_down};
use vib_models::live_run::EnergyView;
use vib_models::plot::Curve;
use vib_models::sdof::{self, SdofTrial, TAB_ENERGY, TAB_FRF, TAB_LOOP, TAB_POLES, pole_drag, pole_pair, poles_view};
use vib_models::sdof_session::{PEAK_SECONDS, SdofSession};
use vib_models::stepping::Stepper;
use vib_models::text::{box_number, box_text, fmt, fmt_with, number};

use crate::controls::action_toggle;
use crate::data::ThemeData;
use crate::drawn::{BodyView, Did, Paint, free_body};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

/// How far P pulls the mass (m): the pluck the body is scaled for (`drawn::PLUCK_GAIN`).
const PLUCK_M: f64 = 0.02;

pub(crate) const DATA: &str = include_str!("../../data/sdof_page.json");
pub const STRIP_SECONDS: f64 = 10.0;
const PHASE_SECONDS: f64 = 3.0;
const TAB_THEORY: usize = 4;
pub const SPEEDS: [f64; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0];
const TEXT_EVERY: f64 = 0.25; // s of run between rewriting the free-body diagram's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
pub const TABS: [&str; 5] = [
    "Energy",
    "Frequency response",
    "Loop & loss",
    "Poles & phase plane",
    "Theory",
];

const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the oscillator, some ask you to predict what you'll see first.</p>";
const SWEEP_TIP: &str = "<p>The sweep's range, as multiples of f<sub>n</sub> (so it follows f<sub>n</sub> as you \
change m or k), and about how many frequencies it dwells at: log-spaced, and with 9 or more, five of them packed \
round the resonance. Few points, or a range that misses f<sub>n</sub>, and the peak is missed too. Applies at the \
next Sweep; the plots' frequency axis shows the range.</p>";
const POLES_TIP: &str = "<p>The roots of m s² + c s + k in the complex plane: −ζω<sub>n</sub> ± iω<sub>d</sub>. \
Their distance from the origin is ω<sub>n</sub>, the angle from the imaginary axis is sin⁻¹ζ. The rays are ζ = \
0.05, 0.2, 0.5 and 0.8, the arc the current ω<sub>n</sub>. Drag a pole (or click where it should go) and k and c \
follow, the mass kept, while it runs. Drag one onto the real axis for critical damping, then along it to split the \
pair.</p>";
const FRF_TIP: &str = "<p>The frequency response, built by hand: each point is a steady swing the run measured at \
the drive's frequency (its amplitude over the static one, |X|k/F, or m|X|/m<sub>e</sub>e for the unbalance, and \
the phase by which it lags). Points from before a change of m, k or c are faded. <i>Show the theory</i> draws the \
curve they should lie on.</p>";
const STRIP_TIP: &str = "<p>The mass's displacement as it runs, the last 10 s, and under another damping law the \
viscous ghost's, gray. A dashed line marks where m, k, c or the law changed: the motion carries on through it. \
Paused, drag across the plot to see the mass then.</p>";
const PHASOR_TIP: &str = "<p>The driven steady state's forces as phasors, turning at the drive's frequency: the \
spring's kX, the damping's (a quarter turn ahead of the motion) and the mass's −Ω²mX, head to tail, add up to the \
drive F. At resonance the spring's and the mass's cancel, and the damping's alone meets the drive. The arc is the \
lag: the motion X = HF is the drive turned back by φ and scaled by |H|, which is all multiplying by a complex \
number does.</p>";
const ENERGY_TIP: &str = "<p>Where the energy went: what the drive and your hand put in, what the damping took \
out, what the changes cost or added (changing a spring at a stretch, capturing or dropping mass), and what's \
stored now. Put in, less taken out, with the changes, is what's stored, at every instant.</p>";
const PLANE_TIP: &str = "<p>The motion as a path in the phase plane, the last 3 s: velocity over ω<sub>n</sub> \
against displacement. Undamped it is a circle; damping winds it into a spiral, a turn a cycle.</p>";
const DRIVE_TEXTS: [(&str, &str); 2] = [
    ("Apply force", "Force on: click to stop"),
    ("Spin the unbalance", "Unbalance spinning: click to stop"),
];

pub(crate) fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.01, 1e4, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e8, 0.3, 0.0),
        _ => Grip::new("damping", 0.01, 1e6, 0.3, 0.02),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `SdofTrial`).
pub fn trial(v: &Value) -> SdofTrial {
    let n = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("{k}"));
    let model = Model::ALL
        .into_iter()
        .find(|m| format!("{m:?}").to_uppercase() == v["model"].as_str().unwrap_or_default())
        .expect("a law");
    SdofTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mass: n("mass"),
        stiffness: n("stiffness"),
        damping: n("damping"),
        model,
        friction_mm: n("friction_mm"),
        relax: n("relax"),
        ghost: v["ghost"].as_bool().unwrap_or(true),
        x0_mm: n("x0_mm"),
        drive: v["drive"].as_bool().unwrap_or(false),
        kind: if v["kind"].as_u64() == Some(1) {
            DriveKind::Unbalance
        } else {
            DriveKind::Force
        },
        amplitude: n("amplitude"),
        freq_hz: n("freq_hz"),
        tune: v["tune"].as_bool().unwrap_or(false),
        sweep: v["sweep"].as_bool().unwrap_or(false),
        sweep_from: n("sweep_from"),
        sweep_to: n("sweep_to"),
        sweep_points: v["sweep_points"].as_u64().unwrap_or(15) as usize,
        damping_only: v["damping_only"].as_bool().unwrap_or(true),
        tab: v["tab"].as_u64().unwrap_or(0) as usize,
    }
}

/// A pole being dragged: which, the other as the drag began, and the plot's range, held still under the hand.
type PoleDrag = (usize, c64, (f64, f64, f64, f64));

pub struct SdofPage {
    pub session: SdofSession,
    pub state: SdofTrial, // the controls' values: what Defaults and a practice spec would read
    opening: SdofTrial,   // the controls as the page opened, which Defaults puts back
    pub trials: Vec<SdofTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub speed: usize,
    pub theory: bool,
    pub body: BodyView,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    grip_start: f64,
    pole_drag: Option<PoleDrag>, // the pole dragged, the other as it began, the range held
    pub scrub: Option<f64>,
    error: Option<String>,
}

impl SdofPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/sdof_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<SdofTrial> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let tips = data["tips"]
            .as_object()
            .expect("tips")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let mut page = Self {
            session: SdofSession::new().expect("the default oscillator"),
            state: SdofTrial::default(),
            opening: SdofTrial::default(),
            trials,
            trial_box,
            tips,
            running: false,
            speed: 3,
            theory: false,
            body: BodyView::default(),
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            grip_start: 0.0,
            pole_drag: None,
            scrub: None,
            error: None,
        };
        page.push();
        page.opening = page.state.clone();
        page
    }

    fn tip(&self, key: &str) -> &str {
        self.tips.get(key).map_or("", String::as_str)
    }

    fn law(&self) -> bool {
        self.state.model != Model::Viscous
    }

    /// The live mass and the ghost to the controls: a live change (the motion carries on), the drive with it.
    /// The state's numbers as the boxes hold them: a Qt box rounds whatever is set into it to its decimals, so the
    /// Python runs a trial's, Tune's or a grip's value as rounded (Tune's 3.183 Hz, not 3.183099).
    fn round_to_boxes(&mut self) {
        let unbalance = self.state.kind == DriveKind::Unbalance;
        for f in Field::ALL {
            let (v, d) = (f.get(&mut self.state), f.decimals(unbalance) as i32);
            *v = (*v * 10f64.powi(d)).round() / 10f64.powi(d);
        }
    }

    pub fn push(&mut self) {
        self.round_to_boxes();
        let s = &self.state;
        let damper = (s.model != Model::Viscous).then(|| {
            format!(
                "{}, c = {}",
                sdof::short(s.model),
                fmt_with(s.damping, "N·s/m", 3, "k", "m", false)
            )
        });
        self.body.set_values(s.mass, s.stiffness, s.damping, damper);
        self.error = self.session.push(&self.state).err().map(|e| e.to_string());
    }

    /// The reader changed the system: kept as handling it (predictions follow), then pushed.
    pub fn changed(&mut self) {
        self.session.handled();
        self.push();
    }

    pub fn tune(&mut self) {
        if let Ok(o) = self.state.oscillator() {
            self.state.freq_hz = o.natural_hz(); // to the box's decimals, by `push`
            self.drive_changed(true);
        }
    }

    /// A drive field changed: a frequency the reader set stops a sweep.
    fn drive_changed(&mut self, frequency: bool) {
        if frequency && self.session.sweep.is_some() {
            self.session.stop_sweep();
        }
        self.changed();
    }

    /// A setup: the oscillator and the drive as `t` says, the run from rest, then plucked or driven (or swept).
    pub fn apply_trial(&mut self, t: &SdofTrial) {
        let mut state = SdofTrial {
            name: String::new(),
            note: String::new(),
            x0_mm: 0.0,
            sweep: false,
            tune: false,
            ..t.clone()
        };
        if t.tune {
            state.freq_hz = t.drive_freq();
        }
        self.state = state;
        self.round_to_boxes();
        let go = SdofTrial {
            x0_mm: t.x0_mm,
            sweep: t.sweep,
            ..self.state.clone()
        };
        match self.session.setup(&go) {
            Ok(go) => {
                self.push();
                self.at_rest();
                if t.x0_mm != 0.0 {
                    self.body.start_pluck(1e-3 * t.x0_mm);
                }
                if t.sweep {
                    self.start_sweep();
                }
                if go {
                    self.running = true;
                }
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn at_rest(&mut self) {
        self.arrows.reset();
        self.scrub = None;
        self.running = false;
        self.labels_at = f64::NEG_INFINITY;
    }

    pub fn start_sweep(&mut self) {
        match self.session.start_sweep(&self.state) {
            Ok(first) => {
                self.state.drive = true;
                if let Some(f) = first {
                    self.state.freq_hz = (f * 1e3).round() / 1e3;
                }
                self.push();
                self.running = true;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    /// A frame's measuring: a point lands once the driven swing is steady, and a sweep steps on.
    fn measure(&mut self) {
        let key = self.state.key();
        let Some(m) = self.session.measure(&key) else { return };
        if m.ended {
            self.session.stop_sweep();
        } else if let Some(f) = m.next_hz {
            self.state.freq_hz = (f * 1e3).round() / 1e3;
            self.push();
        }
    }

    /// Run on by `duration` s of simulated time at once (tests), in slices, measuring as the frames would.
    pub fn step(&mut self, duration: f64) {
        let end = self.session.live.t() + duration;
        while self.session.live.t() < end - 1e-9 && !self.session.held() {
            let slice = (end - self.session.live.t()).min(0.05) + 1e-12;
            self.session.advance(slice);
            self.measure();
        }
        self.check_played();
    }

    fn check_played(&mut self) {
        if let Some(at) = self.session.handled_at
            && self.session.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "fit",
            "energy.potential",
            "energy.kinetic",
            "energy.dissipated",
            "energy.friction",
            "energy.added",
            "energy.stored",
            "mode.0",
            "mode.1",
            "mode.2",
            "mode.3",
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
        let r = r.labelled_by(l.id);
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui, force: Color32) {
        ui.strong("Oscillator");
        let tips: [String; 6] =
            ["mass", "stiffness", "damping", "model", "friction_mm", "relax"].map(|k| self.tip(k).to_string());
        let mut changed = false;
        egui::Grid::new("oscillator").num_columns(2).show(ui, |ui| {
            changed |= Self::number(
                ui,
                "Mass m:",
                Field::Mass.get(&mut self.state),
                (0.01, 1e4),
                3,
                " kg",
                &tips[0],
            );
            changed |= Self::number(
                ui,
                "Stiffness k:",
                Field::Stiffness.get(&mut self.state),
                (0.01, 1e8),
                2,
                " N/m",
                &tips[1],
            );
            changed |= Self::number(
                ui,
                "Damping c:",
                Field::Damping.get(&mut self.state),
                (0.0, 1e6),
                3,
                " N·s/m",
                &tips[2],
            );
            let l = ui.label("Damper:");
            let before = self.state.model;
            let r = egui::ComboBox::from_id_salt("damper")
                .selected_text(self.state.model.name())
                .show_ui(ui, |ui| {
                    for m in Model::ALL {
                        ui.selectable_value(&mut self.state.model, m, m.name());
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips[3]);
            changed |= self.state.model != before;
            ui.end_row();
            if self.state.model == Model::Coulomb {
                changed |= Self::number(
                    ui,
                    "Friction at X:",
                    Field::FrictionMm.get(&mut self.state),
                    (0.01, 1000.0),
                    2,
                    " mm",
                    &tips[4],
                );
            }
            if self.state.model == Model::Zener {
                changed |= Self::number(
                    ui,
                    "Zener peak at:",
                    Field::Relax.get(&mut self.state),
                    (0.01, 100.0),
                    3,
                    " × fₙ",
                    &tips[5],
                );
            }
        });
        if self.law() {
            let r = ui.checkbox(&mut self.state.ghost, "Viscous ghost beside it (gray)");
            rich::tip(r, self.tip("ghost"));
        }
        if changed {
            self.changed();
        }
        if let Ok(info) = self.state.info() {
            rich::label(ui, &info, true);
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
        }
        ui.separator();

        ui.strong("Drive");
        let unbalance = self.state.kind == DriveKind::Unbalance;
        let tips: [String; 4] = ["kind", "amplitude", "freq", "drive"].map(|k| self.tip(k).to_string());
        let (mut drive, mut freq) = (false, false);
        egui::Grid::new("drive").num_columns(2).show(ui, |ui| {
            let l = ui.label("Input:");
            let before = self.state.kind;
            let r = egui::ComboBox::from_id_salt("input")
                .selected_text(if unbalance {
                    "Rotating unbalance"
                } else {
                    "Force F sin Ωt"
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.state.kind, DriveKind::Force, "Force F sin Ωt");
                    ui.selectable_value(&mut self.state.kind, DriveKind::Unbalance, "Rotating unbalance");
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips[0]);
            drive |= self.state.kind != before;
            ui.end_row();
            let (name, unit, digits) = if unbalance {
                ("Unbalance mₑe:", " kg·m", 6)
            } else {
                ("Force F:", " N", 4)
            };
            drive |= Self::number(
                ui,
                name,
                Field::Amplitude.get(&mut self.state),
                (0.0, 1e6),
                digits,
                unit,
                &tips[1],
            );
            freq = Self::number(
                ui,
                "Frequency:",
                Field::Freq.get(&mut self.state),
                (0.01, 1e4),
                3,
                " Hz",
                &tips[2],
            );
        });
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Tune to fₙ")
                .on_hover_text("Set the drive's frequency to the natural frequency.")
                .clicked()
            {
                self.tune();
            }
            let (off, on) = DRIVE_TEXTS[usize::from(unbalance)];
            let r = action_toggle(ui, &mut self.state.drive, off, on, force);
            drive |= r.changed();
            rich::tip(r, &tips[3]);
        });
        if drive || freq {
            self.drive_changed(freq);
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
                Run::StartPlacing(..) => self.running = false,
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center: the body, the run, the time plots

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self
            .scrub
            .filter(|t| *t < self.session.live.t() - 1e-9)
            .map(|t| self.session.scrub(t, self.state.ghosted()));
        let live = &self.session.live;
        let (x, v, f, t) = match &scrubbed {
            Some(s) => (s.x, s.v, s.f, s.t),
            None => (live.x(), live.v(), live.force_now(), live.t()),
        };
        let ghost = if self.state.ghosted() {
            scrubbed.as_ref().map_or(Some(self.session.ghost.x()), |s| s.ghost)
        } else {
            None
        };
        // the body's scale: the swing of the last few seconds
        let r = &live.record;
        let from = r.t.partition_point(|s| *s < t - PEAK_SECONDS);
        let mut peak =
            r.t.iter()
                .zip(&r.rows)
                .skip(from)
                .take_while(|(s, _)| **s <= t)
                .map(|(_, row)| row[X].abs())
                .fold(0.0, f64::max);
        if let Some(h) = live.held {
            peak = peak.max(h.abs());
        }
        // as it runs; paused, at once to the swing at the scrub (the Python's Pause shows its scrub at the end,
        // which fits it); a repaint at rest leaves it be
        if self.running || self.scrub.is_some() {
            self.body.fit(peak, !self.running);
        }
        let p = live.params;
        let also = Also {
            drive: f,
            friction: (p.friction > 0.0).then(|| live.friction_force()),
            hand: live.held.map(|h| p.stiffness * h),
            arm: p.has_arm().then(|| live.arm_force()),
            ground: 0.0,
        };
        let fb: FreeBody = one_mass(p.stiffness, p.damping, x, v, also, Some((&mut self.arrows, t)));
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
        let height = (ui.available_height() * 0.34).clamp(150.0, 260.0);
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
                        self.body.ui(ui, height, x, ghost, &body_paint)
                    })
                    .inner;
                // the faint line between the two panes, as the Python's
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
            // named as the Python's box (its label has the colon)
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            let clock = match &scrubbed {
                Some(s) => s.clock.clone(),
                None => format!("t = {} s", number(self.session.live.t(), 4)),
            };
            ui.label(clock);
        });
        self.time_plots(ui, paint, scrubbed.map(|s| s.t));
        let readout = self.readout();
        rich::label(ui, &readout.0, false);
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    let x = self.session.grab();
                    self.body.start_pluck(x);
                }
                Did::Pulled(x) => self.session.pull(x),
                Did::LetGo => {
                    self.session.let_go();
                    self.running = true;
                }
                Did::GripTaken(name) => {
                    self.grip_start = *Field::named(name).get(&mut self.state);
                }
                Did::GripMoved(name, distance) => {
                    *Field::named(name).get(&mut self.state) = grip(name).dragged(self.grip_start, distance);
                    self.changed();
                }
            }
        }
    }

    fn time_plots(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.session.live;
        let end = live.t();
        let from = live.record.window_start(STRIP_SECONDS);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let xs = live.record.column(X, from);
        let fs = live.record.column(F, from);
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits()
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let ghost = self.state.ghosted().then(|| {
            let g = &self.session.ghost.record;
            let from = g.window_start(STRIP_SECONDS);
            Curve::new(g.t.range(from..).copied().collect(), g.column(X, from))
        });
        let peaks = self.readout().1;
        let placing = self.trial_box.placing.and_then(|_| self.placement_span());
        let guessed = self.trial_box.guessed;
        let lin = (false, false);
        let h = ((ui.available_height() - 140.0) * 0.62).clamp(110.0, 220.0);
        let mut plot = still(ui, "strip", h, "Time (s)", "Displacement x (m)");
        if let Some(span) = placing {
            plot = plot.with(|p| p.include_y(span.0).include_y(span.1));
        }
        let x_curve = Curve::new(t.clone(), xs);
        let scrub_at = scrubbed.or(self.scrub);
        let response = plot.show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            if let Some((lo, hi)) = placing {
                p.set_plot_bounds_y(lo..=hi); // the curves hidden while the reader guesses
            } else {
                if let Some(g) = &ghost {
                    p.line(line("viscous ghost", g, paint("grey"), 1.5, lin));
                }
                p.line(line("x", &x_curve, paint("mass.0"), 2.0, lin));
                p.points(dots("peaks", &peaks, paint("force"), 3.0, true, lin));
            }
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
        let r = rich::tip(response.response.clone(), STRIP_TIP);
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        let (pointer, pressed) = response.inner;
        if pressed && let Some(at) = pointer {
            if self.trial_box.placing.is_some() {
                let (lo, hi) = placing.unwrap_or((0.0, 1.0));
                self.trial_box.placing = Some(at.y.clamp(lo, hi));
            } else if !self.running && !self.session.live.record.is_empty() {
                let first = self.session.live.record.t.front().copied().unwrap_or(0.0);
                self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
            }
        }
        let _ = r;
        let force = Curve::new(t, fs);
        let response = still(ui, "force", (h * 0.5).max(70.0), "Time (s)", "Drive f (N)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.line(line("f", &force, paint("force"), 1.5, lin));
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                );
            }
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
    }

    fn placement_span(&self) -> Option<(f64, f64)> {
        let i = self.trial_box.asking?;
        match &self.trial_box.asks[i] {
            Some(Ask::Placement { span, .. }) => Some(*span),
            _ => None,
        }
    }

    /// The readout under the time plots, and the peaks it measured from (marked on the strip).
    pub fn readout(&self) -> (String, Curve) {
        let live = &self.session.live;
        if let Some(h) = live.held {
            return (
                format!(
                    "Held at x = {}: let go to pluck it.",
                    fmt_with(h, "m", 3, "", "n", false)
                ),
                Curve::empty(),
            );
        }
        if live.drive.on {
            let f = live.drive.freq_hz;
            let points = self.session.recorder.current(&self.state.key());
            let text = match points.iter().rev().find(|p| (p.freq_hz - f).abs() <= 1e-6 * f) {
                Some(p) => {
                    let x = p.response.norm() * live.drive.force();
                    let lag = (-p.response.im.atan2(p.response.re).to_degrees()).rem_euclid(360.0);
                    format!(
                        "Steady at {} Hz: x swings ±{}, lagging the drive by {}°.",
                        number(f, 3),
                        fmt_with(x, "m", 3, "", "n", false),
                        number(lag, 3)
                    )
                }
                None => format!("Driven at {} Hz: waiting for the swing to settle…", number(f, 3)),
            };
            return (text, Curve::empty());
        }
        let r = &live.record;
        let from = r.t.partition_point(|s| *s < live.changed_at);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let x = r.column(X, from);
        let pluck = "Pluck the mass: drag it sideways and let go.";
        if self.state.model == Model::Coulomb && self.state.damping > 0.0 {
            let still = !t.is_empty() && live.v() == 0.0 && live.params.friction > 0.0;
            let text = if t.is_empty() {
                String::new()
            } else {
                damping::decay_readout(&self.state, &t, &x, still).unwrap_or_default()
            };
            let text = if text.is_empty() && t.len() < 2 {
                pluck.into()
            } else {
                text
            };
            return (text, Curve::empty());
        }
        match ring_down(&t, &x) {
            Some(d) => (d.text, Curve::new(d.times, d.heights)),
            None => (if t.len() < 2 { pluck.into() } else { String::new() }, Curve::empty()),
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
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match self.state.tab {
            TAB_ENERGY => self.energy_tab(ui, paint),
            TAB_FRF => self.frf_tab(ui, paint),
            TAB_LOOP => self.loop_tab(ui, paint),
            TAB_POLES => self.poles_tab(ui, paint),
            _ => {
                rich::label(ui, "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>", false);
            }
        });
    }

    fn energy_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = &self.session.live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let rows: Vec<Row> = r.rows.range(from..).copied().collect();
        let e = energy_view(&t, &rows);
        let empty = Vec::new();
        let ys = |pick: fn(&EnergyView) -> &Vec<f64>| e.as_ref().map_or(&empty, pick);
        // the Python's order, its legend's too
        let curves = [
            ("put in", ys(|e| &e.put_in), "force"),
            ("taken out", ys(|e| &e.taken_out), "energy.dissipated"),
            ("the changes", ys(|e| &e.changes), "energy.added"),
            ("stored", ys(|e| &e.stored), "energy.stored"),
        ];
        let times = e.as_ref().map_or(&empty, |e| &e.t);
        let response = still(ui, "energy", 200.0, "Time (s)", "Energy (J)")
            .legend()
            .show(ui, |p| {
                for (name, y, role) in curves {
                    p.line(line(
                        name,
                        &Curve::new(times.clone(), y.clone()),
                        paint(role),
                        2.0,
                        (false, false),
                    ));
                }
            });
        rich::tip(response.response, ENERGY_TIP);
        let Some(e) = e else {
            ui.label("Start it, or pluck the mass, to see where the energy goes.");
            return;
        };
        egui::Grid::new("ledger").num_columns(2).show(ui, |ui| {
            for row in e.rows.iter().filter(|r| r.value != 0.0 || r.name.starts_with("Stored")) {
                ui.label(crate::rich::ledger_name(ui, &row.name, paint(&row.role)));
                ui.label(fmt_with(row.value, "J", 3, "k", "n", false));
                ui.end_row();
            }
        });
        rich::label(ui, &e.text, false);
    }

    fn frf_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let mut sweeping = self.session.sweep.is_some();
            let r = action_toggle(ui, &mut sweeping, "Sweep", "Sweeping: click to stop", paint("force"));
            if r.changed() {
                if sweeping {
                    self.start_sweep();
                } else {
                    self.session.stop_sweep();
                }
            }
            r.on_hover_text("Step the drive through frequencies across the resonance, dwelling at each until its point lands. Press again to stop.");
            for (name, value, lo) in [("Sweep from", 0usize, 0.01), ("Sweep to", 1, 0.01)] {
                ui.label(if value == 0 { "from" } else { "to" });
                let v = if value == 0 { &mut self.state.sweep_from } else { &mut self.state.sweep_to };
                let r = ui.add(egui::DragValue::new(v)
                        .range(lo..=100.0)
                        .speed(0.01)
                        .max_decimals(2)
                        .custom_formatter(|v, _| box_text(v, 2))
                        .custom_parser(box_number)
                        .suffix(" × fₙ"));
                let r = r.on_hover_ui(|ui| {
                    rich::label(ui, SWEEP_TIP, false);
                });
                accessible(&r, name);
            }
            let r = ui.add(egui::DragValue::new(&mut self.state.sweep_points).range(3..=60));
            accessible(&r, "Sweep points");
            ui.label("points");
            if ui.button("Clear points").on_hover_text("Forget the measured points.").clicked() {
                self.session.recorder.clear();
            }
            ui.checkbox(&mut self.theory, "Show the theory").on_hover_text("Draw the curves the points should lie on, and the half-power band.");
        });
        let key = self.state.key();
        let (current, earlier) = (self.session.recorder.current(&key), self.session.recorder.earlier(&key));
        let Ok(v) = self.state.frf_view(&current, &earlier, self.theory) else {
            return;
        };
        let ll = (true, true);
        let (lx, ly) = (
            (v.x_span.0.log10(), v.x_span.1.log10()),
            (v.y_span.0.log10(), v.y_span.1.log10()),
        );
        let fn_ = v.natural_hz.log10();
        let response = still(ui, "magnitude", 150.0, "Frequency (Hz)", &v.amplification)
            .logs(true, true)
            .show(ui, |p| {
                p.set_plot_bounds_x(lx.0..=lx.1);
                p.set_plot_bounds_y(ly.0..=ly.1);
                if let Some((a, b)) = v.band {
                    let (a, b) = (a.log10(), b.log10());
                    p.polygon(
                        Polygon::new(
                            "half-power band",
                            PlotPoints::from(vec![[a, ly.0], [b, ly.0], [b, ly.1], [a, ly.1]]),
                        )
                        .fill_color(paint("fit").gamma_multiply(0.18))
                        .stroke(egui::Stroke::new(1.0, paint("fit"))),
                    );
                }
                p.vline(
                    VLine::new("fn", fn_)
                        .color(paint("muted"))
                        .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                );
                p.line(dashed("viscous ghost", &v.ghost, paint("grey"), 1.0, ll));
                p.line(line("theory", &v.theory, paint("strong"), 1.5, ll));
                p.points(dots("earlier", &v.earlier, paint("grey"), 3.0, false, ll));
                p.line(line("joined", &v.joined, paint("mass.0"), 1.5, ll));
                p.points(dots("points", &v.points, paint("mass.0"), 4.0, true, ll));
                p.points(dots("drive", &v.drive, paint("force"), 6.0, false, ll));
            });
        rich::tip(response.response, FRF_TIP);
        let lin_y = (true, false);
        let response = still(ui, "lag", 100.0, "Frequency (Hz)", "Lag (°)")
            .logs(true, false)
            .y_ticks(&[0.0, 45.0, 90.0, 135.0, 180.0])
            .show(ui, |p| {
                p.set_plot_bounds_x(lx.0..=lx.1);
                p.set_plot_bounds_y(-9.0..=189.0);
                p.vline(
                    VLine::new("fn", fn_)
                        .color(paint("muted"))
                        .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                );
                p.line(line("theory", &v.theory_lag, paint("strong"), 1.5, lin_y));
                p.points(dots("earlier", &v.earlier_lags, paint("grey"), 3.0, false, lin_y));
                p.line(line("joined", &v.joined_lag, paint("mass.0"), 1.5, lin_y));
                p.points(dots("points", &v.lags, paint("mass.0"), 4.0, true, lin_y));
                p.points(dots("drive", &v.drive_lag, paint("force"), 6.0, false, lin_y));
            });
        rich::tip(response.response, FRF_TIP);
        let phasors = damping::phasors(&self.state, self.session.live.t()).unwrap_or_default();
        let turn = damping::turn(&self.state, self.session.live.t()).ok().flatten();
        let lin = (false, false);
        ui.columns(2, |cols| {
            let response = still(&cols[0], "nyquist", 140.0, "Re H (m/N)", "Im H (m/N)")
                .with(|p| p.data_aspect(1.0))
                .show(&mut cols[0], |p| {
                    p.line(line("theory", &v.nyquist_theory, paint("strong"), 1.5, lin));
                    p.line(line("joined", &v.joined_nyquist, paint("mass.0"), 1.5, lin));
                    p.points(dots("points", &v.nyquist, paint("mass.0"), 4.0, true, lin));
                });
            rich::tip(response.response, FRF_TIP);
            let response = still(&cols[1], "phasors", 140.0, "Real (N)", "Imaginary (N)")
                .with(|p| p.data_aspect(1.0))
                .show(&mut cols[1], |p| {
                    for ph in phasors.iter().filter(|ph| {
                        [ph.start.0, ph.start.1, ph.end.0, ph.end.1]
                            .iter()
                            .all(|v| v.is_finite())
                    }) {
                        p.line(
                            Line::new(
                                ph.name.clone(),
                                PlotPoints::from(vec![[ph.start.0, ph.start.1], [ph.end.0, ph.end.1]]),
                            )
                            .color(paint(&ph.role))
                            .width(3.0),
                        );
                    }
                    if let Some(t) = &turn {
                        p.line(line("lag", &t.arc, paint("grey"), 1.5, lin));
                    }
                });
            rich::tip(response.response, PHASOR_TIP);
        });
        if let Some(t) = &turn {
            rich::label(ui, &t.note, true);
        }
        rich::label(ui, &v.note, true);
    }

    fn loop_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = ui.checkbox(
            &mut self.state.damping_only,
            "Damping force alone (untick to add the spring's kx)",
        );
        rich::tip(r, self.tip("damping_only"));
        let live = &self.session.live;
        let period = if live.drive.on {
            Some(1.0 / live.drive.freq_hz)
        } else if live.record.len() >= 2 {
            self.state.oscillator().ok().map(|o| 1.0 / o.natural_hz())
        } else {
            None
        };
        let from = live.record.window_start(period.map_or(1.0, |p| 1.1 * p));
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let (x, v, f) = (
            live.record.column(X, from),
            live.record.column(V, from),
            live.record.column(F, from),
        );
        let lin = (false, false);
        if let Ok(l) = damping::loop_view(&self.state, &t, &x, &v, &f, period) {
            still(ui, "loop", 190.0, "Displacement x (m)", &format!("{} (N)", l.axis))
                .legend()
                .show(ui, |p| {
                    // every law in the legend, drawn or not, as the Python's items
                    let none = Curve::empty();
                    for m in Model::ALL {
                        let c = l.theory.iter().find(|(law, _)| *law == m).map_or(&none, |(_, c)| c);
                        p.line(line(sdof::short(m), c, paint(law_role(m)), 1.5, lin));
                    }
                    p.line(dashed("", &l.spring, paint("grey"), 1.0, lin)); // kx: in no legend, as the Python's
                    p.line(line("This run", &l.live, paint("mass.0"), 2.5, lin));
                });
            rich::label(ui, &l.note, true);
        }
        if let Ok(loss) = damping::loss_view(&self.state) {
            let ll = (true, true);
            still(ui, "loss", 130.0, "Frequency / fₙ", "Loss factor η")
                .logs(true, true)
                .legend()
                .show(ui, |p| {
                    for (m, c) in &loss.loss {
                        p.line(line(sdof::short(*m), c, paint(law_role(*m)), 1.5, ll));
                    }
                    if let Some(now) = loss.now {
                        // the drive: in no legend, as the Python's
                        p.vline(VLine::new("", now.log10()).color(paint("force")));
                    }
                });
        }
    }

    fn poles_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let p = self.state.viscous();
        let Ok(pv) = poles_view(&p, self.state.model) else {
            return;
        };
        let reach = 1.15
            * pv.poles
                .x
                .iter()
                .chain(&pv.poles.y)
                .fold(1e-6_f64, |m, v| m.max(v.abs()));
        let range = self.pole_drag.map_or((-reach, 0.1 * reach, -reach, reach), |d| d.2);
        let lin = (false, false);
        let response = still(ui, "poles", 200.0, "Real part (1/s)", "Imaginary part (rad/s)")
            .with(|p| p.data_aspect(1.0))
            .show(ui, |plot| {
                plot.set_plot_bounds_x(range.0..=range.1);
                plot.set_plot_bounds_y(range.2..=range.3);
                for ray in &pv.rays {
                    plot.line(dashed("ζ", ray, paint("faint"), 1.0, lin));
                }
                plot.line(line("ωₙ", &pv.arc, paint("faint"), 1.0, lin));
                plot.points(
                    Points::new("poles", plots::points(&pv.poles, false, false))
                        .color(paint("force"))
                        .radius(7.0) // the Python's DragPoint, 14 px across
                        .filled(true)
                        .shape(egui_plot::MarkerShape::Circle),
                );
                let r = plot.response();
                let screen = |i: usize| plot.screen_from_plot(egui_plot::PlotPoint::new(pv.poles.x[i], pv.poles.y[i]));
                let near = r
                    .interact_pointer_pos()
                    .and_then(|at| (0..2).find(|&i| screen(i).distance(at) < 14.0));
                (
                    plot.pointer_coordinate(),
                    r.drag_started(),
                    r.dragged(),
                    r.drag_stopped(),
                    r.clicked(),
                    near,
                )
            });
        rich::tip(response.response.clone(), POLES_TIP);
        let (at, started, dragged, stopped, clicked, near) = response.inner;
        if started && let Some(i) = near {
            let other = self.state.oscillator().map(|o| o.poles()[1 - i]).unwrap_or_default();
            self.pole_drag = Some((i, other, range));
        }
        if (dragged || started)
            && let (Some((_, held, r)), Some(at)) = (self.pole_drag, at)
        {
            let (k, c) = pole_drag(&p, at.x, at.y, held, (r.1 - r.0, r.3 - r.2));
            self.set_k_c(k, c);
        } else if clicked
            && let Some(at) = at
            && at.x < 0.0
            && at.y.abs() > 0.0
        {
            let (k, c) = pole_pair(p.mass, at.x, at.y.abs());
            self.set_k_c(k, c);
        }
        if stopped {
            self.pole_drag = None;
        }
        rich::label(ui, &pv.note, true);
        let r = &self.session.live.record;
        let from = r.window_start(PHASE_SECONDS);
        if let Ok(o) = self.state.oscillator() {
            let curve = sdof::phase_plane(&r.column(X, from), &r.column(V, from), o.omega_n());
            let now = Curve::point(self.session.live.x(), self.session.live.v() / o.omega_n());
            let response = still(ui, "plane", 190.0, "Displacement (m)", "Velocity / ωₙ (m)")
                .with(|p| p.data_aspect(1.0))
                .show(ui, |p| {
                    p.line(line("path", &curve, paint("mass.0"), 1.5, lin));
                    p.points(dots("now", &now, paint("mass.0"), 5.0, true, lin));
                });
            rich::tip(response.response, PLANE_TIP);
        }
    }

    pub fn set_k_c(&mut self, k: f64, c: f64) {
        self.state.stiffness = k.clamp(0.01, 1e8);
        self.state.damping = c.clamp(0.0, 1e6);
        self.changed();
    }
}

impl Default for SdofPage {
    fn default() -> Self {
        Self::new()
    }
}

/// A playback speed as its box shows it ("0.25×"); the other live pages' boxes too.
pub(crate) fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

fn accessible(r: &egui::Response, name: &str) {
    let name = name.to_string();
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
}

/// A number control's field in the state.
#[derive(Clone, Copy)]
enum Field {
    Mass,
    Stiffness,
    Damping,
    FrictionMm,
    Relax,
    Amplitude,
    Freq,
}

impl Field {
    const ALL: [Field; 7] = [
        Field::Mass,
        Field::Stiffness,
        Field::Damping,
        Field::FrictionMm,
        Field::Relax,
        Field::Amplitude,
        Field::Freq,
    ];

    /// Its box's decimals, the Python's.
    fn decimals(self, unbalance: bool) -> usize {
        match self {
            Field::Stiffness | Field::FrictionMm => 2,
            Field::Amplitude if unbalance => 6,
            Field::Amplitude => 4,
            _ => 3,
        }
    }

    fn named(name: &str) -> Self {
        match name {
            "mass" => Field::Mass,
            "stiffness" => Field::Stiffness,
            _ => Field::Damping,
        }
    }

    fn get(self, s: &mut SdofTrial) -> &mut f64 {
        match self {
            Field::Mass => &mut s.mass,
            Field::Stiffness => &mut s.stiffness,
            Field::Damping => &mut s.damping,
            Field::FrictionMm => &mut s.friction_mm,
            Field::Relax => &mut s.relax,
            Field::Amplitude => &mut s.amplitude,
            Field::Freq => &mut s.freq_hz,
        }
    }
}

impl Page for SdofPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        // paused after it ran, the scrub at the end (at rest at t = 0 there's nothing to scrub)
        let t = self.session.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn started(&self) -> bool {
        self.session.live.t() > 0.0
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
            .downcast_ref::<SdofTrial>()
            .expect("the Single oscillator's setup is a trial");
        self.apply_trial(t);
    }

    fn defaults(&mut self) {
        let setup = SdofTrial {
            tab: self.state.tab,
            ..self.opening.clone()
        };
        self.pole_drag = None;
        self.error = None;
        self.apply_trial(&setup);
        self.trial_box.unpick();
    }

    fn reset(&mut self) {
        self.session.reset();
        self.at_rest();
        if let Some(f) = self.session.sweep.as_ref().and_then(|s| s.frequency()) {
            self.state.freq_hz = (f * 1e3).round() / 1e3;
            self.push();
        }
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.session.live.t(), SPEEDS[self.speed]))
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
        crate::timing::stepping(|| self.session.advance(dt * SPEEDS[self.speed]));
        self.measure();
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("sdof controls")
            .resizable(true)
            .default_size(255.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, paint("force")));
            });
        present::right("sdof tabs")
            .resizable(true)
            .default_size(390.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
        let _ = TAB_THEORY;
    }
}
