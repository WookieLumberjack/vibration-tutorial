//! The Single oscillator page in egui: the controls, the body (grab the mass and let go), its free-body diagram,
//! and the time histories, all redrawn each frame from `spike_core`'s live oscillator.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints, VLine};
use spike_core::oscillator::{self as osc, Drive, Oscillator, Params};

const WINDOW_S: f64 = 10.0; // the time histories' span
const CAPACITY: usize = 16_384; // samples kept: over 10 s at 1024 a second
const SHOWN_M: f32 = 0.08; // the body's view spans ±8 cm
const HISTORY: usize = 240; // frames the timings keep

struct Trial {
    name: &'static str,
    about: &'static str,
    params: Params,
    drive: Drive,
    pluck_m: f64,
}

const TRIALS: [Trial; 3] = [
    Trial {
        name: "Pluck it",
        about: "Pulled 5 cm and let go: it rings at its natural frequency and dies away as ζ says.",
        params: Params { mass: 1.0, stiffness: 400.0, damping: 2.0 },
        drive: Drive { on: false, amplitude: 1.0, freq_hz: 3.0 },
        pluck_m: 0.05,
    },
    Trial {
        name: "Drive it near resonance",
        about: "A 2 N force at 3.2 Hz, just over fₙ: watch the swing build, and the work the drive does.",
        params: Params { mass: 1.0, stiffness: 400.0, damping: 2.0 },
        drive: Drive { on: true, amplitude: 2.0, freq_hz: 3.2 },
        pluck_m: 0.0,
    },
    Trial {
        name: "Light damping",
        about: "c = 0.5 N·s/m: a long ring. Change k while it rings and the books keep each jump.",
        params: Params { mass: 1.0, stiffness: 400.0, damping: 0.5 },
        drive: Drive { on: false, amplitude: 1.0, freq_hz: 3.0 },
        pluck_m: 0.04,
    },
];

/// The frame timings: wall time between frames, and the CPU time eframe measured for the last one.
#[derive(Default)]
pub struct Timings {
    pub frame_s: std::collections::VecDeque<f64>,
    pub cpu_s: std::collections::VecDeque<f64>,
    pub all_frame_s: Vec<f64>,
    pub all_cpu_s: Vec<f64>,
    last: Option<f64>,
}

impl Timings {
    fn tick(&mut self, now: f64, cpu: Option<f32>) {
        if let Some(last) = self.last {
            push(&mut self.frame_s, now - last);
            self.all_frame_s.push(now - last);
        }
        if let Some(c) = cpu {
            push(&mut self.cpu_s, c as f64);
            self.all_cpu_s.push(c as f64);
        }
        self.last = Some(now);
    }
}

fn push(q: &mut std::collections::VecDeque<f64>, v: f64) {
    if q.len() == HISTORY {
        q.pop_front();
    }
    q.push_back(v);
}

/// The timings as JSON: frames, the median frame rate, frame and CPU times (ms) at the median and the 95th centile.
pub fn report(frames: &[f64], cpu: &[f64]) -> String {
    let pct = |v: &[f64], q: f64| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            f64::NAN
        } else {
            v[((v.len() - 1) as f64 * q) as usize]
        }
    };
    format!(
        "{{\"frames\": {}, \"fps_median\": {:.1}, \"frame_ms_median\": {:.3}, \"frame_ms_p95\": {:.3}, \
         \"cpu_ms_median\": {:.3}, \"cpu_ms_p95\": {:.3}}}",
        frames.len(),
        1.0 / pct(frames, 0.5),
        1e3 * pct(frames, 0.5),
        1e3 * pct(frames, 0.95),
        1e3 * pct(cpu, 0.5),
        1e3 * pct(cpu, 0.95)
    )
}

pub fn median(v: impl IntoIterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = v.into_iter().collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A scripted run for the timings (`SPIKE_BENCH`): plucked, then driven, the spring changed every 3 s.
pub struct Bench {
    pub seconds: f64,
    started: Option<f64>,
    stiffened: u32,
}

impl Bench {
    pub fn new(seconds: f64) -> Self {
        Self {
            seconds,
            started: None,
            stiffened: 0,
        }
    }
}

/// The app's own fonts (`src/vib_tutorial/fonts`): IBM Plex Sans for the text, STIX Two for what it lacks.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let faces: [(&str, &'static [u8]); 2] = [
        (
            "plex",
            include_bytes!("../../../src/vib_tutorial/fonts/IBMPlexSans-Regular.otf"),
        ),
        (
            "stix",
            include_bytes!("../../../src/vib_tutorial/fonts/STIXTwoText-Regular.otf"),
        ),
    ];
    for (i, (name, bytes)) in faces.into_iter().enumerate() {
        fonts.font_data.insert(
            name.into(),
            std::sync::Arc::new(egui::FontData::from_static(bytes)),
        );
        let family = fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default();
        family.insert(i, name.into());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push(name.into());
    }
    ctx.set_fonts(fonts);
}

pub struct SdofApp {
    osc: Oscillator,
    running: bool,
    trial: usize,
    notes_url: Option<String>,
    pub timings: Timings,
    pub bench: Option<Bench>,
}

impl SdofApp {
    pub fn new(notes_url: Option<String>, bench: Option<Bench>) -> Self {
        let mut app = Self {
            osc: Oscillator::new(Params::default(), CAPACITY),
            running: false,
            trial: 0,
            notes_url,
            timings: Timings::default(),
            bench,
        };
        if app.bench.is_some() {
            app.osc.hold(0.05);
            app.osc.let_go();
            app.running = true;
        }
        app
    }

    fn apply_trial(&mut self, i: usize) {
        let t = &TRIALS[i];
        self.trial = i;
        self.osc.set_params(t.params);
        self.osc.set_drive(t.drive);
        self.osc.reset();
        if t.pluck_m != 0.0 {
            self.osc.hold(t.pluck_m);
            self.osc.let_go();
        }
        self.running = true; // a trial starts it
    }

    fn script(&mut self, now: f64) -> bool {
        let Some(b) = self.bench.as_mut() else {
            return false;
        };
        let t0 = *b.started.get_or_insert(now);
        let into = now - t0;
        if into > 2.0 && !self.osc.drive.on {
            self.osc.set_drive(Drive {
                on: true,
                amplitude: 2.0,
                freq_hz: 3.2,
            });
        }
        let due = (into / 3.0) as u32;
        if due > b.stiffened {
            b.stiffened = due;
            let k = if due % 2 == 1 { 600.0 } else { 400.0 };
            self.osc.set_params(Params {
                stiffness: k,
                ..self.osc.params
            });
        }
        into >= b.seconds
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Single oscillator");
        ui.label(
            egui::RichText::new("The spike's page: a mass, a spring and a damper, live.").weak(),
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let label = if self.running { "Pause" } else { "Start" };
            if ui.button(label).on_hover_text("Space").clicked() {
                self.running = !self.running;
            }
            if ui.button("Reset").clicked() {
                self.osc.reset();
                self.running = false;
            }
        });
        if ui.input(|i| i.key_pressed(egui::Key::Space)) {
            self.running = !self.running;
        }
        ui.add_space(8.0);
        ui.strong("The system");
        let mut p = self.osc.params;
        egui::Grid::new("system").num_columns(2).show(ui, |ui| {
            ui.label("Mass m (kg)");
            ui.add(
                egui::DragValue::new(&mut p.mass)
                    .range(0.1..=10.0)
                    .speed(0.02),
            );
            ui.end_row();
            ui.label("Stiffness k (N/m)");
            ui.add(
                egui::DragValue::new(&mut p.stiffness)
                    .range(10.0..=5000.0)
                    .speed(2.0),
            );
            ui.end_row();
            ui.label("Damping c (N·s/m)");
            ui.add(
                egui::DragValue::new(&mut p.damping)
                    .range(0.0..=100.0)
                    .speed(0.05),
            );
            ui.end_row();
        });
        self.osc.set_params(p); // live: the motion carries on by the physics
        ui.label(subscripted(
            ui,
            &[
                ("f", false),
                ("n", true),
                (
                    &format!(" = {:.3} Hz    ζ = {:.4}", p.natural_hz(), p.zeta()),
                    false,
                ),
            ],
        ));
        ui.add_space(8.0);
        ui.strong("The drive");
        let mut d = self.osc.drive;
        ui.checkbox(&mut d.on, "A harmonic force on the mass");
        egui::Grid::new("drive").num_columns(2).show(ui, |ui| {
            ui.label("Amplitude (N)");
            ui.add(
                egui::DragValue::new(&mut d.amplitude)
                    .range(0.0..=20.0)
                    .speed(0.05),
            );
            ui.end_row();
            ui.label("Frequency (Hz)");
            ui.add(
                egui::DragValue::new(&mut d.freq_hz)
                    .range(0.1..=20.0)
                    .speed(0.01),
            );
            ui.end_row();
        });
        self.osc.set_drive(d);
        ui.add_space(8.0);
        ui.strong("Things to try");
        let mut chosen = None;
        egui::ComboBox::from_id_salt("trials")
            .selected_text(TRIALS[self.trial].name)
            .show_ui(ui, |ui| {
                for (i, t) in TRIALS.iter().enumerate() {
                    if ui.selectable_label(i == self.trial, t.name).clicked() {
                        chosen = Some(i);
                    }
                }
            });
        ui.label(egui::RichText::new(TRIALS[self.trial].about).weak());
        if ui.button("Try it").clicked() {
            chosen = Some(self.trial);
        }
        if let Some(i) = chosen {
            self.apply_trial(i);
        }
        ui.add_space(8.0);
        if let Some(url) = &self.notes_url {
            if ui
                .button("The notes")
                .on_hover_text("The notes, as exported HTML")
                .clicked()
            {
                open_notes(ui.ctx(), url);
            }
        }
        ui.add_space(8.0);
        let b = &self.osc.books;
        ui.strong("Energy (mJ)");
        ui.monospace(format!(
            "stored     {:8.2}\nadded      {:8.2}\nwork in    {:8.2}\ndissipated {:8.2}",
            1e3 * (self.osc.kinetic() + self.osc.potential()),
            1e3 * b.added,
            1e3 * b.work,
            1e3 * b.dissipated
        ));
    }

    /// The body: a wall, the spring and damper, the mass at x; drag the mass to hold it, let go to release.
    fn body(&mut self, ui: &mut egui::Ui) {
        let (rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 170.0), Sense::hover());
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals().clone();
        let ink = visuals.text_color();
        let fbd_w = 340.0f32.min(rect.width() * 0.45);
        let body = Rect::from_min_max(rect.min, Pos2::new(rect.max.x - fbd_w, rect.max.y));
        let wall_x = body.min.x + 20.0;
        let rest_x = body.center().x;
        let scale = (body.width() * 0.3) / SHOWN_M;
        let x = self.osc.x as f32;
        let mass_w = 70.0;
        let cx = rest_x + x * scale;
        let mass = Rect::from_center_size(Pos2::new(cx, body.center().y), Vec2::new(mass_w, 60.0));
        let stroke = Stroke::new(1.5, ink);
        painter.line_segment(
            [
                Pos2::new(wall_x, body.min.y + 25.0),
                Pos2::new(wall_x, body.max.y - 25.0),
            ],
            stroke,
        );
        for i in 0..8 {
            let y = body.min.y + 30.0 + i as f32 * 15.0;
            painter.line_segment(
                [Pos2::new(wall_x, y), Pos2::new(wall_x - 8.0, y + 8.0)],
                stroke,
            );
        }
        // the spring, a zigzag from the wall to the mass, above the middle
        let ys = mass.center().y - 14.0;
        let (a, b) = (wall_x, mass.min.x);
        let mut pts = vec![Pos2::new(a, ys), Pos2::new(a + 10.0, ys)];
        let coils = 10;
        for i in 0..coils {
            let f = (i as f32 + 0.5) / coils as f32;
            let yy = ys + if i % 2 == 0 { -9.0 } else { 9.0 };
            pts.push(Pos2::new(a + 10.0 + f * (b - a - 20.0), yy));
        }
        pts.extend([Pos2::new(b - 10.0, ys), Pos2::new(b, ys)]);
        painter.add(Shape::line(pts, stroke));
        // the damper, a piston below the middle
        let yd = mass.center().y + 16.0;
        let mid = 0.5 * (a + b);
        painter.line_segment([Pos2::new(a, yd), Pos2::new(mid, yd)], stroke);
        painter.line_segment([Pos2::new(mid, yd - 8.0), Pos2::new(mid, yd + 8.0)], stroke);
        let pot = mid - 6.0;
        painter.line_segment(
            [Pos2::new(pot, yd - 10.0), Pos2::new(pot + 30.0, yd - 10.0)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(pot, yd + 10.0), Pos2::new(pot + 30.0, yd + 10.0)],
            stroke,
        );
        painter.line_segment(
            [
                Pos2::new(pot + 30.0, yd - 10.0),
                Pos2::new(pot + 30.0, yd + 10.0),
            ],
            stroke,
        );
        painter.line_segment([Pos2::new(pot + 30.0, yd), Pos2::new(b, yd)], stroke);
        // the mass, gripped by the hand
        let resp = ui.interact(mass, ui.scope_id().with("mass"), Sense::drag());
        let held = self.osc.held.is_some();
        let fill = if held || resp.hovered() {
            visuals.selection.bg_fill
        } else {
            visuals.widgets.inactive.bg_fill
        };
        painter.rect(mass, 4.0, fill, stroke, egui::StrokeKind::Inside);
        painter.text(
            mass.center(),
            Align2::CENTER_CENTER,
            "m",
            FontId::proportional(16.0),
            ink,
        );
        painter.line_segment(
            [
                Pos2::new(rest_x, mass.max.y + 6.0),
                Pos2::new(rest_x, mass.max.y + 16.0),
            ],
            Stroke::new(1.0, visuals.weak_text_color()),
        );
        if resp.dragged() || resp.drag_started() {
            if let Some(p) = resp.interact_pointer_pos() {
                let xm = ((p.x - rest_x) / scale).clamp(-SHOWN_M, SHOWN_M);
                self.osc.hold(xm as f64);
            }
        }
        if resp.drag_stopped() {
            self.osc.let_go();
        }
        self.free_body(
            &painter,
            Rect::from_min_max(Pos2::new(body.max.x, rect.min.y), rect.max),
            &visuals,
        );
    }

    /// The free-body diagram: a row per force, its name and size in a column that never moves, the arrows
    /// growing and turning beside the mass drawn still.
    fn free_body(&self, painter: &egui::Painter, rect: Rect, visuals: &egui::Visuals) {
        let o = &self.osc;
        let (k, c) = (o.params.stiffness, o.params.damping);
        let forces = [
            ("spring  −kx", -k * o.x, Color32::from_rgb(0x2b, 0x7b, 0xb9)),
            ("damper  −cv", -c * o.v, Color32::from_rgb(0xd9, 0x5f, 0x02)),
            (
                "drive   f",
                o.force_now(),
                Color32::from_rgb(0x1b, 0x9e, 0x77),
            ),
            (
                "hand",
                if o.held.is_some() { k * o.x } else { 0.0 },
                visuals.weak_text_color(),
            ),
        ];
        let biggest = forces.iter().map(|f| f.1.abs()).fold(k * 0.05, f64::max);
        let ink = visuals.text_color();
        let row_h = (rect.height() - 20.0) / forces.len() as f32;
        let x0 = rect.min.x + 160.0; // the arrows' column: what's left of the panel past the names and sizes
        let reach = (rect.max.x - x0 - 12.0).max(20.0) * 0.5;
        let centre = x0 + reach;
        for (i, (name, f, color)) in forces.iter().enumerate() {
            let y = rect.min.y + 10.0 + (i as f32 + 0.5) * row_h;
            painter.text(
                Pos2::new(rect.min.x + 6.0, y),
                Align2::LEFT_CENTER,
                name,
                FontId::proportional(13.0),
                ink,
            );
            painter.text(
                Pos2::new(rect.min.x + 150.0, y),
                Align2::RIGHT_CENTER,
                format!("{f:7.2} N"),
                FontId::monospace(12.0),
                ink,
            );
            let len = (f / biggest) as f32 * reach;
            if len.abs() > 1.0 {
                painter.arrow(
                    Pos2::new(centre, y),
                    Vec2::new(len, 0.0),
                    Stroke::new(2.5, *color),
                );
            }
            painter.circle_filled(Pos2::new(centre, y), 2.5, ink);
        }
    }

    fn histories(&self, ui: &mut egui::Ui) {
        let r = &self.osc.record;
        let t_end = r.t.back().copied().unwrap_or(0.0).max(WINDOW_S);
        let t_start = t_end - WINDOW_S;
        let width_px = ui.available_width().max(100.0) as usize;
        let first = r.t.partition_point(|&t| t < t_start);
        let shown: Vec<usize> = (first..r.len()).collect();
        let x_pts = min_max(&shown, |i| r.t[i], |i| 1e3 * r.rows[i][osc::X], width_px);
        let f_pts = min_max(&shown, |i| r.t[i], |i| r.rows[i][osc::F], width_px);
        let h = (ui.available_height() - 10.0) / 2.0;
        let edits: Vec<f64> = self
            .osc
            .edits
            .iter()
            .copied()
            .filter(|&t| t >= t_start)
            .collect();
        Plot::new("x")
            .height(h.max(120.0))
            .legend(Legend::default())
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .include_x(t_start)
            .include_x(t_end)
            .y_axis_label("x (mm), f (N)")
            .show(ui, |p| {
                p.set_plot_bounds_x(t_start..=t_end);
                p.line(Line::new("x (mm)", PlotPoints::new(x_pts)).width(1.5));
                p.line(Line::new("f (N)", PlotPoints::new(f_pts)).width(1.0));
                for t in &edits {
                    p.vline(VLine::new("a change", *t).width(1.0).color(Color32::GRAY));
                }
            });
        let e: Vec<usize> = shown.clone();
        let stored = min_max(
            &e,
            |i| r.t[i],
            |i| 1e3 * (r.rows[i][osc::KINETIC] + r.rows[i][osc::POTENTIAL]),
            width_px,
        );
        let books = min_max(
            &e,
            |i| r.t[i],
            |i| 1e3 * (r.rows[i][osc::ADDED] + r.rows[i][osc::WORK] - r.rows[i][osc::DISSIPATED]),
            width_px,
        );
        let dissipated = min_max(
            &e,
            |i| r.t[i],
            |i| 1e3 * r.rows[i][osc::DISSIPATED],
            width_px,
        );
        Plot::new("energy")
            .height(h.max(120.0))
            .legend(Legend::default())
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .x_axis_label("t (s)")
            .y_axis_label("energy (mJ)")
            .show(ui, |p| {
                p.set_plot_bounds_x(t_start..=t_end);
                p.line(Line::new("stored", PlotPoints::new(stored)).width(1.5));
                p.line(Line::new("added + work − dissipated", PlotPoints::new(books)).width(1.0));
                p.line(Line::new("dissipated", PlotPoints::new(dissipated)).width(1.0));
            });
    }
}

/// Text with subscripts (egui's layout has no maths: a run raised or lowered and set smaller is the most it does).
fn subscripted(ui: &egui::Ui, runs: &[(&str, bool)]) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let size = 12.5;
    let color = ui.visuals().text_color();
    for (text, sub) in runs {
        let format = egui::TextFormat {
            font_id: FontId::proportional(if *sub { size * 0.75 } else { size }),
            color,
            valign: if *sub {
                egui::Align::BOTTOM
            } else {
                egui::Align::Center
            },
            ..Default::default()
        };
        job.append(text, 0.0, format);
    }
    job
}

/// The samples `idx` as at most two points (the min and the max) a pixel column: what the eye sees of a dense
/// record, at a few thousand points however long it is.
fn min_max(
    idx: &[usize],
    t: impl Fn(usize) -> f64,
    y: impl Fn(usize) -> f64,
    px: usize,
) -> Vec<[f64; 2]> {
    if idx.len() <= 2 * px {
        return idx.iter().map(|&i| [t(i), y(i)]).collect();
    }
    let per = idx.len().div_ceil(px);
    let mut out = Vec::with_capacity(2 * px);
    for chunk in idx.chunks(per) {
        let (mut lo, mut hi) = (chunk[0], chunk[0]);
        for &i in chunk {
            if y(i) < y(lo) {
                lo = i;
            }
            if y(i) > y(hi) {
                hi = i;
            }
        }
        let (a, b) = if lo < hi { (lo, hi) } else { (hi, lo) };
        out.push([t(a), y(a)]);
        if b != a {
            out.push([t(b), y(b)]);
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn open_notes(_ctx: &egui::Context, url: &str) {
    let _ = webbrowser::open(url);
}

#[cfg(target_arch = "wasm32")]
fn open_notes(ctx: &egui::Context, url: &str) {
    ctx.open_url(egui::OpenUrl::new_tab(url));
}

impl eframe::App for SdofApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = ctx.input(|i| i.time);
        self.timings.tick(now, frame.info().cpu_usage);
        if self.script(now) {
            #[cfg(not(target_arch = "wasm32"))]
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            #[cfg(target_arch = "wasm32")]
            {
                // the run is over: the timings go in the title, for the script that drives the browser
                let r = report(&self.timings.all_frame_s, &self.timings.all_cpu_s);
                if let Some(d) = web_sys::window().and_then(|w| w.document()) {
                    d.set_title(&format!("bench {r}"));
                }
                self.bench = None;
                self.running = false;
            }
        }
        if self.running {
            let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
            self.osc.advance(dt);
            ctx.request_repaint();
        }
        egui::Panel::top("stats").show(ui, |ui| {
            let fps = 1.0 / median(self.timings.frame_s.iter().copied());
            let cpu = 1e3 * median(self.timings.cpu_s.iter().copied());
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{fps:5.1} fps   {cpu:5.2} ms a frame (CPU)"))
                        .monospace()
                        .weak(),
                );
                ui.separator();
                ui.label(format!("t = {:.2} s", self.osc.t));
            });
        });
        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(270.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            self.body(ui);
            ui.separator();
            self.histories(ui);
        });
    }
}

impl SdofApp {
    /// When the system was changed (s), for the timings' log.
    pub fn edits(&self) -> &[f64] {
        &self.osc.edits
    }
}
