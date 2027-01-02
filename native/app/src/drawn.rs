//! What a live page draws besides its plots: the mass on its spring and damper, which the reader plucks and whose
//! grips set m, k and c (`gui/live_body.py`'s `LiveMassView`), and its free-body diagram beside it
//! (`gui/free_body_view.py`, for one mass along a line). Both only draw and report what the hand does; what a drag
//! means is the models' (`vib_models::grips`, the session's grab, pull and let go). Signals & spectra's body has an
//! accelerometer on it (`Accelerometer`, `gui/signals_view.py`'s) and is struck, not plucked (`strikes`).
//!
//! The body is drawn in display units, as the Python's: the wall at 0, the mass's center at rest at `REST_X`, the
//! motion magnified so the largest recent swing fills `SWING` (the scale bar under it is to scale), held still
//! under the hand.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::free_body::FreeBody;
use vib_models::grips::body_size;
use vib_models::text::{fmt_with, number};

pub const REST_X: f64 = 1.3;
pub const SIDE: f64 = 0.42;
const SPRING_Y: f64 = 0.13;
const DAMPER_Y: f64 = -0.13;
pub const SWING: f64 = 0.35;
const MAX_DRAG: f64 = 0.45;
pub const PLUCK_GAIN: f64 = SWING / 0.02;
const MIN_PEAK: f64 = 1e-6;
const GRIP_R: f64 = 0.06;
/// px: the mass's label inside the block only at the house size (#950 B7, U-8: it was shrunk to 8 px, then 10);
/// where the block can't hold it so, it goes beside the block.
const MASS_TEXT_MIN: f32 = crate::look::TEXT_PX;
const VIEW: (f64, f64, f64, f64) = (-0.25, -0.85, 2.7, 0.6); // x0, y0, x1, y1

pub const BODY_TIP: &str = "<p>The mass on its spring and damper, moving as it runs (magnified: the bar underneath \
is to scale). The forces on it are beside it.</p><p><b>Pluck it:</b> drag the mass sideways and let go. <b>Change \
it as it runs:</b> drag the handle on the mass's corner (heavier up or right), on the spring (stiffer up) or on the \
damper (more damping up). The motion carries on from where it is.</p>";

/// The colors the body is drawn in.
pub struct Paint {
    pub structure: Color32,
    pub mass: Color32,
    pub grey: Color32,
    pub muted: Color32,
    pub strong: Color32,
    pub background: Color32,
}

/// What the hand is doing to the body.
#[derive(Clone, Debug, PartialEq)]
pub enum Hand {
    Pluck { dx: f64 },
    Grip { name: &'static str, from: (f64, f64) },
}

/// What the hand did this frame, for the page to act on.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    Grabbed,
    Pulled(f64), // m from rest
    LetGo,
    GripTaken(&'static str),
    GripMoved(&'static str, f64), // display units since it was taken, + to grow
}

/// An accelerometer on the mass's top (Signals & spectra's `SignalsBodyView`): its case, the seismic mass inside on
/// its crystal and a cable off it, sized by its mass against the body's; and the hammer's arrow against the mass
/// while a blow lasts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Accelerometer {
    pub ratio: f64, // the sensor's mass over the body's
    pub blow: bool, // the hammer's arrow shown
    pub force: Color32,
}

/// The case's width over the mass's side, smallest and largest (`SENSOR_SHARE`).
const SENSOR_SHARE: (f64, f64) = (0.12, 0.7);

pub struct BodyView {
    pub gain: f64, // display units a meter
    pub accelerometer: Option<Accelerometer>,
    pub strikes: bool, // a press on the mass strikes it (`struck`), as a hammer would, rather than plucking it
    pub struck: bool,  // a press struck it since the page last looked (the page clears it)
    pub hand: Option<Hand>,
    pub gone: bool, // the mass, its spring and damper not drawn (a run that blew up): the ghost only
    pub name: &'static str, // for a screen reader
    pub tip: Option<String>, // in place of BODY_TIP
    side: f64,
    centre: f64,
    labels: [String; 3], // m, k, the damper
}

impl Default for BodyView {
    fn default() -> Self {
        Self {
            gain: PLUCK_GAIN,
            accelerometer: None,
            strikes: false,
            struck: false,
            hand: None,
            gone: false,
            name: "The mass on its spring and damper, moving",
            tip: None,
            side: SIDE,
            centre: REST_X,
            labels: Default::default(),
        }
    }
}

fn zigzag(x0: f64, x1: f64, y: f64) -> Vec<(f64, f64)> {
    let lead = 0.12 * (x1 - x0);
    let coils = 6;
    let mut pts = vec![(x0, y), (x0 + lead, y)];
    let n = 2 * coils;
    for j in 1..n {
        let x = x0 + lead + (x1 - x0 - 2.0 * lead) * j as f64 / n as f64;
        pts.push((x, y + if j % 2 == 1 { 0.05 } else { -0.05 }));
    }
    pts.extend([(x1 - lead, y), (x1, y)]);
    pts
}

/// The dashpot: its cylinder on the wall, the piston on a rod from the mass (`animation.damper_path`).
fn dashpot(x0: f64, x1: f64, y: f64, gap: f64) -> Vec<Vec<(f64, f64)>> {
    let h = 0.045;
    let (c0, c1) = (x0 + 0.15 * gap, x0 + 0.7 * gap);
    let mut piston = (x1 - 0.5 * gap).clamp(c0 + 0.05 * gap, c1 - 0.02 * gap);
    if x1 < piston {
        piston = x1;
    }
    vec![
        vec![(x0, y), (c0, y)],
        vec![(c1, y + h), (c0, y + h), (c0, y - h), (c1, y - h)],
        vec![(piston, y + 0.8 * h), (piston, y - 0.8 * h)],
        vec![(piston, y), (x1, y)],
    ]
}

impl BodyView {
    /// The values the labels show and the mass's size; `damper`, the damper's label under another law.
    pub fn set_values(&mut self, mass: f64, stiffness: f64, damping: f64, damper: Option<String>) {
        self.side = SIDE * body_size(mass, 1.0);
        self.labels = [
            format!("m = {} kg", number(mass, 3)),
            format!("k = {}", fmt_with(stiffness, "N/m", 3, "M", "m", false)),
            damper.unwrap_or_else(|| format!("c = {}", fmt_with(damping, "N·s/m", 3, "M", "m", false))),
        ];
    }

    /// Magnify so the largest recent swing `peak` (m) fills SWING: at once if it grew (or `at_once`), slowly as
    /// it dies away; never under the hand.
    pub fn fit(&mut self, peak: f64, at_once: bool) {
        if self.hand.is_some() {
            return;
        }
        let target = SWING / peak.max(MIN_PEAK);
        self.gain = if at_once || target < self.gain {
            target
        } else {
            self.gain + 0.03 * (target - self.gain)
        };
    }

    /// Room for a pluck from x (m).
    pub fn start_pluck(&mut self, x: f64) {
        self.gain = self.gain.min(PLUCK_GAIN).min(0.7 * MAX_DRAG / x.abs().max(1e-9));
    }

    /// Room for a pluck from x (m) whose full pull reaches `reach` m from rest (Duffing & Mathieu's
    /// `DuffingBody.start_pluck`: past a softening spring's hilltop).
    pub fn start_pluck_reaching(&mut self, x: f64, reach: f64) {
        self.gain = self.gain.min(MAX_DRAG / reach).min(0.7 * MAX_DRAG / x.abs().max(1e-9));
    }

    /// The spring's label as given, after `set_values` (Duffing & Mathieu's adds k₃ on a second line).
    pub fn set_spring_label(&mut self, text: String) {
        self.labels[1] = text;
    }

    fn grip_spots(&self) -> [(&'static str, (f64, f64)); 3] {
        let (s, left) = (self.side, self.centre - self.side / 2.0);
        [
            ("mass", (left + s, s / 2.0)),
            ("stiffness", (0.5 * left, SPRING_Y)),
            ("damping", (0.3 * left, DAMPER_Y)),
        ]
    }

    /// Where a grip is, in display units (tests press there).
    pub fn grip_spot(&self, name: &str) -> (f64, f64) {
        self.grip_spots()
            .into_iter()
            .find(|(n, _)| *n == name)
            .expect("a grip")
            .1
    }

    /// The body at `x` (m), the ghost at `ghost`, in `rect`; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, x: f64, ghost: Option<f64>, paint: &Paint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let tip = self.tip.clone().unwrap_or_else(|| BODY_TIP.to_string());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, &tip, false);
        });
        // named for a screen reader as the Python's view
        let name = self.name;
        response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, name));
        let (x0, y0, x1, y1) = VIEW;
        let scale = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
        let mid = rect.center();
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let to = move |(x, y): (f64, f64)| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32);
        let from = move |p: Pos2| (cx + (p.x - mid.x) as f64 / scale, cy - (p.y - mid.y) as f64 / scale);

        let mut did = Vec::new();
        if response.drag_started()
            && !self.gone
            && let Some(p) = response.interact_pointer_pos()
        {
            let at = from(p);
            let grip = self
                .grip_spots()
                .into_iter()
                .find(|(_, (gx, gy))| (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= (1.5 * GRIP_R).powi(2));
            if let Some((name, _)) = grip {
                self.hand = Some(Hand::Grip { name, from: at });
                did.push(Did::GripTaken(name));
            } else if self.strikes && self.on_mass(at) {
                self.struck = true;
            } else if self.on_mass(at) {
                self.hand = Some(Hand::Pluck { dx: at.0 - self.centre });
                did.push(Did::Grabbed);
            }
        }
        if let (Some(hand), Some(p)) = (&self.hand, response.interact_pointer_pos())
            && (response.dragged() || response.drag_started())
        {
            let at = from(p);
            match hand {
                Hand::Grip { name, from } => {
                    let (dx, dy) = (at.0 - from.0, at.1 - from.1);
                    did.push(Did::GripMoved(name, if *name == "mass" { dx + dy } else { dy }));
                }
                Hand::Pluck { dx } => {
                    let offset = (at.0 - dx - REST_X).clamp(-MAX_DRAG, MAX_DRAG);
                    did.push(Did::Pulled(offset / self.gain));
                }
            }
        }
        if self.strikes
            && response.clicked()
            && let Some(p) = response.interact_pointer_pos()
            && self.on_mass(from(p))
            && !self.grip_spots().iter().any(|(_, (gx, gy))| {
                let at = from(p);
                (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= (1.5 * GRIP_R).powi(2)
            })
        {
            self.struck = true; // a click with no drag: a strike all the same
        }
        if response.drag_stopped() {
            if matches!(self.hand, Some(Hand::Pluck { .. })) {
                did.push(Did::LetGo);
            }
            self.hand = None;
        }

        let painter = ui.painter_at(rect);
        let line = |pts: &[(f64, f64)], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let structure = look::stroke(2.0, paint.structure);
        line(&[(0.0, -0.45), (0.0, 0.45)], look::stroke(4.0, paint.structure));
        for i in 0..9 {
            let y = -0.4 + 0.85 * i as f64 / 8.0;
            line(&[(0.0, y), (-0.1, y - 0.1)], structure);
        }
        line(&[(REST_X, -0.62), (REST_X, -0.52)], look::stroke(1.0, paint.grey));
        self.centre = REST_X + self.gain * if self.gone { ghost.unwrap_or(0.0) } else { x };
        let s = self.side;
        let left = self.centre - s / 2.0;
        if !self.gone {
            line(&zigzag(0.0, left, SPRING_Y), structure);
            for part in dashpot(0.0, left, DAMPER_Y, REST_X - SIDE / 2.0) {
                line(&part, structure);
            }
        }
        let font = FontId::proportional(crate::look::TEXT_PX);
        if let Some(g) = ghost {
            let gx = REST_X + self.gain * g;
            let r = Rect::from_two_pos(to((gx - s / 2.0, s / 2.0)), to((gx + s / 2.0, -s / 2.0)));
            let dash = Shape::dashed_line(
                &[
                    r.left_top(),
                    r.right_top(),
                    r.right_bottom(),
                    r.left_bottom(),
                    r.left_top(),
                ],
                look::stroke(2.0, paint.grey),
                6.0,
                4.0,
            );
            painter.extend(dash);
        }
        let block = Rect::from_two_pos(to((left, s / 2.0)), to((left + s, -s / 2.0)));
        if self.gone {
            // where it went, at the pane's edge: with nothing drawn the mass had just vanished (#950 A11, Duffing over
            // the hilltop)
            let y = to((0.0, 0.0)).y;
            let clip = painter.clip_rect();
            let (tail, head, align) = if x >= 0.0 {
                let end = clip.right() - 6.0;
                (pos2(end - 36.0, y), pos2(end, y), Align2::RIGHT_BOTTOM)
            } else {
                let end = to((0.15, 0.0)).x;
                (pos2(end + 36.0, y), pos2(end, y), Align2::LEFT_BOTTOM)
            };
            painter.arrow(tail, head - tail, look::stroke(2.5, paint.mass));
            painter.text(head - vec2(0.0, 8.0), align, "ran away", font.clone(), paint.muted);
            crate::shown::record("label", "ran away");
            self.scale_bar(&painter, &to, &font, paint);
            return did;
        }
        painter.rect(
            block,
            0.0,
            paint.mass,
            look::stroke(1.5, paint.structure),
            egui::StrokeKind::Middle,
        );
        let text_on = crate::controls::text_on(paint.mass);
        let room = 0.9 * block.width() / (0.55 * self.labels[0].chars().count() as f32); // the label's font fits the block
        let small = FontId::proportional(room.clamp(MASS_TEXT_MIN, crate::look::TEXT_PX));
        for label in &self.labels {
            crate::shown::record("label", label);
        }
        if room >= MASS_TEXT_MIN {
            painter.text(block.center(), Align2::CENTER_CENTER, &self.labels[0], small, text_on);
        } else {
            // too small a block to hold it readably (#950 A11, a narrow pane): beside it, past its grip, where that
            // fits the pane, else over it
            let w = painter
                .layout_no_wrap(self.labels[0].clone(), font.clone(), paint.muted)
                .size()
                .x;
            let beside = block.right_center() + vec2(0.6 * GRIP_R as f32 * scale as f32 + 4.0, 0.0);
            let (at, align) = if beside.x + w <= painter.clip_rect().right() {
                (beside, Align2::LEFT_CENTER)
            } else {
                // above the spring's label's line too, so the two don't run together
                let spring_top = to((0.45 * left, SPRING_Y + 0.17)).y - LINE * crate::look::TEXT_PX;
                let y = (block.top() - 0.6 * GRIP_R as f32 * scale as f32 - 2.0).min(spring_top - 2.0);
                (pos2(block.center().x, y), Align2::CENTER_BOTTOM)
            };
            painter.text(at, align, &self.labels[0], font.clone(), paint.muted);
        }
        // the spring's and damper's labels centered on them, but clear of the wall (#950 A11: in a narrow pane a
        // centered label ran into the hatching)
        let wall = to((0.0, 0.0)).x + 4.0;
        for (label, y, align) in [
            (&self.labels[1], SPRING_Y + 0.17, Align2::LEFT_BOTTOM),
            (&self.labels[2], DAMPER_Y - 0.17, Align2::LEFT_TOP),
        ] {
            let at = to((0.45 * left, y));
            let w = painter
                .layout_no_wrap(label.clone(), font.clone(), paint.muted)
                .size()
                .x;
            painter.text(
                pos2((at.x - w / 2.0).max(wall), at.y),
                align,
                label,
                font.clone(),
                paint.muted,
            );
        }
        if let Some(a) = self.accelerometer {
            self.draw_accelerometer(&painter, &to, &a, paint);
        }
        let r = (GRIP_R * scale) as f32;
        for (_, spot) in self.grip_spots() {
            crate::grip::ring(&painter, to(spot), r, paint.background, paint.strong);
        }
        self.scale_bar(&painter, &to, &font, paint);
        did
    }

    fn on_mass(&self, at: (f64, f64)) -> bool {
        (at.0 - self.centre).abs() <= self.side / 2.0 && at.1.abs() <= self.side / 2.0
    }

    /// The accelerometer on the mass's top, and the hammer's arrow while a blow lasts (`SignalsBodyView._place`).
    fn draw_accelerometer(
        &self,
        painter: &egui::Painter,
        to: &dyn Fn((f64, f64)) -> Pos2,
        a: &Accelerometer,
        paint: &Paint,
    ) {
        let (s, xc) = (self.side, self.centre);
        let w = s * a.ratio.cbrt().clamp(SENSOR_SHARE.0, SENSOR_SHARE.1);
        let h = 0.8 * w;
        let top = s / 2.0;
        let rect = |x0: f64, y0: f64, x1: f64, y1: f64| Rect::from_two_pos(to((x0, y1)), to((x1, y0)));
        let cable: Vec<Pos2> = (0..12)
            .map(|i| {
                let u = i as f64 / 11.0;
                to((
                    xc + w / 2.0 + 0.25 * u,
                    top + h / 2.0 + 0.12 * (std::f64::consts::PI * u).sin(),
                ))
            })
            .collect();
        painter.add(Shape::line(cable, look::stroke(1.5, paint.grey)));
        painter.rect(
            rect(xc - w / 2.0, top, xc + w / 2.0, top + h),
            0.0,
            paint.background,
            look::stroke(1.5, paint.structure),
            egui::StrokeKind::Middle,
        );
        painter.rect_filled(
            rect(xc - 0.3 * w, top + 0.1 * h, xc + 0.3 * w, top + 0.35 * h),
            0.0,
            paint.grey,
        );
        painter.rect_filled(
            rect(xc - 0.3 * w, top + 0.35 * h, xc + 0.3 * w, top + 0.75 * h),
            0.0,
            paint.structure,
        );
        if a.blow {
            let right = xc + s / 2.0;
            let arrow = [
                (right + 0.32, 0.0),
                (right + 0.04, 0.0),
                (right + 0.12, 0.06),
                (right + 0.04, 0.0),
                (right + 0.12, -0.06),
            ];
            painter.add(Shape::line(
                arrow.iter().map(|p| to(*p)).collect(),
                look::stroke(4.0, a.force),
            ));
        }
    }

    /// The bar a swing of SWING display units fills, and what it is in meters.
    fn scale_bar(&self, painter: &egui::Painter, to: &dyn Fn((f64, f64)) -> Pos2, font: &FontId, paint: &Paint) {
        painter.add(Shape::line(
            vec![to((0.0, -0.68)), to((SWING, -0.68))],
            look::stroke(2.0, paint.grey),
        ));
        let bar = format!("= {}", fmt_with(SWING / self.gain, "m", 3, "", "µ", false));
        crate::shown::record("label", &bar);
        painter.text(
            to((SWING + 0.05, -0.68)),
            Align2::LEFT_CENTER,
            bar,
            font.clone(),
            paint.muted,
        );
    }

    /// The display-unit point `at` on the screen, for a body drawn in `rect` (tests).
    pub fn screen(rect: Rect, at: (f64, f64)) -> Pos2 {
        let (x0, y0, x1, y1) = VIEW;
        let scale = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
        let mid = rect.center();
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        pos2(
            mid.x + ((at.0 - cx) * scale) as f32,
            mid.y - ((at.1 - cy) * scale) as f32,
        )
    }
}

/// A line of the free-body diagrams' text, in text heights.
const LINE: f32 = 1.3;
/// The least the free-body diagrams' text shrinks to, to fit a narrow pane.
const MIN_SHRINK: f32 = 0.9;

/// The free-body diagram, laid out as the Python's `free_body_view` (in its units, the pane's width
/// `COLUMN + 2 · RIGHT`): a row a force, its symbol and size in a column on the left that never moves; the body held
/// still to their right, filled in the mass's color, each arrow leaving its side toward where the force pushes, the
/// largest `ROOM` long; the net, dashed, under a rule, on the body too. `labels` are the sizes as last written (the
/// page rewrites them every so often, so they can be read).
pub fn free_body(ui: &mut egui::Ui, height: f32, body: &FreeBody, labels: &[String], color: impl Fn(&str) -> Color32) {
    free_body_named(ui, height, body, labels, "The forces on the mass", color);
}

/// The free-body diagram (`free_body`), named `name` for a screen reader (the Python's `FreeBodyView(name=…)`).
pub fn free_body_named(
    ui: &mut egui::Ui,
    height: f32,
    body: &FreeBody,
    labels: &[String],
    name: &'static str,
    color: impl Fn(&str) -> Color32,
) {
    const HALF: f32 = 0.1; // the body's half-width
    const ROOM: f32 = 1.0; // the largest arrow's length, either side of the body
    const RIGHT: f32 = HALF + ROOM + 0.1;
    const COLUMN: f32 = 1.55; // the words' column
    const GAP: f32 = 0.32; // between rows
    const HEAD: f32 = 12.0; // px: an arrowhead's length, its tip 40° across
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let response = response.on_hover_text("The forces on the mass, held still: each arrow grows and turns as its force does; the dashed one under the rule is their sum, m·ẍ.");
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, name));
    let painter = ui.painter_at(rect);
    let rows = body.arrows.len() + 1;
    // the words' column: COLUMN units, or wider where its widest symbol and size need it (Signals' "sensor")
    let full = FontId::proportional(crate::look::TEXT_PX);
    let wide = |texts: &mut dyn Iterator<Item = &String>| {
        texts
            .map(|t| painter.layout_no_wrap(t.clone(), full.clone(), Color32::WHITE).size().x)
            .fold(0.0f32, f32::max)
    };
    let symbols = wide(&mut body.arrows.iter().chain([&body.net]).map(|a| &a.symbol));
    let needed = 4.0 + symbols + 10.0 + wide(&mut labels.iter());
    let column = (rect.width() * COLUMN / (COLUMN + 2.0 * RIGHT)).max(needed.min(0.6 * rect.width()));
    let unit = (rect.width() - column) / (2.0 * RIGHT);
    // a row is at least a line of text, and the rows fit the pane's height (#950 A11: in a narrow pane the width's
    // pitch ran the rows into each other); where even that's too tight, or the words outrun their column, the text
    // shrinks to fit
    let line = LINE * crate::look::TEXT_PX;
    let pitch = (GAP * unit).max(line).min(rect.height() / (rows as f32 + 0.5));
    let shrink = (pitch / line).min(column / needed).clamp(MIN_SHRINK, 1.0);
    let font = FontId::proportional(crate::look::TEXT_PX * shrink);
    let net = rows - 1;
    let span = pitch * (net as f32 + 0.5);
    let top = rect.center().y - span / 2.0;
    let row_y = |i: usize| top + pitch * (i as f32 + if i == net { 0.5 } else { 0.0 });
    let body_x = rect.left() + column + RIGHT * unit;
    let half = HALF * unit;
    let mass = color("mass.0");
    painter.rect(
        Rect::from_min_max(
            pos2(body_x - half, top - pitch / 2.0),
            pos2(body_x + half, row_y(net) + pitch / 2.0),
        ),
        0.0,
        mass.gamma_multiply(0.25),
        look::stroke(2.0, mass),
        egui::StrokeKind::Middle,
    );
    let rule = 0.5 * (row_y(net - 1) + row_y(net));
    painter.line_segment(
        [pos2(rect.left(), rule), pos2(rect.right(), rule)],
        look::stroke(1.0, color("faint")),
    );
    for (i, a) in body.arrows.iter().chain([&body.net]).enumerate() {
        let y = row_y(i);
        let c = color(&a.role);
        let label = labels.get(i).cloned().unwrap_or_default();
        crate::shown::record("label", &format!("{} {label}", a.symbol));
        painter.text(
            pos2(rect.left() + 4.0, y),
            Align2::LEFT_CENTER,
            &a.symbol,
            font.clone(),
            c,
        );
        painter.text(
            pos2(rect.left() + column, y),
            Align2::RIGHT_CENTER,
            label,
            font.clone(),
            c,
        );
        let len = (body.length(a) as f32 * ROOM * unit).clamp(-ROOM * unit, ROOM * unit);
        if len.abs() < 1.0 {
            continue;
        }
        let start = body_x + half * len.signum();
        let tip = start + len;
        let head = HEAD.min(len.abs());
        let back = tip - head * len.signum();
        let stroke = look::stroke(3.0, c);
        if i == net {
            painter.extend(Shape::dashed_line(&[pos2(start, y), pos2(back, y)], stroke, 5.0, 3.0));
        } else {
            painter.line_segment([pos2(start, y), pos2(back, y)], stroke);
        }
        let wide = head * (20f32).to_radians().tan();
        painter.add(Shape::convex_polygon(
            vec![pos2(tip, y), pos2(back, y - wide), pos2(back, y + wide)],
            c,
            Stroke::NONE,
        ));
    }
}

/// The free-body diagram turned for a body that moves up and down (the Python's `free_body_view` with
/// `vertical=True`, Vibration isolation's machine): a column a force, its arrow up or down from a slim body across
/// the columns, its symbol and size under the arrows' room; the net's column after a rule, the aside ones (on their
/// own scale) after another. As the Python's, the view isn't held to one aspect: the columns share the pane's width,
/// the arrows' room its height.
pub fn free_body_columns(
    ui: &mut egui::Ui,
    height: f32,
    body: &FreeBody,
    labels: &[String],
    name: &str,
    tip: &str,
    color: impl Fn(&str) -> Color32,
) {
    const HALF: f64 = 0.1; // the body's half-height
    const ROOM: f64 = 1.0; // the largest arrow's length, above or below the body
    const GAP: f64 = 0.62; // between columns
    const HEAD: f32 = 12.0; // px: an arrowhead's length, its tip 40° across
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let response = response.on_hover_ui(|ui| {
        ui.set_max_width(320.0);
        crate::rich::label(ui, tip, false);
    });
    let name = name.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &name));
    let painter = ui.painter_at(rect);
    let all: Vec<_> = body.arrows.iter().chain([&body.net]).chain(body.aside.iter()).collect();
    let n = all.len();
    let net = n - 1 - body.aside.len();
    let column =
        |i: usize| GAP * (i as f64 + if i >= net && net > 0 { 0.5 } else { 0.0 } + if i > net { 0.5 } else { 0.0 });
    let words = -HALF - ROOM - 0.08; // the symbols' top; the sizes a line under them
    let (first, last) = (column(0) - 0.5 * GAP, column(n - 1) + 0.5 * GAP);
    let sx = rect.width() as f64 / (last - first);
    // the words take two lines of text, in pixels, under the arrows' room (#950 A11: held in the arrows' units, a
    // short pane cut the sizes' line off); the text shrinks where a size is wider than its column
    let full = FontId::proportional(crate::look::TEXT_PX);
    let widest = all
        .iter()
        .map(|a| &a.symbol)
        .chain(labels.iter())
        .map(|t| painter.layout_no_wrap(t.clone(), full.clone(), Color32::WHITE).size().x)
        .fold(1.0f32, f32::max);
    let shrink = ((GAP * sx) as f32 / (widest + 6.0)).clamp(MIN_SHRINK, 1.0);
    let font = FontId::proportional(crate::look::TEXT_PX * shrink);
    let line_px = LINE * crate::look::TEXT_PX * shrink; // a line of text
    let text_px = 2.0 * line_px + 4.0;
    let (low, high) = (words, HALF + ROOM + 0.05);
    let sy = ((rect.height() - text_px).max(1.0) as f64) / (high - low);
    let to = |x: f64, y: f64| {
        pos2(
            rect.left() + ((x - first) * sx) as f32,
            rect.bottom() - text_px - ((y - low) * sy) as f32,
        )
    };
    let mass = color("mass.0");
    painter.rect(
        Rect::from_two_pos(to(first, -HALF), to(column(net) + 0.5 * GAP, HALF)),
        0.0,
        mass.gamma_multiply(0.25),
        look::stroke(2.0, mass),
        egui::StrokeKind::Middle,
    );
    let faint = look::stroke(1.0, color("faint"));
    let rule = |x: f64| painter.line_segment([to(x, low), to(x, HALF + ROOM)], faint);
    if net > 0 {
        rule(0.5 * (column(net - 1) + column(net)));
    }
    if net + 1 < n {
        rule(0.5 * (column(net) + column(net + 1)));
    }
    for (i, a) in all.iter().enumerate() {
        let x = column(i);
        let c = color(&a.role);
        let label = labels.get(i).cloned().unwrap_or_default();
        crate::shown::record("label", &format!("{} {label}", a.symbol));
        let top = to(x, words);
        painter.text(top, Align2::CENTER_TOP, &a.symbol, font.clone(), c);
        painter.text(top + vec2(0.0, line_px), Align2::CENTER_TOP, label, font.clone(), c);
        let length = if i > net {
            a.value * body.aside_scale
        } else {
            body.length(a)
        } * ROOM;
        let from = if length >= 0.0 { HALF } else { -HALF };
        let start = to(x, from);
        let tip = to(x, from + length);
        let stroke = look::stroke(3.0, c);
        let shown = length.abs() > 0.02;
        let way = (tip.y - start.y).signum();
        let head = HEAD.min((tip.y - start.y).abs());
        let back = if shown { pos2(tip.x, tip.y - way * head) } else { tip };
        if (back.y - start.y).abs() < 0.5 {
            continue; // no length: nothing drawn (a zero-length line would paint a dot)
        }
        if a.name == "net" {
            painter.extend(Shape::dashed_line(&[start, back], stroke, 5.0, 3.0));
        } else {
            painter.line_segment([start, back], stroke);
        }
        if !shown {
            continue;
        }
        let wide = head * 20f32.to_radians().tan();
        painter.add(Shape::convex_polygon(
            vec![tip, pos2(back.x - wide, back.y), pos2(back.x + wide, back.y)],
            c,
            Stroke::NONE,
        ));
    }
}

/// The narrowest a chain is drawn beside its free-body diagram (`chain_and_forces`): 3 parts of it leave the chain
/// about 370 px, a 4-mass chain's boxes about 30 px.
const CHAIN_BESIDE: f32 = 620.0;

/// Whether `chain_and_forces` stacks the chain and its diagram in a pane `width` px wide.
pub fn chain_stacks(width: f32) -> bool {
    width < CHAIN_BESIDE
}

/// A chain and its free-body diagram in `height`: side by side, the chain 3 parts to the diagram's 2, where the
/// pane is wide enough; else the diagram under the chain, which then takes the whole width (a chain is drawn to
/// its width: beside, at 1280 px a 4-mass chain came out about 250 × 60 px, its boxes and labels too small to read,
/// #1073 UX-4, WLK-5). `chain` and `forces` are given their heights; what `chain` returns, and `forces`' response.
pub fn chain_and_forces<R>(
    ui: &mut egui::Ui,
    height: f32,
    chain: impl FnOnce(&mut egui::Ui, f32) -> R,
    forces: impl FnOnce(&mut egui::Ui, f32),
) -> (R, egui::Response) {
    let width = ui.available_width();
    if !chain_stacks(width) {
        ui.horizontal(|ui| {
            let did = ui.allocate_ui(vec2(0.6 * width, height), |ui| chain(ui, height)).inner;
            let r = ui
                .allocate_ui(vec2(ui.available_width(), height), |ui| forces(ui, height))
                .response;
            (did, r)
        })
        .inner
    } else {
        let forces_h = (0.42 * height).max(105.0);
        let chain_h = (height - forces_h).max(90.0);
        let did = ui.allocate_ui(vec2(width, chain_h), |ui| chain(ui, chain_h)).inner;
        let r = ui
            .allocate_ui(vec2(width, forces_h), |ui| forces(ui, forces_h))
            .response;
        (did, r)
    }
}

/// The narrowest a time plot beside a free-body diagram is drawn (`beside`); a narrower pane stacks them.
const BESIDE_PLOT: f32 = 300.0;
/// The free-body diagram's width beside a plot (`beside`).
const BESIDE_FORCES: f32 = 230.0;

/// Whether `beside` stacks the plot and its diagram in a pane `width` px wide (the page's drawing then gives up some
/// height, so the two keep theirs).
pub fn stacks(width: f32) -> bool {
    width < BESIDE_PLOT + BESIDE_FORCES
}

/// A time plot and its free-body diagram, `height` tall: side by side, the plot taking `share` of the width and
/// the diagram at least `BESIDE_FORCES`, where the pane holds both; else the diagram under the plot, the two in
/// `height` (#950 A11: at 1280 px with the course list shown, side by side squeezed the plot to a sliver). `plot`
/// is given its height: all of `height` beside, its part of it stacked.
pub fn beside(
    ui: &mut egui::Ui,
    height: f32,
    share: f32,
    plot: impl FnOnce(&mut egui::Ui, f32),
    forces: impl FnOnce(&mut egui::Ui),
) {
    let width = ui.available_width();
    if !stacks(width) {
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2((share * width).min(width - BESIDE_FORCES), height), |ui| {
                plot(ui, height)
            });
            ui.allocate_ui(vec2(ui.available_width(), height), forces);
        });
    } else {
        let forces_h = (0.38 * height).max(120.0); // the two in `height`, the plot the larger
        let plot_h = (height - forces_h - ui.spacing().item_spacing.y).max(120.0);
        ui.allocate_ui(vec2(width, plot_h), |ui| plot(ui, plot_h));
        ui.allocate_ui(vec2(width, forces_h), forces);
    }
}
