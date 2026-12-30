//! Torsional vibration's drive train drawn side on, turning, as `gui/torsional_view.py` draws it: in a frame that
//! turns with the train (`vib_models::torsional_views::drawing`), so what shows is the twist. Each disk is a box
//! with a mark on its face, raised or lowered by its twist (magnified, the factor written in the corner), the marks
//! joined by a dashed line; each shaft is drawn thicker and stronger the more torque it carries; a mesh is a short
//! line where its two gears touch; and a dial shows the motor's turn and its speed. The view keeps its aspect, as
//! the Python's does.
//!
//! It only draws and reports what the hand does (`TrainDid`): a press on a disk or a shaft picks it, a drag of a
//! disk up or down twists it (the drag's height in the drawing's units: the page makes it a torque), and letting go
//! lets it ring.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, pos2, vec2};
use vib_models::text::number;
use vib_models::torsional::{DriveTrain, Link};
use vib_models::torsional_views::{Drawing, layout};

const DISK_WIDTH: f64 = 0.14;
const DIAL: f64 = 0.22; // the dial's radius
const GRAB: f64 = 0.12; // how near a shaft a press picks it
const PAD: f64 = 0.02; // the range's padding, as pyqtgraph's

pub const NAME: &str = "The drive train, turning: drag a disk up or down to twist it";
pub const TIP: &str = "<p>The train side on, motor on the left, drawn turning with it so what shows is the twist: \
each disk's mark rises or falls with its twist (magnified, the factor in the corner), the dashed line joining them. \
A shaft is drawn thicker and stronger the more torque it carries. Press a disk or a shaft to pick it; drag a disk up \
or down to twist it, and let go.</p>";

/// The colors it's drawn in (a disk's fill is its drawing's role, through `fill`).
pub struct TrainPaint<'a> {
    pub structure: Color32,
    pub strong: Color32,
    pub force: Color32,
    pub mass: Color32,
    pub muted: Color32,
    pub fill: &'a dyn Fn(&str) -> Color32,
}

/// What the hand did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrainDid {
    Picked(usize),       // 2i a disk, 2i + 1 the link after it
    Twisted(usize, f64), // the disk, the drag's height (drawing units)
    LetGo,
}

/// Drawing units to the screen and back, the aspect kept and the range centered.
#[derive(Clone, Copy)]
struct Mapping {
    centre: (f64, f64),
    middle: Pos2,
    scale: f64, // px a drawing unit
}

impl Mapping {
    fn to(&self, p: (f64, f64)) -> Pos2 {
        pos2(
            self.middle.x + ((p.0 - self.centre.0) * self.scale) as f32,
            self.middle.y - ((p.1 - self.centre.1) * self.scale) as f32,
        )
    }

    fn from(&self, p: Pos2) -> (f64, f64) {
        (
            self.centre.0 + (p.x - self.middle.x) as f64 / self.scale,
            self.centre.1 - (p.y - self.middle.y) as f64 / self.scale,
        )
    }
}

#[derive(Default)]
pub struct TrainDrawn {
    x: Vec<f64>,
    y: Vec<f64>,
    r: Vec<f64>,
    meshes: Vec<bool>,
    range: ((f64, f64), (f64, f64)),
    dial: (f64, f64),
    pub element: usize,
    press: Option<(usize, f64)>, // the disk held, and the height pressed at
}

impl TrainDrawn {
    /// Draw `train`'s disks and shafts (its shape), `element` picked (`set_train`).
    pub fn set_train(&mut self, train: &DriveTrain, element: usize) {
        (self.x, self.y, self.r) = layout(train);
        self.meshes = train.links.iter().map(|l| matches!(l, Link::Mesh(_))).collect();
        let fold = |v: Vec<f64>, f: fn(f64, f64) -> f64, start: f64| v.into_iter().fold(start, f);
        let x0 = fold(self.x.clone(), f64::min, f64::INFINITY) - 0.4;
        let x1 = fold(self.x.clone(), f64::max, f64::NEG_INFINITY) + 0.4;
        let lows: Vec<f64> = self.y.iter().zip(&self.r).map(|(y, r)| y - r).collect();
        let highs: Vec<f64> = self.y.iter().zip(&self.r).map(|(y, r)| y + r).collect();
        let y0 = fold(lows, f64::min, f64::INFINITY) - 0.15;
        let y1 = fold(highs, f64::max, f64::NEG_INFINITY) + 0.15;
        self.dial = (x1 + DIAL + 0.1, y1 - DIAL);
        self.range = ((x0, self.dial.0 + DIAL + 0.05), (y0, y1));
        self.element = element;
        self.press = None;
    }

    fn mapping(&self, rect: Rect) -> Mapping {
        let ((x0, x1), (y0, y1)) = self.range;
        let (dx, dy) = ((x1 - x0) * (1.0 + 2.0 * PAD), (y1 - y0) * (1.0 + 2.0 * PAD));
        let scale = (rect.width() as f64 / dx).min(rect.height() as f64 / dy).max(1e-9);
        Mapping {
            centre: (0.5 * (x0 + x1), 0.5 * (y0 + y1)),
            middle: rect.center(),
            scale,
        }
    }

    /// The element under (x, y) in the drawing's units: 2i a disk, 2i + 1 a shaft (`hit`).
    pub fn hit(&self, x: f64, y: f64) -> Option<usize> {
        for i in 0..self.x.len() {
            if (x - self.x[i]).abs() <= DISK_WIDTH && (y - self.y[i]).abs() <= self.r[i] {
                return Some(2 * i);
            }
        }
        for (i, mesh) in self.meshes.iter().enumerate() {
            if *mesh {
                if (x - self.x[i]).abs() <= 0.25 && (y - (self.y[i] - self.r[i])).abs() <= GRAB {
                    return Some(2 * i + 1);
                }
            } else if self.x[i] < x && x < self.x[i + 1] && (y - self.y[i]).abs() <= GRAB {
                return Some(2 * i + 1);
            }
        }
        None
    }

    /// Where to press for element `element` on the screen (tests): a disk's middle, a shaft's.
    pub fn press_point(&self, rect: Rect, element: usize) -> Pos2 {
        let m = self.mapping(rect);
        let i = element / 2;
        if element.is_multiple_of(2) {
            m.to((self.x[i], self.y[i] + 0.5 * self.r[i]))
        } else if self.meshes[i] {
            m.to((self.x[i], self.y[i] - self.r[i]))
        } else {
            m.to((0.5 * (self.x[i] + self.x[i + 1]), self.y[i]))
        }
    }

    /// Px a drawing unit, in `rect` (tests: a drag's height in drawing units).
    pub fn scale(&self, rect: Rect) -> f64 {
        self.mapping(rect).scale
    }

    /// The train in the space given, drawn as `d` says; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, d: &Drawing, paint: &TrainPaint) -> Vec<TrainDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, TIP, false);
        });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let m = self.mapping(rect);
        let on = response.hover_pos().is_some_and(|p| {
            let at = m.from(p);
            self.hit(at.0, at.1).is_some_and(|e| e.is_multiple_of(2)) // a disk, which a drag turns
        });
        crate::grip::body(&response, on);
        let mut did = Vec::new();
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if (response.drag_started() || response.clicked())
            && self.press.is_none()
            && let Some(p) = pressed_at
        {
            let at = m.from(p);
            if let Some(e) = self.hit(at.0, at.1) {
                self.element = e;
                did.push(TrainDid::Picked(e));
                if e.is_multiple_of(2) && response.drag_started() {
                    self.press = Some((e / 2, at.1));
                }
            }
        }
        if let (Some((disc, y0)), Some(p)) = (self.press, response.interact_pointer_pos())
            && response.dragged()
        {
            did.push(TrainDid::Twisted(disc, m.from(p).1 - y0));
        }
        if response.drag_stopped() && self.press.take().is_some() {
            did.push(TrainDid::LetGo);
        }
        if self.x.len() == d.disks.len() {
            self.paint(ui, rect, &m, d, paint);
        }
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, m: &Mapping, d: &Drawing, paint: &TrainPaint) {
        let painter = ui.painter_at(rect);
        let to = |p: (f64, f64)| m.to(p);
        // the shafts under the disks
        for (i, link) in d.links.iter().enumerate() {
            let picked = self.element == 2 * i + 1;
            let color = if picked {
                paint.strong
            } else if link.share > 0.02 {
                paint.force
            } else {
                paint.structure
            };
            let width = (1.5 + 5.0 * link.share) as f32;
            painter.line_segment(
                [to((link.x0, link.y0)), to((link.x1, link.y1))],
                look::stroke(width, color),
            );
        }
        for (i, s) in d.disks.iter().enumerate() {
            let picked = self.element == 2 * i;
            let fill = (paint.fill)(&s.role);
            painter.rect(
                Rect::from_two_pos(
                    to((s.x - DISK_WIDTH / 2.0, s.y - s.radius)),
                    to((s.x + DISK_WIDTH / 2.0, s.y + s.radius)),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(fill.r(), fill.g(), fill.b(), 110),
                look::stroke(
                    if picked { 3.0 } else { 1.0 },
                    if picked { paint.strong } else { paint.structure },
                ),
                egui::StrokeKind::Middle,
            );
        }
        let marks: Vec<Pos2> = d
            .disks
            .iter()
            .map(|s| to((s.x + DISK_WIDTH / 2.0, s.y + 0.85 * s.radius * s.mark.sin())))
            .collect();
        painter.extend(Shape::dashed_line(&marks, look::stroke(1.0, paint.strong), 5.0, 3.0));
        for p in &marks {
            painter.circle_filled(*p, 4.5, paint.strong);
        }
        let (cx, cy) = self.dial;
        let ring: Vec<Pos2> = (0..=60)
            .map(|k| {
                let a = std::f64::consts::TAU * k as f64 / 60.0;
                to((cx + DIAL * a.cos(), cy + DIAL * a.sin()))
            })
            .collect();
        painter.add(Shape::line(ring, look::stroke(1.0, paint.structure)));
        painter.line_segment(
            [to((cx, cy)), to((cx + DIAL * d.angle.sin(), cy + DIAL * d.angle.cos()))],
            look::stroke(2.0, paint.mass),
        );
        let font = FontId::proportional(12.0);
        if d.gain > 0.0 {
            painter.text(
                to((cx + DIAL, self.range.1.0 + 0.05)),
                Align2::RIGHT_BOTTOM,
                format!("twist ×{}", number(d.gain, 2)),
                font.clone(),
                paint.muted,
            );
        }
        // two lines, no wider than the dial, kept inside the drawing: on one line a long train's end disk ran into
        // it and the right edge cut it ("801.6 rpr"; #950 A11)
        let text = format!("{}\nrpm", number(d.rpm, 4));
        let galley = painter.layout(text.clone(), font, paint.muted, f32::INFINITY);
        let galley = {
            let job = egui::text::LayoutJob {
                halign: egui::Align::Center,
                ..(*galley.job).clone()
            };
            painter.layout_job(job)
        };
        let clip = painter.clip_rect();
        let top = to((cx, cy - DIAL - 0.03));
        let half = 0.5 * galley.size().x;
        let x = top.x.clamp(
            clip.left() + half + 2.0,
            (clip.right() - half - 2.0).max(clip.left() + half + 2.0),
        );
        painter.galley(pos2(x, top.y), galley, paint.muted);
        crate::shown::record("label", &text);
    }
}
