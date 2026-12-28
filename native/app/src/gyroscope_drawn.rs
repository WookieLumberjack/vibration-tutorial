//! The Gyroscope's 3D view of the top, as `gui/gyroscope_view.py`'s `TopView` draws and handles it: an orthographic
//! projection (`rotation::project_z_up`), turned by dragging off the top (double-click puts it back), of the disk
//! (or square, or a tippe top's ball) on its stem, the axis's trail, a table's tip track, and the vectors L, ω and τ
//! (on a table, friction F).
//!
//! What the hand does it reports (`TopDid`); what each means is the view model's (`gyroscope_views`): a drag from
//! the end of the axis let go is a push (the drag in space, m, and where it was taken); the ring on the rim held and
//! dragged along it spins it up (with the spin, +1) or down (−1), reported again as the way changes, and let go.

use crate::look;
use std::f64::consts::PI;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape as EShape, Stroke, pos2, vec2};
use vib_models::gyroscope::{Shape, Top};
use vib_models::rotation::project_z_up;
use vib_models::sliding_top::RoundTop;

const GRIP_PX: f32 = 7.0; // the rim's grip's radius on screen
const NEAR_PX: f32 = 12.0; // how near a press must be to the axis's end or the rim's grip
const TURN: f64 = 0.01; // rad a pixel of drag
const YAW: f64 = 25.0 * PI / 180.0;
const PITCH: f64 = 20.0 * PI / 180.0;
const RIM: usize = 48; // points round the disk

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V3, k: f64) -> V3 {
    a.map(|v| v * k)
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// The colors it draws in, the theme's.
pub struct TopPaint {
    pub grey: Color32,
    pub strong: Color32,
    pub force: Color32,
    pub mass: [Color32; 4],
}

/// What the reader did on the top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopDid {
    Pushed(V3, V3), // the drag in space (m), and where it was taken (the axis's end, from the tip)
    SpinHeld(i32),  // +1 with the spin, −1 against it
    SpinReleased,
}

/// What a frame draws: the axis (a unit vector), the disk's mark, L, where the axis has pointed; on a table G, G
/// when the axis pointed along the trail, the tip's track on the table and the friction.
pub struct TopFrame<'a> {
    pub axis: V3,
    pub mark: V3,
    pub momentum: V3,
    pub trail: &'a [V3],
    pub centre: Option<V3>,
    pub trail_centres: &'a [V3],
    pub track: &'a [[f64; 2]],
    pub force: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    End,
    Rim,
    Turning,
}

/// The view and what it holds between frames: its turn, the top it draws and a grip taken.
pub struct TopView {
    pub yaw: f64,
    pub pitch: f64,
    pub top: Top,
    pub round: Option<RoundTop>, // on a table
    pub ball: bool,
    pub reach: f64, // the drawn axis's length (m)
    pub show_vectors: bool,
    hold: Option<(Hold, (f64, f64))>, // what the hand holds, and where it took it (view units)
    push_to: Option<(f64, f64)>,
    way: i32,
    rim_at: V3,
    end_at: V3,
    spin_dir: V3,
    drawn: bool,
}

impl Default for TopView {
    fn default() -> Self {
        let mut v = Self {
            yaw: YAW,
            pitch: PITCH,
            top: Top::default(),
            round: None,
            ball: false,
            reach: 1.0,
            show_vectors: true,
            hold: None,
            push_to: None,
            way: 0,
            rim_at: [0.0; 3],
            end_at: [0.0; 3],
            spin_dir: [0.0; 3],
            drawn: false,
        };
        v.set_top(Top::default(), None);
        v
    }
}

/// View units (m) to the screen: x from −1.25 R to 1.25 R and y from −0.75 R to 1.5 R in view, aspect kept.
#[derive(Clone, Copy)]
struct Screen {
    rect: Rect,
    per: f64,
    middle: (f64, f64),
    yaw: f64,
    pitch: f64,
}

impl Screen {
    fn view(&self, p: V3) -> (f64, f64) {
        project_z_up(&p, self.yaw, self.pitch)
    }

    fn place(&self, x: f64, y: f64) -> Pos2 {
        pos2(
            self.rect.center().x + ((x - self.middle.0) * self.per) as f32,
            self.rect.center().y - ((y - self.middle.1) * self.per) as f32,
        )
    }

    fn at(&self, p: V3) -> Pos2 {
        let (x, y) = self.view(p);
        self.place(x, y)
    }

    fn unplace(&self, p: Pos2) -> (f64, f64) {
        (
            self.middle.0 + f64::from(p.x - self.rect.center().x) / self.per,
            self.middle.1 - f64::from(p.y - self.rect.center().y) / self.per,
        )
    }
}

impl TopView {
    /// A new top or launch: its size sets the view's (`set_top`).
    pub fn set_top(&mut self, top: Top, round: Option<RoundTop>) {
        self.top = top;
        self.round = round;
        self.ball = round.is_some_and(|r| r.rim == 0.0);
        self.reach = if self.ball {
            2.4 * top.radius
        } else {
            1.6 * top.height.max(top.corner())
        };
        self.hold = None;
        self.push_to = None;
        self.drawn = false;
    }

    /// Whether a grip is held.
    pub fn held(&self) -> bool {
        matches!(self.hold, Some((Hold::End | Hold::Rim, _)))
    }

    fn screen(&self, rect: Rect) -> Screen {
        let span = 1.25 * self.reach;
        let per = (f64::from(rect.width()) / (2.0 * span)).min(f64::from(rect.height()) / (1.8 * span));
        Screen {
            rect,
            per,
            middle: (0.0, 0.3 * span),
            yaw: self.yaw,
            pitch: self.pitch,
        }
    }

    /// The screen's x and y directions, in space (`_axes`).
    fn axes(&self) -> (V3, V3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        ([cy, -sy, 0.0], [sy * sp, cy * sp, cp])
    }

    /// Where the axis's end ("end") or the rim's grip ("rim") is on the screen, in a view of `rect` (tests take them).
    pub fn press_point(&self, rect: Rect, name: &str) -> Pos2 {
        self.screen(rect)
            .at(if name == "end" { self.end_at } else { self.rim_at })
    }

    /// Where the drawn axis starts, for an axis and a center of mass G: the stem's end (the tip), or a ball's center
    /// (`_anchor`).
    fn anchor(&self, axis: V3, centre: V3) -> V3 {
        match self.round {
            None => [0.0; 3],
            Some(rt) => {
                let hub = sub(centre, scale(axis, rt.offset)); // the round tip's center
                if self.ball {
                    hub
                } else {
                    sub(hub, scale(axis, rt.radius))
                }
            }
        }
    }

    /// The top as `f` says; what the reader did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, f: &TopFrame, paint: &TopPaint, tip: &str) -> Vec<TopDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The top in 3D"));
        let response = crate::rich::tip(response, tip);
        let painter = ui.painter_at(rect);
        let did = self.hand(ui, rect, &response);
        let s = self.screen(rect);
        let r = self.reach;
        let polyline = |pts: &[V3], stroke: Stroke| {
            if pts.len() > 1 {
                painter.add(EShape::line(pts.iter().map(|p| s.at(*p)).collect(), stroke));
            }
        };

        // the table and the vertical
        let ring: Vec<f64> = (0..97).map(|i| 2.0 * PI * i as f64 / 96.0).collect();
        let table: Vec<Pos2> = ring[..96]
            .iter()
            .map(|a| s.at([1.1 * r * a.cos(), 1.1 * r * a.sin(), 0.0]))
            .collect();
        let g = paint.grey;
        painter.add(EShape::convex_polygon(
            table,
            Color32::from_rgba_unmultiplied(g.r(), g.g(), g.b(), 40),
            look::stroke(1.0, g),
        ));
        painter.extend(EShape::dotted_line(
            &[s.at([0.0; 3]), s.at([0.0, 0.0, 1.15 * r])],
            g,
            4.0,
            0.8,
        ));

        let top = self.top;
        let here = f.centre.map_or([0.0; 3], |c| [c[0], c[1], 0.0]);
        let gc = f.centre.map_or(scale(f.axis, top.height), |c| sub(c, here));
        let anchor = self.anchor(f.axis, gc);
        let side = cross(f.axis, f.mark);
        let circle = |c: V3, radius: f64| -> Vec<V3> {
            (0..=RIM)
                .map(|i| 2.0 * PI * i as f64 / RIM as f64)
                .map(|a| add(c, add(scale(f.mark, radius * a.cos()), scale(side, radius * a.sin()))))
                .collect()
        };

        // the trail and the track
        if !f.trail.is_empty() {
            let ends: Vec<V3> = f
                .trail
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let e = scale(*a, r);
                    match f.trail_centres.get(i) {
                        Some(c) if f.centre.is_some() => add(e, self.anchor(*a, [0.0, 0.0, c[2]])),
                        _ => e,
                    }
                })
                .collect();
            polyline(&ends, look::stroke(1.5, paint.mass[1]));
        }
        if !f.track.is_empty() {
            let flat: Vec<V3> = f.track.iter().map(|p| [p[0] - here[0], p[1] - here[1], 0.0]).collect();
            polyline(&flat, look::stroke(1.5, paint.mass[2]));
        }

        // the body
        let fill = {
            let m = paint.mass[0];
            Color32::from_rgba_unmultiplied(m.r(), m.g(), m.b(), 110)
        };
        let strong3 = look::stroke(3.0, paint.strong);
        let (rim, spoke, start): (Vec<V3>, [V3; 2], V3) = if self.ball {
            let rt = self.round.expect("a ball is only ever on a table");
            // its outline is a circle on the screen whatever the view; its equator turns with it
            let c = s.at(anchor);
            painter.circle_filled(c, (rt.radius * s.per) as f32, fill);
            (
                circle(anchor, rt.radius),
                [anchor, add(anchor, scale(f.mark, rt.radius))],
                anchor,
            )
        } else {
            let rim: Vec<V3> = if top.shape == Shape::Disc {
                circle(gc, top.radius)
            } else {
                let across = if top.shape == Shape::Rectangle {
                    top.breadth
                } else {
                    top.radius
                };
                [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]]
                    .iter()
                    .map(|k| {
                        add(
                            gc,
                            add(scale(f.mark, 0.5 * k[0] * top.radius), scale(side, 0.5 * k[1] * across)),
                        )
                    })
                    .collect()
            };
            let outline: Vec<Pos2> = rim.iter().map(|p| s.at(*p)).collect();
            painter.add(EShape::convex_polygon(
                outline[..outline.len() - 1].to_vec(),
                fill,
                Stroke::NONE,
            ));
            let k = if top.shape == Shape::Disc { 1.0 } else { 0.5 };
            if let Some(rt) = self.round {
                let hub = s.at(add(anchor, scale(f.axis, rt.radius)));
                painter.circle_stroke(hub, (rt.radius * s.per) as f32, look::stroke(2.0, paint.strong));
            }
            polyline(&[anchor, gc], strong3);
            (rim, [gc, add(gc, scale(f.mark, k * top.radius))], gc)
        };
        polyline(&rim, look::stroke(2.0, paint.mass[0]));
        polyline(&spoke, strong3);
        let end = add(anchor, scale(f.axis, r));
        polyline(&[start, end], look::stroke(1.5, paint.strong));

        // the vectors
        if self.show_vectors && norm(f.momentum) > 0.0 {
            let origin = if f.centre.is_none() { [0.0; 3] } else { gc };
            let along = dot(f.momentum, f.axis);
            let (i1, i3) = match self.round {
                None => (top.transverse(), top.polar()),
                Some(rt) => (rt.central, rt.polar),
            };
            let mut omega = add(
                scale(f.momentum, 1.0 / i1),
                scale(f.axis, (1.0 / i3 - 1.0 / i1) * along),
            );
            if self.round.is_none() && !top.symmetric() {
                omega = add(
                    omega,
                    scale(side, (1.0 / top.second() - 1.0 / i1) * dot(f.momentum, side)),
                );
            }
            let third = match self.round {
                None => scale(cross(f.axis, [0.0, 0.0, 1.0]), -top.weight_moment()),
                Some(_) => f.force.map_or([0.0; 3], |v| [v[0], v[1], 0.0]),
            };
            let font = FontId::proportional(crate::look::TEXT_PX);
            let third_name = if self.round.is_some() { "F" } else { "τ" };
            for (v, length, color, name) in [
                (f.momentum, 1.25 * r, paint.force, "L"),
                (omega, 1.05 * r, paint.mass[2], "ω"),
                (third, 0.6 * r, paint.mass[3], third_name),
            ] {
                let n = norm(v);
                if n < 1e-12 {
                    continue;
                }
                let tip = add(origin, scale(v, length / n));
                polyline(&[origin, tip], look::stroke(2.5, color));
                crate::shown::record("label", name);
                painter.text(
                    s.at(add(origin, scale(sub(tip, origin), 1.1))),
                    Align2::CENTER_CENTER,
                    name,
                    font.clone(),
                    color,
                );
            }
        }

        // the axis's end, a push's drag, the rim's grip
        painter.circle_filled(s.at(end), 3.5, paint.mass[1]);
        if let (Some((Hold::End, from)), Some(to)) = (self.hold, self.push_to) {
            painter.line_segment(
                [s.place(from.0, from.1), s.place(to.0, to.1)],
                look::stroke(2.5, paint.force),
            );
        }
        self.place_grip(f.axis, gc, f.momentum, end);
        painter.circle_stroke(s.at(self.rim_at), GRIP_PX, look::stroke(2.0, paint.strong));
        self.drawn = true;
        did
    }

    /// The rim's grip, where the rim crosses the horizontal through G (it doesn't spin with the disk), and the way the
    /// rim moves there as it spins (`_place_grip`).
    fn place_grip(&mut self, axis: V3, gc: V3, momentum: V3, end: V3) {
        let across = cross([0.0, 0.0, 1.0], axis);
        let size = norm(across);
        let across = if size > 1e-9 {
            scale(across, 1.0 / size)
        } else {
            [1.0, 0.0, 0.0]
        };
        let rim = match self.round {
            Some(rt) if self.ball => rt.radius,
            _ => self.top.corner(),
        };
        self.rim_at = add(gc, scale(across, rim));
        let spin = dot(momentum, axis);
        self.spin_dir = scale(cross(axis, across), if spin >= 0.0 { 1.0 } else { -1.0 });
        self.end_at = end;
    }

    fn hit(&self, rect: Rect, at: Pos2) -> Option<Hold> {
        if !self.drawn {
            return None;
        }
        if self.press_point(rect, "end").distance(at) <= NEAR_PX {
            return Some(Hold::End);
        }
        if self.press_point(rect, "rim").distance(at) <= NEAR_PX {
            return Some(Hold::Rim);
        }
        None
    }

    fn dragged(&self, from: (f64, f64), to: (f64, f64)) -> V3 {
        let (ex, ey) = self.axes();
        add(scale(ex, to.0 - from.0), scale(ey, to.1 - from.1))
    }

    fn hand(&mut self, ui: &egui::Ui, rect: Rect, response: &egui::Response) -> Vec<TopDid> {
        let s = self.screen(rect);
        let mut did = Vec::new();
        if response.double_clicked() {
            self.yaw = YAW;
            self.pitch = PITCH;
        }
        let on = response.hover_pos().is_some_and(|p| self.hit(rect, p).is_some());
        crate::grip::body(response, on);
        if response.drag_started()
            && let Some(at) = ui
                .input(|i| i.pointer.press_origin())
                .or(response.interact_pointer_pos())
        {
            let what = self.hit(rect, at).unwrap_or(Hold::Turning);
            self.hold = Some((what, s.unplace(at)));
            self.way = 0;
            self.push_to = None;
        }
        if response.dragged()
            && let (Some((what, from)), Some(at)) = (self.hold, response.interact_pointer_pos())
        {
            let pos = s.unplace(at);
            match what {
                Hold::Turning => {
                    let d = response.drag_delta();
                    self.yaw = (self.yaw + TURN * f64::from(d.x)).rem_euclid(2.0 * PI);
                    self.pitch = (self.pitch + TURN * f64::from(d.y)).clamp(-PI / 2.0, PI / 2.0);
                }
                Hold::End => self.push_to = Some(pos),
                Hold::Rim => {
                    let along = dot(self.dragged(from, pos), self.spin_dir);
                    let px = 1.0 / s.per;
                    let way = if along.abs() < 2.0 * px {
                        0
                    } else if along > 0.0 {
                        1
                    } else {
                        -1
                    };
                    if way != 0 && way != self.way {
                        self.way = way;
                        did.push(TopDid::SpinHeld(way));
                    }
                }
            }
        }
        if response.drag_stopped()
            && let Some((what, from)) = self.hold.take()
        {
            match what {
                Hold::End => {
                    let to = self
                        .push_to
                        .take()
                        .or(response.interact_pointer_pos().map(|p| s.unplace(p)))
                        .unwrap_or(from);
                    let drag = self.dragged(from, to);
                    if norm(drag) > 0.0 {
                        did.push(TopDid::Pushed(drag, self.end_at));
                    }
                }
                Hold::Rim if self.way != 0 => {
                    self.way = 0;
                    did.push(TopDid::SpinReleased);
                }
                _ => {}
            }
            self.push_to = None;
        }
        did
    }
}
