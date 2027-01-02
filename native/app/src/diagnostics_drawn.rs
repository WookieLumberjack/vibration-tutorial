//! The Machinery diagnostics page's body, as `gui/machine_view.py` draws it: the machine turning
//! (`vib_models::diagnostics_views::body`).
//!
//! On the left the gearbox end on: its casing, the pinion on the shaft meshing with the wheel (the eccentric pinion
//! drawn off its center, a cracked tooth marked), the accelerometer on top, and the pinion's ball bearing magnified
//! beside the gears: its races, its cage's balls and the defect, flashing as a ball strikes it. A knock shakes the
//! casing's outline. On the right the shaft side on between its bearings, the disk's whirl magnified (its scale bar),
//! the two proximity probes at the disk, a crack's tick opening and shutting, a rub's ring, a hot journal glowing at
//! bearing A. Pressing the casing knocks it (`machine` returns true).

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, pos2, vec2};
use vib_models::diagnostics::{BearingFault, GearFault};
use vib_models::diagnostics_views::{BodyView, WHIRL};
use vib_models::live_machine::ShaftFault;
use vib_models::text::number;

use crate::look;
use crate::rich;

/// The pinion's pitch radius.
const PINION: f64 = 0.5;
/// A tooth's height either side of the pitch circle.
const ADDENDUM: f64 = 0.07;
/// The wheel's center (its pitch radius 1.5 × the pinion's).
const WHEEL_X: f64 = PINION * 2.5;
/// The casing: left, bottom, width, height.
const CASING: (f64, f64, f64, f64) = (-3.5, -1.35, 5.7, 2.7);
const BEARING_X: f64 = -2.4;
const OUTER: f64 = 0.9;
const INNER: f64 = 0.5;
const BALL_PITCH: f64 = 0.7;
const BALL: f64 = 0.16;
/// The accelerometer, on top: left, bottom, width, height.
const SENSOR: (f64, f64, f64, f64) = (0.0, CASING.1 + CASING.3, 0.4, 0.3);
const SHAFT_A: f64 = 3.1;
const SHAFT_B: f64 = 6.1;
const DISK_X: f64 = 4.6;
const DISK_H: f64 = 1.0;
const DISK_W: f64 = 0.18;
/// The side view's largest drawn whirl, a WHIRL of it.
const SWING: f64 = 0.4;
const RING_GAP: f64 = 0.12;
/// The view: x from, x to, y from, y to.
const VIEW: (f64, f64, f64, f64) = (CASING.0 - 0.1, SHAFT_B + 1.1, CASING.1 - 0.2, SENSOR.1 + SENSOR.3 + 0.2);

fn circle(r: f64, x: f64, y: f64, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|k| {
            let a = TAU * k as f64 / (n - 1) as f64;
            (x + r * a.cos(), y + r * a.sin())
        })
        .collect()
}

/// A gear's outline: `teeth` trapezoids round its pitch circle, turned to `angle`.
fn gear_outline(teeth: u32, radius: f64, angle: f64, x: f64, y: f64) -> Vec<(f64, f64)> {
    let n = 4 * teeth as usize;
    let shares = [0.15, 0.35, 0.65, 0.85];
    let mut points: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let j = k % 4;
            let a = angle + (k as f64 + shares[j] - j as f64) * (TAU / n as f64);
            let r = if j == 1 || j == 2 {
                radius + ADDENDUM
            } else {
                radius - ADDENDUM
            };
            (x + r * a.cos(), y + r * a.sin())
        })
        .collect();
    points.push(points[0]);
    points
}

/// The machine as `b` has it, `height` px tall; true if the casing was pressed (a knock).
pub fn machine(ui: &mut egui::Ui, height: f32, b: &BodyView, tip: &str, paint: &dyn Fn(&str) -> Color32) -> bool {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::Role::Image,
            true,
            "The machine, turning: press the casing to knock it",
        )
    });
    let (w, h) = (VIEW.1 - VIEW.0, VIEW.3 - VIEW.2);
    let per = (rect.width() as f64 / w).min(rect.height() as f64 / h).max(1.0);
    let mid = (0.5 * (VIEW.0 + VIEW.1), 0.5 * (VIEW.2 + VIEW.3));
    let c = rect.center();
    let at = move |x: f64, y: f64| pos2(c.x + ((x - mid.0) * per) as f32, c.y - ((y - mid.1) * per) as f32);
    let from = move |p: Pos2| (mid.0 + (p.x - c.x) as f64 / per, mid.1 + (c.y - p.y) as f64 / per);
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, paint("background"));
    let path = |points: &[(f64, f64)], stroke: Stroke| {
        let p: Vec<Pos2> = points.iter().map(|(x, y)| at(*x, *y)).collect();
        painter.add(egui::Shape::line(p, stroke));
    };
    let boxed = |(x, y, w, h): (f64, f64, f64, f64)| Rect::from_two_pos(at(x, y), at(x + w, y + h));
    // a painted text, recorded for the parity check as the Python's scene's texts are
    let label = |at: Pos2, align: Align2, text: String, font: FontId, color: Color32| {
        crate::shown::record("label", &text);
        painter.text(at, align, text, font, color);
    };
    let strong = paint("strong");
    let force = paint("force");
    let muted = paint("muted");

    // the casing, its outline shaken by a knock, and the accelerometer on it
    let casing = if b.knock > 0.0 {
        look::stroke(4.0, force)
    } else {
        look::stroke(2.0, strong)
    };
    painter.rect_stroke(boxed(CASING), 0.0, casing, egui::StrokeKind::Middle);
    let sensor = paint("mass.0");
    painter.rect_filled(boxed(SENSOR), 0.0, sensor);
    let font = FontId::proportional(12.0);
    label(
        at(SENSOR.0 + SENSOR.2 + 0.1, SENSOR.1 + 0.5 * SENSOR.3),
        Align2::LEFT_CENTER,
        format!("{} m/s²", number(b.acceleration, 2)),
        font.clone(),
        strong,
    );

    // the gears
    let off = if b.gear == GearFault::Eccentric {
        (0.04 * b.pinion.cos(), 0.04 * b.pinion.sin())
    } else {
        (0.0, 0.0)
    };
    path(
        &gear_outline(b.wheel_teeth, WHEEL_X - PINION, b.wheel, WHEEL_X, 0.0),
        look::stroke(1.5, strong),
    );
    path(
        &gear_outline(b.teeth, PINION, b.pinion, off.0, off.1),
        look::stroke(2.0, paint("mass.1")),
    );
    let faint = look::stroke(1.0, paint("faint"));
    path(&circle(0.08, off.0, off.1, 73), faint);
    path(&circle(0.08, WHEEL_X, 0.0, 73), faint);
    if b.gear == GearFault::Crack {
        let p = at(off.0 + PINION * b.pinion.cos(), off.1 + PINION * b.pinion.sin());
        painter.circle_filled(p, 4.5, force);
    }

    // the bearing: the inner race turns with the shaft (its tick), the balls with the cage
    let race = look::stroke(2.0, strong);
    path(&circle(OUTER, BEARING_X, 0.0, 73), race);
    path(&circle(INNER, BEARING_X, 0.0, 73), race);
    let tick = (INNER * b.pinion.cos(), INNER * b.pinion.sin());
    path(
        &[(BEARING_X + 0.8 * tick.0, 0.8 * tick.1), (BEARING_X + tick.0, tick.1)],
        race,
    );
    let rolled: Vec<f64> = (0..b.balls)
        .map(|k| b.cage + TAU * f64::from(k) / f64::from(b.balls) - FRAC_PI_2)
        .collect();
    let ball_px = (BALL * per) as f32;
    for a in &rolled {
        painter.circle_stroke(
            at(BEARING_X + BALL_PITCH * a.cos(), BALL_PITCH * a.sin()),
            ball_px.max(2.0),
            look::stroke(1.5, strong),
        );
    }
    if let Some(defect) = b.defect {
        let r = match b.bearing {
            BearingFault::Outer => OUTER,
            BearingFault::Inner => INNER,
            _ => BALL_PITCH,
        };
        let d = if b.bearing == BearingFault::Ball {
            rolled[0] // on the first ball
        } else {
            defect - FRAC_PI_2 // from the bottom
        };
        let glow = force.gamma_multiply((0.35 + 0.65 * b.flash) as f32);
        painter.circle_filled(
            at(BEARING_X + r * d.cos(), r * d.sin()),
            (4.0 + 7.0 * b.flash) as f32,
            glow,
        );
    }
    // above the bearing, where the casing has room: under it the label crossed the casing's edge and the spall's
    // flash (#950 A11)
    label(
        at(BEARING_X, OUTER + 0.08),
        Align2::CENTER_BOTTOM,
        "Bearing (magnified)".to_string(),
        font.clone(),
        muted,
    );

    // the shaft side on, bowed through the disk's place (its vertical whirl, magnified)
    let dy = b.whirl.1.clamp(-1.0, 1.0) * SWING;
    let shaft: Vec<(f64, f64)> = (0..41)
        .map(|k| {
            let x = SHAFT_A - 0.3 + (SHAFT_B - SHAFT_A + 0.6) * k as f64 / 40.0;
            let s = ((x - SHAFT_A) / (SHAFT_B - SHAFT_A)).clamp(0.0, 1.0);
            (x, dy * (PI * s).sin())
        })
        .collect();
    if b.shaft == ShaftFault::Morton {
        painter.circle_filled(at(SHAFT_A, 0.0), 13.0, force.gamma_multiply((0.2 + 0.8 * b.hot) as f32));
    }
    for x in [SHAFT_A, SHAFT_B] {
        painter.rect_stroke(
            boxed((x - 0.15, -0.15, 0.3, 0.3)),
            0.0,
            look::stroke(2.0, strong),
            egui::StrokeKind::Middle,
        );
    }
    path(&shaft, look::stroke(3.0, strong));
    painter.rect_stroke(
        boxed((DISK_X - DISK_W, dy - DISK_H / 2.0, 2.0 * DISK_W, DISK_H)),
        0.0,
        look::stroke(2.0, paint("mass.1")),
        egui::StrokeKind::Middle,
    );
    if b.shaft == ShaftFault::Rub {
        let (y0, y1) = (DISK_H / 2.0 + RING_GAP * 0.5, -DISK_H / 2.0 - RING_GAP * 1.5);
        for y in [y0, y1] {
            path(&[(DISK_X - 0.3, y), (DISK_X + 0.3, y)], look::stroke(2.0, force));
        }
    }
    if b.shaft == ShaftFault::Crack {
        let open = 0.08 + 0.17 * b.crack_open;
        let cx = DISK_X + DISK_W + 0.25;
        path(
            &[(cx - 0.05, -open), (cx, 0.0), (cx + 0.05, -open)],
            look::stroke(3.0, force),
        );
    }
    let top = DISK_H / 2.0 + SWING + 0.1;
    let probe = look::stroke(3.0, paint("mass.2"));
    path(&[(DISK_X, top), (DISK_X, top + 0.4)], probe);
    path(&[(DISK_X + 0.2, top - 0.05), (DISK_X + 0.45, top + 0.35)], probe);
    for (text, x, y, align) in [
        ("y", DISK_X, top + 0.45, Align2::CENTER_BOTTOM),
        ("x", DISK_X + 0.45, top + 0.35, Align2::LEFT_BOTTOM),
        ("to the pinion", SHAFT_A - 0.45, -0.1, Align2::LEFT_TOP),
    ] {
        label(at(x, y), align, text.to_string(), font.clone(), muted);
    }
    // the whirl's scale bar
    let bar = (SHAFT_B, -DISK_H / 2.0 - SWING);
    path(&[bar, (bar.0, bar.1 + SWING)], look::stroke(2.0, muted));
    label(
        at(SHAFT_B + 0.12, bar.1 + SWING / 2.0),
        Align2::LEFT_CENTER,
        format!("{} µm", number(WHIRL * 1e6, 3)),
        font,
        muted,
    );

    let pressed = response.clicked()
        && response.interact_pointer_pos().is_some_and(|p| {
            let (x, y) = from(p);
            (CASING.0..=CASING.0 + CASING.2).contains(&x) && (CASING.1..=CASING.1 + CASING.3).contains(&y)
        });
    rich::tip(response, tip);
    pressed
}
