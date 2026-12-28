//! The window's icon (#950 B7, U-5), drawn at start-up rather than shipped as an image: a rounded square in the
//! first theme's link blue with a decaying swing across it, in the theme's background, the course's subject at a
//! glance.
//!
//! Working on it: `icon()` is pure; its unit test checks the size, the square's corners left clear and the swing
//! drawn.

use eframe::egui;

use crate::data;
use crate::look;

/// The icon's side, px: the platforms scale it down to their sizes.
pub const SIDE: usize = 128;

/// The icon as eframe takes it: RGBA rows, `SIDE` × `SIDE`.
pub fn icon() -> egui::IconData {
    let theme = data::themes().remove(0);
    let color = |role: &str, fallback: egui::Color32| theme.role(role).and_then(look::color).unwrap_or(fallback);
    let fill = color("link", egui::Color32::from_rgb(26, 95, 180));
    let ink = color("background", egui::Color32::WHITE);
    let n = SIDE as f32;
    let (radius, margin) = (0.22 * n, 0.04 * n);
    // the swing: x(t) = e^(−t/τ) sin(ωt) across the square, sampled as a polyline
    let points: Vec<(f32, f32)> = (0..=240)
        .map(|i| {
            let t = i as f32 / 240.0;
            let y = (-2.2 * t).exp() * (std::f32::consts::TAU * 3.0 * t).sin();
            (0.14 * n + t * 0.72 * n, 0.5 * n - y * 0.3 * n)
        })
        .collect();
    let half_width = 0.045 * n;
    let mut rgba = Vec::with_capacity(SIDE * SIDE * 4);
    for row in 0..SIDE {
        for col in 0..SIDE {
            let (x, y) = (col as f32 + 0.5, row as f32 + 0.5);
            // inside the rounded square, with a pixel's soft edge
            let (dx, dy) = (
                (x - n / 2.0).abs() - (n / 2.0 - margin - radius),
                (y - n / 2.0).abs() - (n / 2.0 - margin - radius),
            );
            let outside = (dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)) - radius;
            let cover = (0.5 - outside).clamp(0.0, 1.0);
            // on the swing, with a pixel's soft edge
            let near = points
                .windows(2)
                .map(|w| segment_distance((x, y), w[0], w[1]))
                .fold(f32::INFINITY, f32::min);
            let stroke = (half_width + 0.5 - near).clamp(0.0, 1.0);
            let mix = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * stroke).round() as u8;
            rgba.extend_from_slice(&[
                mix(fill.r(), ink.r()),
                mix(fill.g(), ink.g()),
                mix(fill.b(), ink.b()),
                (cover * 255.0).round() as u8,
            ]);
        }
    }
    egui::IconData {
        rgba,
        width: SIDE as u32,
        height: SIDE as u32,
    }
}

/// The distance from `p` to the segment from `a` to `b`.
fn segment_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (vx, vy) = (b.0 - a.0, b.1 - a.1);
    let len2 = vx * vx + vy * vy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * vx + (p.1 - a.1) * vy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - a.0 - t * vx).hypot(p.1 - a.1 - t * vy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_icon_is_a_square_with_clear_corners_and_a_swing_across_it() {
        let icon = icon();
        assert_eq!((icon.width, icon.height, icon.rgba.len()), (128, 128, 128 * 128 * 4));
        let at = |col: usize, row: usize| &icon.rgba[(row * SIDE + col) * 4..][..4];
        assert_eq!(at(0, 0)[3], 0, "the corner clear");
        assert_eq!(at(64, 8)[3], 255, "the square solid inside its margin");
        let fill = at(64, 12).to_vec();
        let swung = (0..SIDE).filter(|&row| at(30, row)[..3] != fill[..3]).count();
        assert!(swung >= 8, "the swing crosses x = 30 ({swung} px)");
    }
}
