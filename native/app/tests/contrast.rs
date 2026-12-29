//! The themes read (#950 A7, in place of the Python app's Qt-only check): every curve the reader meets
//! first at 3:1 or more on its plot's background, a control's edge at 3:1 or more on the panel (#950 U3-8), and the
//! text the app draws at 4.5:1 or more on every ground it draws it on (WCAG 2's ratios, `style.contrast`).

use eframe::egui::Color32;
use vib_app::data;
use vib_app::look;

/// The masses and modes a reader meets first (the default chain's), as `test_style.MASSES`.
const FIRST: usize = 4;

/// WCAG 2's relative luminance.
fn luminance(c: Color32) -> f64 {
    let lin = |v: u8| {
        let s = f64::from(v) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
}

/// `c` (premultiplied, as egui keeps it) drawn over the opaque `ground`: what the eye gets.
fn over(c: Color32, ground: Color32) -> Color32 {
    let keep = 255 - u16::from(c.a());
    let mix = |top: u8, under: u8| (u16::from(top) + (u16::from(under) * keep + 127) / 255).min(255) as u8;
    Color32::from_rgb(mix(c.r(), ground.r()), mix(c.g(), ground.g()), mix(c.b(), ground.b()))
}

/// WCAG 2's contrast ratio, 1 to 21, of `a` drawn on `b`.
fn contrast(a: Color32, b: Color32) -> f64 {
    let a = over(a, b);
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

#[test]
fn the_contrast_ratio_is_wcags() {
    assert!((contrast(Color32::BLACK, Color32::WHITE) - 21.0).abs() < 1e-9);
    assert!((contrast(Color32::from_rgb(0x76, 0x76, 0x76), Color32::WHITE) - 4.54).abs() < 0.01);
}

#[test]
fn the_first_curves_read_on_the_background() {
    for theme in data::themes() {
        let ground = theme.role("background").and_then(look::color).expect("a background");
        for list in ["mass", "mode"] {
            for k in 0..FIRST {
                let hex = theme.role(&format!("{list}.{k}")).expect("a color");
                let c = look::color(hex).expect("#rrggbb");
                assert!(
                    contrast(c, ground) >= 3.0,
                    "{} {list}.{k} {hex}: {:.2}",
                    theme.name,
                    contrast(c, ground)
                );
            }
        }
    }
}

#[test]
fn a_controls_edge_reads_on_the_panel() {
    // WCAG 2.1's 1.4.11: a control's boundary at 3:1 against what's beside it (#950 U3-8)
    for theme in data::themes() {
        let v = look::visuals(&theme);
        let edge = v.widgets.inactive.bg_stroke;
        assert!(edge.width >= 1.0, "{}: a control at rest has an edge", theme.name);
        for (ground, g) in [("panel", v.panel_fill), ("window", v.window_fill)] {
            let r = contrast(edge.color, g);
            assert!(r >= 3.0, "{}: a control's edge on the {ground}: {r:.2}", theme.name);
        }
    }
}

#[test]
fn the_text_reads_on_every_ground() {
    let mut low = Vec::new();
    for theme in data::themes() {
        let v = look::visuals(&theme);
        let grounds = [
            ("panel", v.panel_fill),
            ("window", v.window_fill),
            ("text field", v.text_edit_bg_color()),
        ];
        let role = |name: &str| theme.role(name).and_then(look::color).expect(name);
        let texts = [
            ("text", v.text_color()),
            ("weak text", v.weak_text_color()),
            ("link", v.hyperlink_color),
            ("muted", role("muted")),
        ];
        for (ground, g) in grounds {
            for (what, c) in texts {
                let r = contrast(c, g);
                if r < 4.5 {
                    low.push(format!("{}: {what} {c:?} on the {ground} {g:?}: {r:.2}", theme.name));
                }
            }
        }
        // the plots' own text (ticks, legends, readouts) on the plots' background
        let plot = role("background");
        for what in ["foreground", "muted", "strong"] {
            let r = contrast(role(what), plot);
            if r < 4.5 {
                low.push(format!("{}: {what} on the plots' background: {r:.2}", theme.name));
            }
        }
    }
    assert!(low.is_empty(), "under 4.5:1:\n{}", low.join("\n"));
}
