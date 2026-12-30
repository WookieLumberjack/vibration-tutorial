//! The look: the bundled fonts (IBM Plex Sans, then STIX Two and a cut of DejaVu Sans for the glyphs Plex lacks:
//! ◂ ▸, ⌘ ⌥, arrows, sub- and superscripts like ₙ, ᵢ and ᵀ; Plex's bold for the headings), the text at 12 px as in the
//! Python app, and a theme from `native/data/themes.json` as egui's visuals. A theme's widget colors left `null`
//! (Light's) keep egui's own light or dark ones.

use std::cell::Cell;
use std::sync::Arc;

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, FontId, TextStyle};

use crate::data::ThemeData;

/// The body text's size (px), as `course/font_metrics.py` measures it.
pub const TEXT_PX: f32 = 12.0;

/// The bold family's name, for a group's heading (`controls::heading`).
pub const BOLD: &str = "bold";

/// IBM Plex Sans for the text, STIX Two Text behind it for maths glyphs, then DejaVu Sans's symbol blocks
/// (`fonts/`, with its license); egui's own fonts after them.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let faces: [(&str, &'static [u8]); 3] = [
        (
            "plex",
            include_bytes!("../../../src/vib_tutorial/fonts/IBMPlexSans-Regular.otf"),
        ),
        (
            "stix",
            include_bytes!("../../../src/vib_tutorial/fonts/STIXTwoText-Regular.otf"),
        ),
        ("symbols", include_bytes!("../fonts/DejaVuSans-Symbols.ttf")),
    ];
    for (i, (name, bytes)) in faces.into_iter().enumerate() {
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_static(bytes)));
        for family in [FontFamily::Proportional, FontFamily::Monospace] {
            let list = fonts.families.entry(family.clone()).or_default();
            if family == FontFamily::Proportional {
                list.insert(i, name.into());
            } else {
                list.push(name.into());
            }
        }
    }
    // the headings' face (`controls::heading`, #950 U3-10): Plex's bold, then the same faces behind it for the glyphs
    // it lacks
    fonts.font_data.insert(
        BOLD.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../../src/vib_tutorial/fonts/IBMPlexSans-Bold.otf"
        ))),
    );
    let mut bold = vec![BOLD.to_string()];
    bold.extend(fonts.families[&FontFamily::Proportional].iter().cloned());
    fonts.families.insert(FontFamily::Name(BOLD.into()), bold);
    ctx.set_fonts(fonts);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(TEXT_PX - 2.0)),
            (TextStyle::Body, FontId::proportional(TEXT_PX)),
            (TextStyle::Button, FontId::proportional(TEXT_PX)),
            (TextStyle::Monospace, FontId::monospace(TEXT_PX)),
            (TextStyle::Heading, FontId::proportional(TEXT_PX + 5.0)),
        ]
        .into();
        // a scroll bar shows, faintly, while nothing hovers it: egui's floating ones vanish, so a matrix cut at the
        // pane's edge gave no sign it scrolls (#950 A11)
        style.spacing.scroll.dormant_handle_opacity = 0.5;
        style.spacing.scroll.dormant_background_opacity = 0.2;
    });
}

/// `#rrggbb` as a color.
pub fn color(hex: &str) -> Option<Color32> {
    let h = hex.strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    Some(Color32::from_rgb(byte(0)?, byte(2)?, byte(4)?))
}

/// The theme as egui's visuals: egui's light or dark ones, with each widget color the theme sets.
pub fn visuals(theme: &ThemeData) -> egui::Visuals {
    let mut v = if theme.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let role = |name: &str| theme.role(name).and_then(color);
    if let Some(c) = role("window") {
        v.panel_fill = c;
        v.window_fill = c;
    }
    if let Some(c) = role("base") {
        v.extreme_bg_color = c;
        v.text_edit_bg_color = Some(c);
    }
    if let Some(c) = role("alt_base") {
        v.faint_bg_color = c;
    }
    if let Some(c) = role("button") {
        v.widgets.inactive.weak_bg_fill = c;
        v.widgets.inactive.bg_fill = c;
    }
    if let Some(c) = role("text") {
        v.override_text_color = Some(c);
    }
    if let Some(c) = role("highlight") {
        v.selection.bg_fill = c;
    }
    if let Some(c) = role("highlighted_text") {
        v.selection.stroke.color = c;
    }
    if let Some(c) = role("link") {
        v.hyperlink_color = c;
    }
    // egui's weak text is its text at 60 % alpha, 2.9:1 on Light's panel: the theme's muted gray reads at 4.5:1
    // or more on every ground, as the Python's `theming.mute` (#950 A7, `tests/contrast.rs`)
    if let Some(c) = role("muted") {
        v.weak_text_color = Some(c);
    }
    // A control at rest (a button, a box, a check box, a combo) has an edge at 3:1 or more on the panel: its fill
    // alone is about 1.2:1 there, so it barely showed (#950 U3-8, `tests/contrast.rs`). The muted gray, as the
    // number boxes' frame (`controls::framed`).
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, v.weak_text_color());
    v
}

thread_local! {
    /// The theme's `line_scale` and `marker_scale` (`set_scales`).
    static SCALES: Cell<(f32, f32)> = const { Cell::new((1.0, 1.0)) };
}

/// The theme's line and marker scales, for what's drawn from now on: the Projector theme's wider lines and larger
/// markers (2 and 1.4; every other theme's 1), as the Python's `plot_patches.mkPen` scales every pen. The plots'
/// series take them (`plots::line`, `dots`), and so does every stroke a drawn body makes (`stroke`).
pub fn set_scales(theme: &ThemeData) {
    let scale = |name: &str| theme.number(name).filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0) as f32;
    SCALES.set((scale("line_scale"), scale("marker_scale")));
}

/// Lines' widths times this.
pub fn line_scale() -> f32 {
    SCALES.get().0
}

/// Markers' sizes times this.
pub fn marker_scale() -> f32 {
    SCALES.get().1
}

/// A stroke `width` wide in the usual themes, wider in the Projector's (`set_scales`).
pub fn stroke(width: f32, color: impl Into<Color32>) -> egui::Stroke {
    egui::Stroke::new(width * line_scale(), color)
}

/// Put `theme` on the whole app, whichever of light or dark the system asks for.
pub fn apply(ctx: &egui::Context, theme: &ThemeData) {
    set_scales(theme);
    let v = visuals(theme);
    ctx.set_visuals_of(egui::Theme::Light, v.clone());
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.set_theme(if theme.dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_projector_draws_wider_lines_and_larger_markers() {
        // #950 A3: declared in themes.json, applied by every drawn stroke and the plots' series
        for theme in crate::data::themes() {
            set_scales(&theme);
            let (line, marker) = if theme.name == "Projector" {
                (2.0, 1.4)
            } else {
                (1.0, 1.0)
            };
            assert_eq!((line_scale(), marker_scale()), (line, marker), "{}", theme.name);
            assert_eq!(stroke(1.5, Color32::RED).width, 1.5 * line, "{}", theme.name);
        }
        SCALES.set((1.0, 1.0));
    }
}
