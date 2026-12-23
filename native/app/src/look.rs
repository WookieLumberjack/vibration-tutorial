//! The look: the bundled fonts (IBM Plex Sans, then STIX Two and a cut of DejaVu Sans for the glyphs Plex lacks:
//! ◂ ▸, ⌘ ⌥, arrows, sub- and superscripts like ₙ, ᵢ and ᵀ), the text at 12 px as in the
//! Python app, and a theme from `native/data/themes.json` as egui's visuals. A theme's widget colors left `null`
//! (Light's) keep egui's own light or dark ones.

use std::sync::Arc;

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, FontId, TextStyle};

use crate::data::ThemeData;

/// The body text's size (px), as `course/font_metrics.py` measures it.
pub const TEXT_PX: f32 = 12.0;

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
    v
}

/// Put `theme` on the whole app, whichever of light or dark the system asks for.
pub fn apply(ctx: &egui::Context, theme: &ThemeData) {
    let v = visuals(theme);
    ctx.set_visuals_of(egui::Theme::Light, v.clone());
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.set_theme(if theme.dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    });
}
