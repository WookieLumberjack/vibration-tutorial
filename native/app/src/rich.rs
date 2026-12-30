//! The course's rich text laid out for egui: the notes', trials' and tips' Qt rich text, as far as they use it.
//! `<m>` (maths) and `<i>` are italic, `<b>` and `<h3>` (a heading, on a line of its own) strong, `<sub>` and `<sup>` smaller and lowered or raised; `<p>` and
//! `<br>` break lines; any other tag (a link's) keeps its text; `&lt;`, `&gt;`, `&amp;`, `&nbsp;`, `&quot;` and
//! `&#39;` are their characters; `<span role="…">` (`text::tint`'s) takes a theme role's color where the page gives
//! its colors (`painted`). What isn't markup is text.

use eframe::egui::{self, Align, Color32, FontId, TextFormat, text::LayoutJob};

use crate::look::TEXT_PX;

/// `text` with its markup stripped: a plain string (a tooltip's first line, a test's comparison).
pub fn plain(text: &str) -> String {
    let mut out = String::new();
    for (piece, _) in pieces(text) {
        out.push_str(&piece);
    }
    out.trim().to_string()
}

#[derive(Clone, Copy, Default)]
struct Style {
    italic: u8,
    strong: u8,
    sub: u8,
    sup: u8,
}

/// The text's runs, each with its style.
fn pieces(text: &str) -> Vec<(String, Style)> {
    pieces_with_roles(text).into_iter().map(|(s, st, _)| (s, st)).collect()
}

/// The text's runs, each with its style and the role of the innermost `<span role="…">` around it.
fn pieces_with_roles(text: &str) -> Vec<(String, Style, Option<String>)> {
    let (mut out, mut style, mut run) = (Vec::new(), Style::default(), String::new());
    let mut roles: Vec<Option<String>> = Vec::new();
    let mut rest = text;
    let flush =
        |run: &mut String, out: &mut Vec<(String, Style, Option<String>)>, style: Style, roles: &[Option<String>]| {
            if !run.is_empty() {
                out.push((std::mem::take(run), style, roles.iter().rev().flatten().next().cloned()));
            }
        };
    while let Some(c) = rest.chars().next() {
        if c == '<'
            && let Some(end) = rest.find('>')
        {
            let tag = &rest[1..end];
            let closing = tag.starts_with('/');
            let name: String = tag
                .trim_start_matches('/')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect::<String>()
                .to_ascii_lowercase();
            let step = |n: &mut u8| {
                if closing { *n = n.saturating_sub(1) } else { *n += 1 }
            };
            flush(&mut run, &mut out, style, &roles);
            match name.as_str() {
                "span" if closing => {
                    roles.pop();
                }
                "span" => roles.push(
                    tag.split("role=\"")
                        .nth(1)
                        .and_then(|r| r.split('"').next())
                        .map(str::to_string),
                ),
                "m" | "i" | "em" => step(&mut style.italic),
                "b" | "strong" => step(&mut style.strong),
                "sub" => step(&mut style.sub),
                "sup" => step(&mut style.sup),
                "p" if closing => run.push_str("\n\n"),
                "br" => run.push('\n'),
                "li" if !closing => run.push_str("\n• "),
                "ul" if closing => run.push_str("\n\n"),
                "h3" if closing => {
                    step(&mut style.strong);
                    run.push('\n');
                }
                "h3" => {
                    run.push_str("\n\n");
                    step(&mut style.strong);
                }
                _ => {}
            }
            rest = &rest[end + 1..];
            continue;
        }
        // an entity's name is short: look for its ';' in the next 8 bytes, cut at a character's edge
        let reach = (0..=rest.len().min(8))
            .rev()
            .find(|i| rest.is_char_boundary(*i))
            .unwrap_or(0);
        if c == '&'
            && let Some(end) = rest[..reach].find(';')
        {
            let ch = match &rest[1..end] {
                "lt" => Some('<'),
                "gt" => Some('>'),
                "amp" => Some('&'),
                "nbsp" => Some('\u{a0}'),
                "quot" => Some('"'),
                "#39" | "apos" => Some('\''),
                _ => None,
            };
            if let Some(ch) = ch {
                run.push(ch);
                rest = &rest[end + 1..];
                continue;
            }
        }
        run.push(c);
        rest = &rest[c.len_utf8()..];
    }
    flush(&mut run, &mut out, style, &roles);
    // paragraphs: no blank lines at the ends, at most one between
    let mut joined: Vec<(String, Style, Option<String>)> = Vec::new();
    for (mut s, st, role) in out {
        while s.contains("\n\n\n") {
            s = s.replace("\n\n\n", "\n\n");
        }
        joined.push((s, st, role));
    }
    if let Some((s, _, _)) = joined.first_mut() {
        *s = s.trim_start().to_string();
    }
    if let Some((s, _, _)) = joined.last_mut() {
        *s = s.trim_end().to_string();
    }
    joined
}

/// The text as a layout job in `color` (`strong` for `<b>`), wrapped at `width`.
pub fn job(text: &str, color: Color32, strong: Color32, width: f32) -> LayoutJob {
    painted_job(text, color, strong, width, &|_| None)
}

/// As `job`, a `<span role="…">`'s run in `paint`'s color for its role (where it gives one).
pub fn painted_job(
    text: &str,
    color: Color32,
    strong: Color32,
    width: f32,
    paint: &dyn Fn(&str) -> Option<Color32>,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = width;
    for (piece, style, role) in pieces_with_roles(text) {
        let tinted = role.as_deref().and_then(paint);
        let small = style.sub > 0 || style.sup > 0;
        job.append(
            &piece,
            0.0,
            TextFormat {
                font_id: FontId::proportional(if small { TEXT_PX - 3.0 } else { TEXT_PX }),
                color: tinted.unwrap_or(if style.strong > 0 { strong } else { color }),
                italics: style.italic > 0,
                valign: if style.sub > 0 {
                    Align::BOTTOM
                } else if style.sup > 0 {
                    Align::TOP
                } else {
                    Align::Center
                },
                ..Default::default()
            },
        );
    }
    job
}

/// A wrapped label of rich text, in the theme's text colors (`weak`: muted).
pub fn label(ui: &mut egui::Ui, text: &str, weak: bool) -> egui::Response {
    let v = ui.visuals();
    let color = if weak { v.weak_text_color() } else { v.text_color() };
    let job = job(text, color, v.strong_text_color(), ui.available_width());
    ui.add(egui::Label::new(job).wrap())
}

/// The height `label` would take for `text` across the width left in `ui`: room to keep for a readout that may
/// wrap past two lines in a narrow center.
pub fn label_height(ui: &egui::Ui, text: &str) -> f32 {
    let v = ui.visuals();
    let job = job(text, v.text_color(), v.strong_text_color(), ui.available_width());
    ui.fonts_mut(|f| f.layout_job(job)).size().y
}

/// As `label`, on one line, never wrapped: a control's short name in a grid (#950 A11: Shock's "Duration:" wrapped
/// in its narrow column).
pub fn line(ui: &mut egui::Ui, text: &str, weak: bool) -> egui::Response {
    let v = ui.visuals();
    let color = if weak { v.weak_text_color() } else { v.text_color() };
    let job = job(text, color, v.strong_text_color(), f32::INFINITY);
    ui.add(egui::Label::new(job).extend())
}

/// As `label`, a `<span role="…">`'s run in its role's color (`paint`).
pub fn painted(ui: &mut egui::Ui, text: &str, weak: bool, paint: &dyn Fn(&str) -> Color32) -> egui::Response {
    let v = ui.visuals();
    let color = if weak { v.weak_text_color() } else { v.text_color() };
    let job = painted_job(text, color, v.strong_text_color(), ui.available_width(), &|r| {
        Some(paint(r))
    });
    ui.add(egui::Label::new(job).wrap())
}

/// Hover text for a widget, laid out from rich text, and its AccessKit description (read out, not mouse-only).
pub fn tip(response: egui::Response, text: &str) -> egui::Response {
    if text.is_empty() {
        return response;
    }
    // Read out too, not mouse-only: the tooltip is the widget's AccessKit description.
    let said = plain(text);
    response
        .ctx
        .accesskit_node_builder(response.id, |b| b.set_description(said));
    let text = text.to_string();
    response.on_hover_ui(move |ui| {
        ui.set_max_width(320.0);
        label(ui, &text, false);
    })
}

/// An energy ledger's row name: its square in the curve's color, the name in the text's, as the Python's ledger.
pub fn ledger_name(ui: &egui::Ui, name: &str, color: egui::Color32) -> egui::text::LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let mut job = egui::text::LayoutJob::default();
    job.append("■ ", 0.0, egui::TextFormat::simple(font.clone(), color));
    job.append(name, 0.0, egui::TextFormat::simple(font, ui.visuals().text_color()));
    job
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markup_goes_and_the_text_stays() {
        assert_eq!(
            plain("<p><m>f<sub>n</sub></m> = 3.18 Hz &amp; e<sup>−2πζ</sup>.</p><p>Next.</p>"),
            "fn = 3.18 Hz & e−2πζ.\n\nNext."
        );
        assert_eq!(plain("a <a href=\"page:x#y\">link</a> &lt;b&gt;"), "a link <b>");
    }

    #[test]
    fn an_entity_before_a_wide_character_reads_whole() {
        // the look-ahead for its ';' must not cut √ (three bytes) in two
        assert_eq!(plain("I₃ω₃ &gt; 2√(I₁mgl) & √√√"), "I₃ω₃ > 2√(I₁mgl) & √√√");
    }
}
