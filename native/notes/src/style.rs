//! `notes.css`: the fonts, every theme's colors as CSS variables, and the page's look (`notes_static/notes.css`).

use std::fs;

use serde_json::Value;

use crate::data::{Course, Field, Theme, read};
use crate::maths::INLINE_SIZE;

pub const TEXT_PX: u32 = 16; // the text's size in a browser

/// A theme's name as the stylesheet and `?theme=` spell it.
pub fn slug(theme: &str) -> String {
    theme.to_lowercase().replace(' ', "-")
}

fn value<'a>(theme: &'a Theme, key: &str) -> Option<&'a Value> {
    theme.get(key).and_then(Field::value)
}

fn name(theme: &Theme) -> &str {
    value(theme, "name").and_then(Value::as_str).unwrap_or_default()
}

fn dark(theme: &Theme) -> bool {
    value(theme, "dark").and_then(Value::as_bool).unwrap_or(false)
}

/// Every color role of `theme` by its CSS name ("mass-0", "energy-added", "force"), and the page's own: its
/// text, background and links (Light keeps the platform's palette for those, so they fall back to the plots').
pub fn color_roles(theme: &Theme) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let color = |v: &Value| v.as_str().filter(|s| s.starts_with('#')).map(str::to_string);
    for (field, value) in &theme.0 {
        if field == "method" {
            continue; // worked out by the theme, not one of its fields
        }
        let role = field.replace('_', "-");
        match value {
            Field::Other(Value::String(s)) if s.starts_with('#') => out.push((role, s.clone())),
            Field::Other(Value::Array(list)) if !list.is_empty() && list.iter().all(Value::is_string) => {
                out.extend(
                    list.iter()
                        .enumerate()
                        .map(|(i, v)| (format!("{role}-{i}"), v.as_str().unwrap().to_string())),
                );
            }
            // A mapping keyed by name (`energy`); `block_tints`' keys are pairs ("b|i"), which the Python skips.
            Field::Map(map) if map.0.iter().all(|(k, v)| !k.contains('|') && v.is_string()) => {
                out.extend(
                    map.0
                        .iter()
                        .map(|(k, v)| (format!("{role}-{k}"), v.as_str().unwrap().to_string())),
                );
            }
            _ => {}
        }
    }
    let field = |k: &str| value(theme, k).and_then(color);
    let mass0 = value(theme, "mass").and_then(|m| m.get(0)).and_then(color);
    out.push((
        "page-text".into(),
        field("text").or(field("foreground")).unwrap_or_default(),
    ));
    out.push((
        "page-background".into(),
        field("base").or(field("background")).unwrap_or_default(),
    ));
    out.push(("page-link".into(), field("link").or(mass0).unwrap_or_default()));
    out
}

fn variables(theme: &Theme) -> String {
    let roles: Vec<String> = color_roles(theme).iter().map(|(k, v)| format!("--{k}: {v}")).collect();
    format!(
        "color-scheme: {}; {}",
        if dark(theme) { "dark" } else { "light" },
        roles.join("; ")
    )
}

fn font_faces(course: &Course) -> String {
    let mut fonts: Vec<String> = fs::read_dir(course.sources.package.join("webfonts"))
        .expect("the package's webfonts")
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.ends_with(".woff2"))
        .collect();
    fonts.sort();
    fonts
        .iter()
        .map(|file| {
            let family = if file.starts_with("STIX") { "STIX Two Text" } else { "IBM Plex Sans" };
            let stem = file.trim_end_matches(".woff2").split_once('-').map_or("", |(_, s)| s);
            let weight = if stem.contains("Bold") { "bold" } else { "normal" };
            let slant = if stem.contains("Italic") { "italic" } else { "normal" };
            format!(
                "@font-face {{ font-family: '{family}'; src: url('fonts/{file}') format('woff2'); font-weight: {weight}; font-style: {slant}; }}"
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `notes.css`: `default` paints a page nothing chooses for (a system set to dark gets Dark when `default` is
/// light); `<html data-theme="…">` picks any theme by its `slug`; printed, a page is in Light.
pub fn stylesheet(course: &Course, default: &str) -> String {
    let theme = |n: &str| {
        course
            .themes
            .iter()
            .find(|t| name(t) == n)
            .unwrap_or_else(|| panic!("no theme {n}"))
    };
    let mut blocks = vec![format!(":root {{ {} }}", variables(theme(default)))];
    if !dark(theme(default)) {
        blocks.push(format!(
            "@media (prefers-color-scheme: dark) {{ :root:not([data-theme]) {{ {} }} }}",
            variables(theme("Dark"))
        ));
    }
    blocks.extend(
        course
            .themes
            .iter()
            .map(|t| format!(":root[data-theme=\"{}\"] {{ {} }}", slug(name(t)), variables(t))),
    );
    let printed = format!(
        "@media print {{ :root, :root[data-theme] {{ {}; }} }}",
        variables(theme("Light"))
    );
    let sizes = format!(":root {{ --text-size: {TEXT_PX}px; --inline-maths: {INLINE_SIZE}em; }}");
    let rules = read(&course.sources.package.join("notes_static").join("notes.css"));
    let mut parts = vec![font_faces(course)];
    parts.extend(blocks);
    parts.extend([sizes, printed, rules]);
    parts.join("\n")
}
