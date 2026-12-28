//! HTML text as Python's `html` module writes and reads it.

use std::sync::LazyLock;

use regex::Regex;

/// `text` escaped for HTML, quotes too (`html.escape(text, quote=True)`).
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(c),
        }
    }
    out
}

/// `text` with its character references read.
pub fn unescape(text: &str) -> String {
    html_escape::decode_html_entities(text).into_owned()
}

pub static TAGS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());

/// A fragment's text: its tags dropped, its references read, trimmed.
pub fn text(fragment: &str) -> String {
    unescape(&TAGS.replace_all(fragment, "")).trim().to_string()
}

/// A fragment's words, one space apart: its tags spaces.
pub fn words(fragment: &str) -> String {
    unescape(&TAGS.replace_all(fragment, " "))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
