//! A page's notes as `links.load_notes` and `notes_pages.page_html` make them: the theory file's own tags written
//! out (`<eq>`, `<before>`, `<takeaways>`, `<goals>`, `<recap>`, `<derivation>`, `<notation>`, `<cite>` and
//! `<reading>`, `<m>`), each `<!--PART-->` filled, its headings anchored and its "Next" line after them.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::{Captures, Regex};

use crate::data::{Course, Problem, Trial};
use crate::maths;

pub const GLOSSARY: &str = "glossary";

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap()
}

static EQ: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<eq>(.*?)</eq>"));
static BEFORE: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<before>(.*?)</before>"));
static TAKEAWAYS: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<takeaways>(.*?)</takeaways>"));
static RECAP: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<recap problems="([a-z0-9 -]*)">(.*?)</recap>"#));
static GOALS: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<goals page="([a-z_]+)">(.*?)</goals>"#));
static GOAL: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<li trial="(\d+)" problem="([a-z0-9-]+)">(.*?)</li>"#));
static LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<a href="page:([a-z_]+)#([^"]+)">(.*?)</a>"#));
static ITEM: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<li>(.*?)</li>"));
static PART: LazyLock<Regex> = LazyLock::new(|| re(r"<!--([A-Z_]+)-->"));
static DERIVATION: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<derivation summary="([^"<>]+)">(.*?)</derivation>"#));
static NOTATION: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<notation>(.*?)</notation>"));
static CITE: LazyLock<Regex> = LazyLock::new(|| re(r"<cite>(.*?)</cite>"));
static READING: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<reading>(.*?)</reading>"));
static H3: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<h3>(.*?)</h3>"));
pub static ANCHOR: LazyLock<Regex> = LazyLock::new(|| re(r#"<a name="([^"]+)"></a>"#));
static NAMED: LazyLock<Regex> = LazyLock::new(|| re(r#"\b(?:name|id)="([^"]+)""#));
static TAG_OR_ENTITY: LazyLock<Regex> = LazyLock::new(|| re(r"<[^>]*>|&[#\w]+;"));

const HEAD: &str = r#"<tr><th align="left">Symbol</th><th align="left">Meaning</th><th align="left">Units</th></tr>"#;

fn items(found: &str) -> Vec<String> {
    ITEM.captures_iter(found).map(|c| c[1].to_string()).collect()
}

/// Page `name`'s notes (an attribute of the course), or the glossary's, as the export starts from them.
pub fn page_html(course: &Course, name: &str) -> String {
    let notes = course
        .notes
        .get(name)
        .unwrap_or_else(|| panic!("notes.json has no notes for {name}"));
    let mut parts: HashMap<String, String> = notes.parts.0.iter().cloned().collect();
    if let Some(part) = &notes.trials {
        parts.insert(
            part.clone(),
            trials_html(course.trials.get(name).map_or(&[][..], |t| t)),
        );
    }
    if course.sources.theory(&notes.file).contains("<!--KEYS-->") {
        parts.insert("keys".into(), keys_html(course, cfg!(target_os = "macos")));
    }
    let problems = course.problems.get(name).map_or(&[][..], |p| p);
    let html = anchored(&load(course, &notes.file, name, problems, &parts));
    if name == GLOSSARY {
        html
    } else {
        html + &next_html(course, name)
    }
}

/// The notes in `theory/<file>.html` with their tags written out and each `<!--PART-->` filled by `parts`.
pub fn load(course: &Course, file: &str, page: &str, problems: &[Problem], parts: &HashMap<String, String>) -> String {
    let html = course.sources.theory(file);
    let html = EQ.replace_all(&html, |c: &Captures| maths::display(&c[1])); // first: its LaTeX is raw
    let html = BEFORE.replace_all(&html, |c: &Captures| {
        let refs: Vec<_> = LINK
            .captures_iter(&c[1])
            .map(|l| (l[1].to_string(), l[2].to_string(), l[3].to_string()))
            .collect();
        before(course, &refs)
    });
    let html = TAKEAWAYS.replace_all(&html, |c: &Captures| takeaways(&items(&c[1])));
    let html = GOALS.replace_all(&html, |c: &Captures| {
        let found: Vec<_> = GOAL
            .captures_iter(&c[2])
            .map(|g| (g[1].to_string(), g[2].to_string(), g[3].to_string()))
            .collect();
        goals(&c[1], &found)
    });
    let html = RECAP.replace_all(&html, |c: &Captures| {
        let keys: Vec<&str> = c[1].split_whitespace().collect();
        let linked: Vec<(String, String, String)> = keys
            .iter()
            .map(|k| {
                let p = problems.iter().find(|p| p.key == *k);
                let p = p.unwrap_or_else(|| panic!("{file}.html's recap names a problem it wasn't given: {k}"));
                (page.to_string(), p.key.clone(), p.title.clone())
            })
            .collect();
        recap(&items(&c[2]), &linked)
    });
    let html = DERIVATION.replace_all(&html, |c: &Captures| derivation(&c[1], &c[2]));
    assert!(
        !html.contains("<derivation"),
        "{file}.html has a <derivation> without a summary (or one inside another)"
    );
    let html = NOTATION.replace_all(&html, |c: &Captures| {
        notation_html(course, &c[1].split_whitespace().collect::<Vec<_>>())
    });
    let mut reading: Vec<String> = Vec::new();
    for c in CITE.captures_iter(&html) {
        if !reading.contains(&c[1].to_string()) {
            reading.push(c[1].to_string());
        }
    }
    for c in READING.captures_iter(&html) {
        for key in c[1].split_whitespace() {
            if !reading.iter().any(|r| r == key) {
                reading.push(key.to_string());
            }
        }
    }
    let html = READING.replace_all(&html, "");
    let mut html = CITE
        .replace_all(&html, |c: &Captures| {
            let r = course
                .references
                .get(&c[1])
                .unwrap_or_else(|| panic!("no reference {}", &c[1]));
            format!("<a href=\"#ref-{}\">{}</a>", r.key, r.cite)
        })
        .into_owned();
    if !reading.is_empty() {
        html = format!("{}\n{}\n", html.trim_end(), reading_html(course, &reading));
    }
    let html = maths::markup(&html);
    let mut wanted: Vec<String> = PART.captures_iter(&html).map(|c| c[1].to_string()).collect();
    wanted.sort();
    wanted.dedup();
    let mut given: Vec<String> = parts.keys().map(|k| k.to_uppercase()).collect();
    given.sort();
    assert_eq!(wanted, given, "{file}.html wants these parts");
    PART.replace_all(&html, |c: &Captures| parts[&c[1].to_lowercase()].clone())
        .into_owned()
}

fn page_link(page: &str, anchor: &str, text: &str) -> String {
    format!("<a href=\"page:{page}#{anchor}\">{text}</a>")
}

fn before(course: &Course, refs: &[(String, String, String)]) -> String {
    let items: Vec<String> = refs
        .iter()
        .map(|(page, anchor, title)| format!("{} ({})", page_link(page, anchor, title), course.page_titles[page]))
        .collect();
    let text = match items.len() {
        1 => items[0].clone(),
        n => format!("{} and {}", items[..n - 1].join(", "), items[n - 1]),
    };
    format!("<p><i>Before this page: {text}.</i></p>")
}

fn goals(page: &str, found: &[(String, String, String)]) -> String {
    let lines: String = found
        .iter()
        .map(|(trial, problem, text)| {
            format!(
                "<li>{} <a href=\"trial:{page}#{trial}\">Try it</a> · <a href=\"practice:{page}#{problem}\">Practice it</a></li>",
                text.trim()
            )
        })
        .collect();
    format!("<h3><a name=\"goals\"></a>On this page you'll</h3><ul>{lines}</ul>")
}

fn derivation(summary: &str, body: &str) -> String {
    format!("<div class=\"derivation\"><p><b>{summary}</b></p>{}</div>", body.trim())
}

fn takeaways(points: &[String]) -> String {
    let items: String = points.iter().map(|p| format!("<li>{p}</li>")).collect();
    format!("<h3><a name=\"takeaways\"></a>What to take away</h3><ul>{items}</ul>")
}

fn recap(points: &[String], problems: &[(String, String, String)]) -> String {
    let items: String = points.iter().map(|p| format!("<li>{p}</li>")).collect();
    let mut html = format!("<p><b>From this part</b></p><ul>{items}</ul>");
    if !problems.is_empty() {
        let links: Vec<String> = problems
            .iter()
            .map(|(page, key, title)| format!("<a href=\"practice:{page}#{key}\">{title}</a>"))
            .collect();
        html += &format!("<p><i>Practice it:</i> {}</p>", links.join(" · "));
    }
    html
}

fn notation_html(course: &Course, keys: &[&str]) -> String {
    let rows: String = keys
        .iter()
        .map(|key| {
            let s = course.by_key.get(*key).unwrap_or_else(|| panic!("no symbol {key}"));
            format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
                maths::inline(&s.symbol),
                s.meaning,
                s.units
            )
        })
        .collect();
    format!("<table cellspacing=\"0\" cellpadding=\"3\">{HEAD}{rows}</table>")
}

fn reading_html(course: &Course, keys: &[String]) -> String {
    let items: String = keys
        .iter()
        .map(|key| {
            let r = course
                .references
                .get(key)
                .unwrap_or_else(|| panic!("no reference {key}"));
            let note = if r.note.is_empty() {
                String::new()
            } else {
                format!(": {}", r.note)
            };
            format!("<li><a name=\"ref-{key}\"></a>{}{note}.</li>", r.entry)
        })
        .collect();
    format!("<h3><a name=\"further-reading\"></a>Further reading</h3><ul>{items}</ul>")
}

/// The trials as the notes list them: a trial with a prediction by its question alone, as its note gives the
/// answer away (`trials_text.trials_html`); another's result folded under *What happens*.
pub fn trials_html(trials: &[Trial]) -> String {
    let items: String = trials
        .iter()
        .map(|t| match &t.prompt {
            Some(prompt) => {
                format!(
                    "<li><b>{}.</b> <i>Predict first: {}</i> Pick it to answer and see.<!--ANSWER:{:08x}-->",
                    t.name,
                    maths::markup(prompt),
                    crc32fast::hash(prompt.as_bytes())
                ) + "</li>"
            }
            // what it shows folded under what it sets up, as the app holds it back (`<then>`, #950 B8)
            None => match t.note.split_once("<then>") {
                Some((setup, result)) => format!(
                    "<li><b>{}.</b> {} <details class=\"quiz-answer\"><summary>What happens</summary><p>{}</p></details></li>",
                    t.name,
                    maths::markup(setup.trim_end()),
                    maths::markup(result.trim_start())
                ),
                None => format!("<li><b>{}.</b> {}</li>", t.name, maths::markup(&t.note)),
            },
        })
        .collect();
    format!("<ol>{items}</ol>")
}

/// The app's keys as a table, as a Mac writes them when `mac` (⌘ for Ctrl, ⌥ for Alt: `links.keys_html`).
pub fn keys_html(course: &Course, mac: bool) -> String {
    let rows: String = course
        .keys
        .keys
        .iter()
        .map(|k| {
            let mut keys = k.keys.clone();
            if mac {
                for m in course.keys.mac.iter().rev() {
                    keys = keys.replace(&m.pc, &m.mac); // the whole Alt pair first: its ⌘ is no Ctrl+
                }
            }
            format!("<tr><td><b>{keys}</b></td><td>{}</td></tr>", k.what)
        })
        .collect();
    format!("<table cellspacing=\"0\" cellpadding=\"3\">{rows}</table>")
}

/// `html` with an anchor on every `<h3>` that lacks one, made of its words ("How an oil film holds a journal":
/// how-an-oil-film-holds-a-journal), so a link to it holds when a heading is added before it (#950 N3-4: they were
/// numbered). One already on the page gets -2, -3, …; a heading with no letter or digit, section-<n>.
/// `notes_pages.anchored` is the same.
pub fn anchored(html: &str) -> String {
    let mut taken: std::collections::HashSet<String> = NAMED.captures_iter(html).map(|c| c[1].to_string()).collect();
    let mut count = 0;
    H3.replace_all(html, |c: &Captures| {
        count += 1;
        if ANCHOR.is_match(&c[1]) {
            return c[0].to_string();
        }
        let text = TAG_OR_ENTITY.replace_all(&c[1], " ").to_lowercase();
        let words: Vec<&str> = text
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        let base = if words.is_empty() {
            format!("section-{count}")
        } else {
            words.join("-")
        };
        let mut name = base.clone();
        for n in 2.. {
            if !taken.contains(&name) {
                break;
            }
            name = format!("{base}-{n}");
        }
        taken.insert(name.clone());
        format!("<h3><a name=\"{name}\"></a>{}</h3>", &c[1])
    })
    .into_owned()
}

/// The line closing a page's notes: a link on to the next page (none after the last).
pub fn next_html(course: &Course, attr: &str) -> String {
    let order = course.order();
    match order.iter().position(|a| *a == attr) {
        Some(i) if i + 1 < order.len() => {
            let after = order[i + 1];
            let shown = course.title(after).replace("&&", "&amp;");
            format!("<p align=\"right\"><a href=\"page:{after}\"><b>Next: {shown} →</b></a></p>")
        }
        _ => String::new(),
    }
}
