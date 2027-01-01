//! The notes' exporter (#950 B2): every page's Theory as static HTML, readable in any browser and served by the
//! app (`notes_server.rs`), from the theory files (`src/vib_tutorial/theory/`) and `native/data/`.
//!
//! It took over from the Python's `course/notes_export.py` (in the git history), writing the same pages: each
//! page a document of its own, laid out for a browser (`page`), its equations typeset there by KaTeX, its
//! figures in the stylesheet's colors, its Check yourself asked by `vib-models`' problems (`quiz`). What the Python works out that this doesn't yet (a page's course map, keys and window
//! table, the glossary) it reads from `notes.json`, and the figures from `figures/`, frozen as the Python draws
//! them (`course/native_data.py` writes both; `tests/test_native_data.py` keeps them current). The trials' list
//! it writes from each `<page>.json`'s trials.
//!
//! `export(out, theme)` writes `<out>/<page>.html` for every page in the course's order, `glossary.html`,
//! `index.html`, `search-index.js`, `notes.css` and `notes.js`, with the fonts in `<out>/fonts` and KaTeX in
//! `<out>/katex`. `cargo run -p vib-notes -- <out>` runs it.
//!
//! Working on it: `tests/main.rs` exports the notes once and checks what they hold, page by page, and drives a page
//! in a headless Chromium (`tests/smoke.js`: KaTeX, the quiz, print, the popover, search; skipped where there's
//! none, `VIB_BROWSER` names one, never skipped on CI);
//! `tests/test_notes_assets.py` checks what it takes from the package (the fonts, the pinned KaTeX, `notes.js`).

pub mod data;
pub mod html;
pub mod inline_tex;
pub mod load;
pub mod maths;
pub mod page;
pub mod quiz;
pub mod style;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Value, json};

pub use data::{Course, Sources};
use html::{escape, words};
use load::{GLOSSARY, page_html};
use page::{SEARCH_FORM, document, file_name, standalone};

static SECTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?s)<h([23]) id="([^"]+)">(.*?)</h[23]>"#).unwrap());
static UNSEARCHED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?s)<span class="eq"[^>]*>.*?</span>|<nav\b.*?</nav>|<svg\b.*?</svg>|<script\b.*?</script>|<caption>.*?</caption>|<h1>.*?</h1>"#,
    )
    .unwrap()
});

/// A page's notes as plain text, a section a row: its heading's id ("" before the first), the heading and the
/// text under it (the equations, navigation, figures and scripts left out).
pub fn sections(document: &str) -> Vec<(String, String, String)> {
    let main = document.split_once("<main").expect("a page has a <main>").1;
    let main = main.split_once("</main>").map_or(main, |(m, _)| m);
    let main = main.split_once('>').expect("<main …>").1;
    let main = UNSEARCHED.replace_all(main, " ");
    let mut rows = Vec::new();
    let mut at = 0;
    let mut heading: Option<(String, String)> = None;
    for c in SECTION.captures_iter(&main) {
        let whole = c.get(0).unwrap();
        let text = words(&main[at..whole.start()]);
        match heading.take() {
            Some((id, title)) => rows.push((id, title, text)),
            None if !text.is_empty() => rows.push((String::new(), String::new(), text)),
            None => {}
        }
        heading = Some((c[2].to_string(), words(&c[3])));
        at = whole.end();
    }
    let text = words(&main[at..]);
    match heading {
        Some((id, title)) => rows.push((id, title, text)),
        None if !text.is_empty() => rows.push((String::new(), String::new(), text)),
        None => {}
    }
    rows
}

/// `search-index.js`: each page as its file, its title and its `sections`.
pub fn search_index(course: &Course, documents: &[(String, String)]) -> String {
    let rows: Vec<Value> = documents
        .iter()
        .map(|(name, doc)| {
            let title = if name == GLOSSARY {
                "Glossary of symbols".to_string()
            } else {
                course.page_title(name)
            };
            let sections: Vec<Value> = sections(doc).into_iter().map(|(a, b, c)| json!([a, b, c])).collect();
            json!([file_name(name), title, sections])
        })
        .collect();
    format!("window.NOTES_SEARCH = {};\n", Value::Array(rows))
}

/// The index: the course's groups and pages in order, each linking to its notes, each group's recap folded under
/// its pages, and the glossary.
pub fn contents(course: &Course) -> String {
    let mut parts = vec![
        "<h1>Vibration tutorial: the notes</h1>".to_string(),
        SEARCH_FORM.to_string(),
        format!("<p><a href=\"{}\">Glossary of symbols</a></p>", file_name(GLOSSARY)),
    ];
    for group in &course.groups {
        let items: String = group
            .pages
            .iter()
            .map(|p| {
                format!(
                    "<li><a href=\"{}\">{}</a>: {}</li>",
                    file_name(&p.attr),
                    escape(&course.page_title(&p.attr)),
                    escape(&p.about)
                )
            })
            .collect();
        // the group's recap, as the app's strip shows it once the group is done, to come back to (#950 B8, C-4)
        let recap = if group.recap.is_empty() {
            String::new()
        } else {
            format!(
                "<details class=\"quiz-answer\"><summary>Recap: {}</summary><p>{}</p></details>",
                escape(&group.name),
                maths::markup(&group.recap)
            )
        };
        parts.push(format!("<h2>{}</h2>\n<ul>{items}</ul>{recap}", escape(&group.name)));
    }
    document("Vibration tutorial: the notes", &parts.join("\n"), false, "")
}

fn copy_tree(from: &Path, to: &Path, skip: &[&str]) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        if skip.iter().any(|s| name == *s) {
            continue;
        }
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &to.join(&name), skip)?;
        } else {
            fs::copy(entry.path(), to.join(&name))?;
        }
    }
    Ok(())
}

/// Write the notes of `pages` (every page and the glossary when None) to `out`, `theme` the one a page shows
/// when nothing chooses; returns the pages written, the index first.
pub fn export(course: &Course, out: &Path, theme: &str, pages: Option<&[&str]>) -> io::Result<Vec<PathBuf>> {
    let package = &course.sources.package;
    fs::create_dir_all(out)?;
    copy_tree(&package.join("webfonts"), &out.join("fonts"), &["README.md"])?;
    copy_tree(&package.join("katex"), &out.join("katex"), &[])?;
    // the live figures (`vib-widgets`, built by scripts/build_widgets.py): a page with none never loads them
    let widgets = course.sources.data.join("widgets");
    if widgets.is_dir() {
        copy_tree(&widgets, &out.join("widgets"), &[])?;
    }
    fs::write(out.join("notes.css"), style::stylesheet(course, theme))?;
    fs::write(
        out.join("notes.js"),
        data::read(&package.join("notes_static").join("notes.js")),
    )?;
    let names: Vec<&str> = match pages {
        Some(p) => p.to_vec(),
        None => std::iter::once(GLOSSARY).chain(course.order()).collect(),
    };
    let mut written = vec![out.join("index.html")];
    let mut documents = Vec::new();
    for name in names {
        let doc = standalone(course, name, &page_html(course, name));
        let path = out.join(file_name(name));
        fs::write(&path, &doc)?;
        written.push(path);
        documents.push((name.to_string(), doc));
    }
    fs::write(out.join("search-index.js"), search_index(course, &documents))?;
    fs::write(out.join("index.html"), contents(course))?;
    Ok(written)
}
