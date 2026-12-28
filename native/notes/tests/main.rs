//! vib-notes' tests: the whole course exported once, and what its pages hold.

use std::path::PathBuf;
use std::sync::LazyLock;

use vib_notes::{Course, Sources, export, sections};

/// The notes, exported once for every test into the target folder.
static OUT: LazyLock<PathBuf> = LazyLock::new(|| {
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("notes");
    let _ = std::fs::remove_dir_all(&out);
    let course = Course::load(Sources::repo());
    let written = export(&course, &out, "Light", None).expect("the export");
    assert_eq!(
        written.len(),
        course.order().len() + 2,
        "the index, the glossary and every page"
    );
    out
});

fn page(name: &str) -> String {
    std::fs::read_to_string(OUT.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn every_page_is_written_with_its_tags_written_out() {
    let course = Course::load(Sources::repo());
    for attr in course.order() {
        let html = page(&format!("{attr}.html"));
        for left in [
            "<eq>",
            "<m>",
            "<before>",
            "<goals",
            "<takeaways>",
            "<notation>",
            "<cite>",
            "<reading>",
            "<recap",
            "<derivation",
            "<!--TRIALS-->",
        ] {
            assert!(!html.contains(left), "{attr} still holds {left}");
        }
        for left in [
            "src=\"fig:",
            "src=\"eq:",
            "href=\"page:",
            "href=\"trial:",
            "href=\"practice:",
        ] {
            assert!(!html.contains(left), "{attr} still links {left}");
        }
        assert!(
            html.contains(&format!(
                "<h1>{}</h1>",
                vib_notes::html::escape(&course.page_title(attr))
            )),
            "{attr}'s title"
        );
        assert!(html.contains("<nav class=\"pager\""), "{attr}'s pager");
        assert!(html.contains("aria-current=\"page\""), "{attr} marked in the course");
    }
}

#[test]
fn a_page_has_its_figures_equations_quiz_and_symbols() {
    let html = page("sdof_page.html");
    assert!(
        html.contains("<figure class=\"fig\"><svg role=\"img\" aria-label=\""),
        "a figure, named"
    );
    assert!(html.contains("style=\"fill:var(--"), "its colors the theme's");
    assert!(
        html.contains("<span class=\"eq\" role=\"math\""),
        "an equation for KaTeX"
    );
    assert!(html.contains("<script defer src=\"katex/katex.min.js\""));
    assert!(html.contains("<h2 id=\"check-yourself\">Check yourself</h2>"));
    assert!(
        html.contains("<form class=\"quiz-number\" data-answer=\""),
        "a number to type"
    );
    assert!(
        html.contains("<button type=\"button\" class=\"quiz-choice\" data-right>"),
        "a choice"
    );
    assert!(html.contains("<abbr class=\"sym\" data-sym=\""), "a symbol named");
    assert!(html.contains("<script type=\"application/json\" id=\"symbols\">"));
    assert!(html.contains("<nav class=\"before\"") || !html.contains("Before this page"));
    assert!(html.contains("<span class=\"app-actions\"><a class=\"app-link\" href=\"go?page=sdof_page&amp;trial="));
}

#[test]
fn the_glossary_index_and_search_are_written() {
    let glossary = page("glossary.html");
    assert!(glossary.contains("<h1>Glossary of symbols</h1>") && glossary.contains("id=\"sym-m\""));
    assert!(!glossary.contains("check-yourself"), "no quiz in the glossary");
    let index = page("index.html");
    assert!(index.contains("<a href=\"sdof_page.html\">Single oscillator</a>"));
    let search = page("search-index.js");
    let json = search
        .strip_prefix("window.NOTES_SEARCH = ")
        .and_then(|s| s.strip_suffix(";\n"))
        .expect("a script");
    let rows: serde_json::Value = serde_json::from_str(json).expect("its rows are JSON");
    assert_eq!(
        rows.as_array().unwrap().len(),
        Course::load(Sources::repo()).order().len() + 1
    );
    assert!(page("notes.css").contains(":root[data-theme=\"dark\"]"));
    assert!(page("notes.js").contains("function notesSearch"));
    assert!(OUT.join("katex").join("katex.min.js").is_file() && OUT.join("fonts").is_dir());
}

#[test]
fn the_keys_are_as_the_platform_writes_them() {
    let course = Course::load(Sources::repo());
    let pc = vib_notes::load::keys_html(&course, false);
    let mac = vib_notes::load::keys_html(&course, true);
    assert!(pc.contains("<b>Ctrl+R</b>") && !pc.contains('⌘'));
    assert!(mac.contains("<b>⌘R</b>") && mac.contains("⌥PgDown"), "{mac}");
    let html = page("sdof_page.html");
    assert!(
        html.contains(if cfg!(target_os = "macos") { &mac } else { &pc }),
        "the page's keys, this platform's"
    );
}

#[test]
fn a_page_reads_as_sections_for_the_search() {
    let rows = sections(&page("sdof_page.html"));
    assert!(
        rows.iter()
            .any(|(id, heading, _)| id == "goals" && heading == "On this page you'll")
    );
    for (_, _, text) in &rows {
        assert!(
            !text.contains("<span") && !text.contains("<a ") && !text.contains("<svg"),
            "plain text: {text}"
        );
    }
}

#[test]
fn a_windows_checkouts_line_endings_read_as_python_reads_them() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("crlf.html");
    std::fs::write(&path, "<p>one</p>\r\n<p>two</p>\r\n").unwrap();
    assert_eq!(vib_notes::data::read(&path), "<p>one</p>\n<p>two</p>\n");
}
