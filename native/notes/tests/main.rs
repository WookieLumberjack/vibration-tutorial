//! vib-notes' tests: the whole course exported once, and what its pages hold.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use vib_notes::{Course, Sources, export, sections};

mod widgets;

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
            html.contains(&format!(">{}</h1>", vib_notes::html::escape(&course.page_title(attr)))),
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
    assert!(glossary.contains("<h1 id=\"glossary\">Glossary of symbols</h1>") && glossary.contains("id=\"sym-m\""));
    assert!(!glossary.contains("check-yourself"), "no quiz in the glossary");
    let index = page("index.html");
    assert!(index.contains("<a href=\"sdof_page.html\">Single oscillator</a>"));
    // each group's recap folded under its pages, to come back to (#950 B8, C-4)
    let recaps = index.matches("<summary>Recap: ").count();
    assert_eq!(recaps, Course::load(Sources::repo()).groups.len(), "a recap a group");
    assert!(index.contains("<summary>Recap: One oscillator</summary><p>One mass on a spring"));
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
        html.contains(
            if cfg!(target_os = "macos") { &mac } else { &pc }
                .split_once('>')
                .unwrap()
                .1
        ),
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

fn between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let from = text.split_once(start).unwrap_or_else(|| panic!("no {start}")).1;
    from.split_once(end).map_or(from, |(t, _)| t)
}

fn ids(text: &str) -> std::collections::HashSet<String> {
    regex::Regex::new(r#" id="([^"]+)""#)
        .unwrap()
        .captures_iter(text)
        .map(|c| c[1].to_string())
        .collect()
}

#[test]
fn every_link_lands_on_an_id_and_every_figure_is_named() {
    let course = Course::load(Sources::repo());
    let mut names: Vec<String> = course.order().iter().map(|a| format!("{a}.html")).collect();
    names.extend(["glossary.html".to_string(), "index.html".to_string()]);
    let texts: Vec<(String, String)> = names.iter().map(|n| (n.clone(), page(n))).collect();
    let by_name: std::collections::HashMap<&str, std::collections::HashSet<String>> =
        texts.iter().map(|(n, t)| (n.as_str(), ids(t))).collect();
    let out = regex::Regex::new(r#"href="([a-z_]+\.html)#([^"]+)""#).unwrap();
    let own = regex::Regex::new(r##"href="#([^"]+)""##).unwrap();
    let named = regex::Regex::new(r#"<figure class="fig"><svg role="img" aria-label="[^"]+""#).unwrap();
    for (name, text) in &texts {
        assert_eq!(text.matches("<h1").count(), 1, "{name}");
        assert!(!text.contains("<a name="), "{name}: every anchor an id");
        assert!(
            text.contains("<a class=\"skip\" href=\"#content\">") && text.contains("<main id=\"content\""),
            "{name}"
        );
        let figures = named.find_iter(text).count();
        assert!(
            figures == text.matches("<figure").count() && figures == text.matches("<svg role=").count(),
            "{name}: every figure named"
        );
        assert!(
            !text.contains("<span class=\"fig\">") && !text.contains("<td align=\"center\"><figure"),
            "{name}"
        );
        for c in out.captures_iter(text) {
            assert!(
                by_name[&c[1]].contains(&c[2]),
                "{name} links to {}#{}, which has no such id",
                &c[1],
                &c[2]
            );
        }
        for c in own.captures_iter(text) {
            assert!(
                by_name[name.as_str()].contains(&c[1]),
                "{name} links to its own #{}, which has no such id",
                &c[1]
            );
        }
    }
    let index = page("index.html");
    assert!(
        course
            .order()
            .iter()
            .all(|p| index.contains(&format!("href=\"{p}.html\"")))
    );
    assert!(!index.contains("class=\"course\""), "the index is the list");
}

#[test]
fn a_page_has_the_course_beside_it_its_contents_and_the_pages_either_side() {
    let course = Course::load(Sources::repo());
    let page_ = page("isolation_page.html");
    let side = between(&page_, "<nav class=\"course\"", "</nav>");
    assert_eq!(
        side.matches("<li>").count(),
        course.order().len() + 2,
        "every page, Contents and the glossary"
    );
    assert!(side.contains("<a href=\"isolation_page.html\" aria-current=\"page\">Vibration isolation</a>"));
    assert!(
        side.contains("Coordinates &amp; bases") && !page_.contains("&amp;&amp;"),
        "a title's && is one &"
    );
    let chips = between(&page_, "<nav class=\"before\"", "</nav>");
    assert_eq!(chips.matches("class=\"chip\"").count(), 3);
    assert!(chips.contains("<span class=\"chip-page\">Single oscillator</span>"));
    let toc = between(&page_, "<nav class=\"toc\"", "</nav>");
    assert!(
        toc.contains("<a href=\"#transmissibility\">Transmissibility</a>")
            && page_.contains("<h2 id=\"transmissibility\">")
    );
    assert!(
        page_.contains("<h2 id=\"goals\">") && !page_.contains("<h3"),
        "the sections are the top level"
    );
    let pager = between(&page_, "<nav class=\"pager\"", "</nav>");
    assert!(
        pager.contains("rel=\"prev\" href=\"pendulum_page.html\"")
            && pager.contains("rel=\"next\" href=\"forcing_page.html\"")
    );
    assert!(!page_.contains("Next: "), "the pager replaces the notes' own Next line");
    let width = regex::Regex::new(r#"<figure class="fig"><svg[^>]*? width='([\d.]+)'"#).unwrap();
    let widths: Vec<f64> = width.captures_iter(&page_).map(|c| c[1].parse().unwrap()).collect();
    assert!(
        !widths.is_empty() && widths.iter().all(|w| *w > 400.0),
        "figures larger in a browser: {widths:?}"
    );
    let rotor = page("bearings_page.html");
    assert!(!rotor.contains("<h2>Bearings</h2>") && rotor.contains("<h2 id=\"film\">1. The fluid-film bearing</h2>"));
    assert!(rotor.contains("<h3 id=\"coefficients\">") && rotor.contains("<h2 id=\"further-reading\">"));
    let caption = between(&rotor, "</svg><figcaption>", "</figcaption>");
    assert!(
        caption.starts_with("The film unwrapped"),
        "the caption row, not italics in a cell"
    );
    let notation = between(&page_, "<h2 id=\"notation\">", "</table>");
    assert!(notation.contains("<caption>") && notation.matches("<th scope=\"col\"").count() == 3);
    let glossary = page("glossary.html");
    assert!(!glossary.contains("class=\"pager\"") && glossary.contains("aria-current=\"page\">Glossary of symbols"));
}

#[test]
fn one_stylesheet_paints_every_theme_and_prints_in_light() {
    let course = Course::load(Sources::repo());
    let page_ = page("isolation_page.html");
    let head = between(&page_, "<head>", "<body>");
    assert!(
        head.contains("<link rel=\"stylesheet\" href=\"notes.css\">")
            && head.contains("<script src=\"notes.js\"></script>")
    );
    assert!(
        !head.contains("http"),
        "nothing from the network: the notes work offline"
    );
    assert!(
        !page_.contains("<style") && !page_.contains("STIX Two Text'; white-space"),
        "nothing styled page by page"
    );
    let fill = regex::Regex::new(r#"(?:fill|stroke)=['"]#"#).unwrap();
    for svg in page_
        .split("<figure class=\"fig\">")
        .skip(1)
        .map(|f| f.split("</svg>").next().unwrap())
    {
        assert!(
            svg.contains("var(--") && !fill.is_match(svg),
            "a figure's colors are the theme's"
        );
    }
    let css = page("notes.css");
    let roles = |name: &str| {
        let theme = course
            .themes
            .iter()
            .find(|t| {
                t.get("name")
                    .and_then(vib_notes::data::Field::value)
                    .and_then(|v| v.as_str())
                    == Some(name)
            })
            .unwrap();
        vib_notes::style::color_roles(theme)
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>()
    };
    let (light, dark) = (roles("Light"), roles("Dark"));
    assert!(
        css.find(&format!("--force: {}", light["force"])).unwrap() < css.find("prefers-color-scheme: dark").unwrap()
    );
    assert!(between(&css, "prefers-color-scheme: dark", "}").contains(&format!("--page-text: {};", dark["page-text"])));
    assert!(css.contains(":root[data-theme=\"light\"]") && css.contains(":root[data-theme=\"dark\"]"));
    let printed = between(&css, "@media print {", "}");
    assert!(
        printed.contains(&format!("--page-background: {}", light["page-background"])),
        "printed in Light"
    );
    assert!(
        css.rfind("@media print").unwrap() > css.find(":root[data-theme=\"dark\"]").unwrap(),
        "after the themes, so it wins"
    );
    assert!(css.contains(".course, .toc, .pager, .skip") && css.contains("break-inside: avoid"));
    assert!(
        css.contains("html:not(.served) .app-actions { display: none; }"),
        "hidden where no app answers"
    );
    assert!(css.contains("overflow-x: auto") && css.contains(".skip:focus") && css.contains("figcaption"));
    let faces = regex::Regex::new(r"url\('fonts/([^']+)\.woff2'\) format\('woff2'\)").unwrap();
    assert!(faces.find_iter(&css).count() >= 4 && !css.contains(".otf"));
    for f in faces.captures_iter(&css) {
        assert!(
            OUT.join("fonts").join(format!("{}.woff2", &f[1])).is_file(),
            "{} is copied",
            &f[1]
        );
    }
    let fonts: Vec<String> = std::fs::read_dir(OUT.join("fonts"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(
        fonts.contains(&"OFL.txt".to_string())
            && fonts.contains(&"OFL-IBMPlexSans.txt".to_string())
            && !fonts.contains(&"README.md".to_string())
    );
}

#[test]
fn a_symbol_on_its_own_says_what_it_is_and_links_to_the_glossary() {
    let page_ = page("isolation_page.html");
    let zeta = "<abbr class=\"sym\" data-sym=\"zeta\" title=\"ζ: damping ratio, c/cc\"><span class=\"m\" data-tex=\"\\zeta\"><i>ζ</i></span></abbr>";
    assert!(page_.contains(zeta));
    assert!(
        !between(&page_, "<caption>Each symbol on this page", "</table>").contains("<abbr"),
        "the table says it"
    );
    let rows: serde_json::Value = serde_json::from_str(between(
        &page_,
        "<script type=\"application/json\" id=\"symbols\">",
        "</script>",
    ))
    .unwrap();
    let rows = rows.as_object().unwrap();
    let used: std::collections::HashSet<String> = regex::Regex::new(r#"data-sym="([^"]+)""#)
        .unwrap()
        .captures_iter(&page_)
        .map(|c| c[1].to_string())
        .collect();
    assert_eq!(rows.keys().cloned().collect::<std::collections::HashSet<_>>(), used);
    assert!(rows["zeta"][1].as_str().unwrap().starts_with("damping ratio"));
    let glossary = page("glossary.html");
    assert!(rows.keys().all(|k| glossary.contains(&format!("id=\"sym-{k}\""))) && !glossary.contains("<abbr"));
}

#[test]
fn a_derivation_folds_under_its_summary_and_opens_shown() {
    let page_ = page("coupling_page.html");
    let folded = between(
        &page_,
        "<details class=\"derivation\" open><summary>Why one entry of φ, squared, is a mass</summary>",
        "</details>",
    );
    assert!(folded.trim_start().starts_with("<p>A mode shape") && folded.contains("<span class=\"eq\""));
    assert!(!page_.contains("class=\"derivation\"><p><b>"));
}

#[test]
fn each_page_ends_with_its_own_questions_and_their_answers_are_anywhere() {
    let course = Course::load(Sources::repo());
    let page_ = page("isolation_page.html");
    assert!(page_.contains("<a href=\"#check-yourself\">"));
    assert!(page_.find("id=\"check-yourself\"").unwrap() < page_.find("id=\"notation\"").unwrap());
    let quiz = between(&page_, "<h2 id=\"check-yourself\">", "<h2 id=\"notation\">");
    let blocks: Vec<&str> = quiz.split("<div class=\"quiz\">").skip(1).collect();
    let keys = &course.problems["isolation_page"];
    let asked = keys
        .iter()
        .filter(|p| {
            !vib_models::problems::ask(
                "isolation_page",
                &p.key,
                vib_notes::quiz::seed("isolation_page", &p.key),
            )
            .unwrap()
            .spec
        })
        .count();
    assert!(blocks.len() == asked && asked < keys.len(), "the specs are left out");
    for block in &blocks {
        assert_eq!(block.matches("<details class=\"quiz-answer\">").count(), 1);
        if block.contains("quiz-choice") {
            assert_eq!(block.matches(" data-right>").count(), 1);
            assert_eq!(
                block.matches("class=\"quiz-why\"").count(),
                block.matches("class=\"quiz-choice\"").count() - 1
            );
        } else {
            assert!(block.contains("data-answer=\"") && block.contains("data-tolerance=\""));
        }
    }
    assert!(
        !quiz.contains("class=\"quiz-kind\">Predict"),
        "no trial's prediction: the app asks it after play"
    );
    // The right answer, which a problem mostly writes first, is first in about its share of the course's choices.
    let (mut first, mut choices) = (0, 0);
    let button = regex::Regex::new(r#"<button type="button" class="quiz-choice"[^>]*>"#).unwrap();
    for attr in course.order() {
        let text = page(&format!("{attr}.html"));
        for block in text.split("<div class=\"quiz\">").skip(1) {
            if let Some(b) = button.find(block) {
                choices += 1;
                first += usize::from(b.as_str().contains(" data-right"));
            }
        }
    }
    assert!(
        choices > 100 && (first as f64) < 0.45 * choices as f64,
        "{first} of {choices} first"
    );
    assert_eq!(
        vib_notes::quiz::quiz_html(&course, "isolation_page"),
        vib_notes::quiz::quiz_html(&course, "isolation_page"),
        "the same every export"
    );
}

#[test]
fn the_equations_carry_their_latex_for_the_katex_beside_them() {
    let page_ = page("isolation_page.html");
    let eq =
        regex::Regex::new(r#"<span class="eq" role="math" aria-label="([^"]*)" data-tex="([^"]*)">([^<]*)</span>"#)
            .unwrap();
    let eqs: Vec<_> = eq.captures_iter(&page_).collect();
    assert!(
        eqs.len() > 5 && eqs.iter().all(|c| c[1] == c[3]),
        "named by the text it shows until it's typeset"
    );
    assert!(
        page_.contains("<link rel=\"stylesheet\" href=\"katex/katex.min.css\">")
            && page_.contains("<script defer src=\"katex/katex.min.js\"")
    );
    assert!(
        page_.contains("&quot;displayMode&quot;: true")
            && page_.contains("&quot;output&quot;: &quot;htmlAndMathml&quot;")
    );
    assert!(
        page_.contains("removeAttribute(&#x27;aria-label&#x27;)"),
        "the stand-in name goes once MathML is there"
    );
    assert!(
        page("glossary.html").contains("katex.min.js"),
        "its symbols set by KaTeX too"
    );
    // Every inline span carries its LaTeX (N-3): KaTeX sets it, the Unicode the span holds is the fallback.
    let course = Course::load(Sources::repo());
    for attr in course.order() {
        let text = page(&format!("{attr}.html"));
        assert!(
            !text.contains("<span class=\"m\">"),
            "{attr}: an inline span the converter couldn't read"
        );
    }
    assert!(page_.contains(".m[data-tex]") && page_.contains("data-tex=\"\\sqrt{2}f_{n}\""));
    assert!(page("notes.js").contains("classList.add(\"served\")"));
    let goals = between(&page_, "<h2 id=\"goals\">", "</ul>");
    assert!(
        goals.contains("<span class=\"app-actions\"><a class=\"app-link\" href=\"go?page=isolation_page&amp;trial=")
    );
    assert!(goals.contains("href=\"go?page=isolation_page&amp;problem="));
    assert!(
        !page("sdof_page.html").contains(" (the Python app)") && !page("sdof_page.html").contains(" (the egui app)"),
        "the app's keys, with no word of the retired one"
    );
}

#[test]
fn the_pages_carry_no_qt_layout_and_say_a_quizs_verdict_in_words() {
    let course = Course::load(Sources::repo());
    let old = regex::Regex::new(r"<(?:p|td|th|table)\b[^>]*\s(?:align|cellspacing|cellpadding|border)=").unwrap();
    for attr in course.order() {
        let text = page(&format!("{attr}.html"));
        assert!(
            !old.is_match(&text),
            "{attr}: a Qt-era attribute left (the stylesheet's classes instead)"
        );
        let quizzes = text.matches("<div class=\"quiz\">").count();
        let choices = text.matches("<ul class=\"quiz-choices\">").count();
        assert_eq!(
            text.matches("<p class=\"quiz-said\" aria-live=\"polite\"></p>").count(),
            choices,
            "{attr}"
        );
        assert!(choices <= quizzes);
    }
    let glossary = page("glossary.html");
    assert_eq!(
        glossary.matches("Glossary of symbols</h").count(),
        1,
        "the title once (N-12)"
    );
    let css = page("notes.css");
    assert!(css.contains("table.center") && css.contains("td.right") && css.contains("max-width: 44rem"));
    assert_eq!(
        vib_notes::html::words("ω<sub>n</sub> is <i>the</i> rate"),
        "ωn is the rate"
    );
}

/// A headless Chromium to drive the notes in: `VIB_BROWSER`, Chrome or Chromium on the path, or Playwright's
/// headless shell if it's been installed.
fn browser() -> Option<PathBuf> {
    if let Some(b) = std::env::var_os("VIB_BROWSER").filter(|b| !b.is_empty()) {
        return Some(PathBuf::from(b));
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for name in [
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
        "chrome.exe",
    ] {
        if let Some(found) = std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file()) {
            return Some(found);
        }
    }
    // where Chrome installs itself on macOS and Windows (GitHub's runners have it there)
    let installed = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ];
    if let Some(found) = installed.iter().map(PathBuf::from).find(|p| p.is_file()) {
        return Some(found);
    }
    let cache = PathBuf::from(std::env::var_os("HOME")?)
        .join(".cache")
        .join("ms-playwright");
    std::fs::read_dir(cache).ok()?.flatten().find_map(|e| {
        let shell = e
            .path()
            .join("chrome-headless-shell-linux64")
            .join("chrome-headless-shell");
        (e.file_name().to_string_lossy().starts_with("chromium_headless_shell") && shell.is_file()).then_some(shell)
    })
}

#[test]
fn the_notes_run_in_a_browser() {
    // T-6: notes.js's quiz, print, popover and search, and KaTeX, run in a real browser on an exported page
    // (tests/smoke.js says what it checks). On a machine with none, skipped, but never on CI.
    let Some(browser) = browser() else {
        assert!(
            std::env::var_os("CI").is_none(),
            "no headless Chromium on CI: set VIB_BROWSER"
        );
        eprintln!("the_notes_run_in_a_browser: no Chrome or Chromium found, skipped");
        return;
    };
    let found = in_browser(&browser, "isolation_page", "smoke.js", include_str!("smoke.js"), None);
    let failed: Vec<&str> = found.lines().filter(|l| !l.starts_with("ok ")).collect();
    assert!(failed.is_empty(), "in the browser:\n{found}");
    assert!(found.lines().count() >= 14, "every check ran:\n{found}");
}

#[test]
fn every_page_runs_in_a_browser() {
    // #950 N3-6: every page the index links to, loaded in turn in one browser (tests/every.js says what it checks),
    // where `the_notes_run_in_a_browser` drives one page through its quiz and search. Skipped where that one is.
    let Some(browser) = browser() else {
        assert!(
            std::env::var_os("CI").is_none(),
            "no headless Chromium on CI: set VIB_BROWSER"
        );
        return;
    };
    let found = in_browser(&browser, "index", "every.js", include_str!("every.js"), None);
    let failed: Vec<&str> = found.lines().filter(|l| l.starts_with("FAIL")).collect();
    assert!(failed.is_empty(), "in the browser:\n{}", failed.join("\n"));
    let pages = Course::load(Sources::repo()).order().len() + 1; // and the glossary
    assert!(
        found.lines().any(|l| l == format!("pages {pages}")),
        "every page ran:\n{found}"
    );
}

#[test]
fn the_notation_tables_fit_a_narrow_window() {
    // #950 N3-1: one inline maths a row (`m, k, c`), which KaTeX never breaks, pushed these tables past a 640 px
    // window (tests/fit.js says what it checks). Skipped where `the_notes_run_in_a_browser` is.
    let Some(browser) = browser() else {
        assert!(
            std::env::var_os("CI").is_none(),
            "no headless Chromium on CI: set VIB_BROWSER"
        );
        return;
    };
    for name in ["bearings_page", "rotor_builder_page", "torsional_page", "glossary"] {
        let found = in_browser(&browser, name, "fit.js", include_str!("fit.js"), Some((640, 900)));
        assert!(
            found.lines().count() >= 2 && found.lines().all(|l| l.starts_with("ok ")),
            "{name} at 640 px:\n{found}"
        );
    }
}

/// Page `name` of the export run in the headless `browser` with `script` (written beside it as `file`), the window
/// `size` if given, at the dark theme: what the script wrote into `<pre id="smoke">`.
fn in_browser(browser: &Path, name: &str, file: &str, script: &str, size: Option<(u32, u32)>) -> String {
    std::fs::write(OUT.join(file), script).unwrap();
    let html = page(&format!("{name}.html")).replace("</body>", &format!("<script src=\"{file}\"></script>\n</body>"));
    let copy = format!("{}_{name}.html", file.trim_end_matches(".js"));
    std::fs::write(OUT.join(&copy), html).unwrap();
    let url = url_of(&OUT.join(&copy)) + "?theme=dark";
    let mut args = vec![
        "--headless".to_string(),
        "--disable-gpu".into(),
        "--no-sandbox".into(),
        "--no-first-run".into(),
        "--allow-file-access-from-files".into(),
        "--virtual-time-budget=10000".into(),
    ];
    if let Some((w, h)) = size {
        args.push(format!("--window-size={w},{h}"));
    }
    args.extend(["--dump-dom".to_string(), url]);
    let run = std::process::Command::new(browser)
        .args(&args)
        .output()
        .unwrap_or_else(|e| panic!("{}: {e}", browser.display()));
    let dom = String::from_utf8_lossy(&run.stdout);
    dom.split_once("<pre id=\"smoke\">")
        .and_then(|(_, rest)| rest.split_once("</pre>"))
        .map(|(lines, _)| lines.to_string())
        .unwrap_or_else(|| {
            panic!(
                "no result from {} on {name}: {}",
                browser.display(),
                String::from_utf8_lossy(&run.stderr)
            )
        })
}

/// A file's `file://` URL.
fn url_of(path: &std::path::Path) -> String {
    let path = path.canonicalize().unwrap();
    let text = path.to_string_lossy();
    let text = text.trim_start_matches(r"\\?\").replace('\\', "/"); // Windows' verbatim prefix
    if text.starts_with('/') {
        format!("file://{text}")
    } else {
        format!("file:///{text}")
    }
}

#[test]
fn a_heading_is_anchored_by_its_words() {
    // #950 N3-4, as `test_links.py`'s test of `notes_pages.anchored`: the same input, the same anchors
    let html = vib_notes::load::anchored(
        "<h3>One &amp; <m>k</m> more</h3><p id=\"two\">text</p><h3><a name=\"three\"></a>Three</h3><h3>Two</h3>\
         <h3>One &amp; k more</h3><h3>ζ</h3>",
    );
    assert_eq!(
        html,
        "<h3><a name=\"one-k-more\"></a>One &amp; <m>k</m> more</h3><p id=\"two\">text</p>\
         <h3><a name=\"three\"></a>Three</h3><h3><a name=\"two-2\"></a>Two</h3>\
         <h3><a name=\"one-k-more-2\"></a>One &amp; k more</h3><h3><a name=\"section-5\"></a>ζ</h3>"
    );
    assert_eq!(
        vib_notes::load::anchored(&html),
        html,
        "anchoring twice changes nothing"
    );
}

#[test]
fn a_trials_result_is_folded_under_what_happens() {
    // `<then>` splits what a trial sets up from what it shows, as the app holds the second part back (#950 B8)
    let t = |note: &str, prompt: Option<&str>| vib_notes::data::Trial {
        name: "A".into(),
        note: note.into(),
        prompt: prompt.map(Into::into),
    };
    let html = vib_notes::load::trials_html(&[t("Set up. <then>It rings.", None), t("Whole.", None)]);
    assert!(
        html.contains(
            "Set up. <details class=\"quiz-answer\"><summary>What happens</summary><p>It rings.</p></details>"
        ),
        "{html}"
    );
    assert!(
        html.contains("<b>A.</b> Whole.</li>") && !html.contains("&lt;then"),
        "{html}"
    );
}
