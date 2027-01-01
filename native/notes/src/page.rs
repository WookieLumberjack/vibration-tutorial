//! A page's notes as a document of its own: its figures as SVG in the stylesheet's
//! colors, its links to the other pages' files and into the app, its headings under an `<h1>` with a table of
//! contents, its "Before this page" chips, its symbols named, the course down the side and a pager.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::{Captures, Regex};
use serde_json::Value;

use crate::data::{Course, Symbol};
use crate::html::{TAGS, escape, text};
use crate::load::{ANCHOR, GLOSSARY};
use crate::{maths, quiz};

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap()
}

pub const SEARCH_FORM: &str = concat!(
    r#"<form class="search" role="search" hidden><input type="search" aria-label="Search the notes" "#,
    r#"placeholder="Search the notes" autocomplete="off"><p class="search-count" aria-live="polite"></p>"#,
    r#"<ol class="search-results"></ol></form>"#
);
const INLINE_MATH_STYLE: &str = r#" style="font-family:'STIX Two Text'; white-space:nowrap""#; // the Python's, on each <m>
// The sections every page's notes share: the top level, whatever the page's own sections are.
const TOP_LEVEL: [&str; 6] = [
    "goals",
    "try-it",
    "takeaways",
    "check-yourself",
    "notation",
    "further-reading",
];

static FIG_IMG: LazyLock<Regex> = LazyLock::new(|| re(r#"<img src="fig:([^"]+)"([^>]*)>"#));
static WIDGET_ATTR: LazyLock<Regex> = LazyLock::new(|| re(r#"\bdata-widget="([a-z][a-z0-9-]*)""#));
static PAGE_LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"href="page:([a-z_]+)(#[^"]*)?""#));
static GOAL_ACTIONS: LazyLock<Regex> =
    LazyLock::new(|| re(r#" (<a href="trial:[^"]*">[^<]*</a> · <a href="practice:[^"]*">[^<]*</a>)"#));
static ACTION_LINK: LazyLock<Regex> =
    LazyLock::new(|| re(r#"(?s)<a href="(trial|practice):([a-z_]+)#([^"]+)">(.*?)</a>"#));
static HEADING: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<h([2-6])>(?:<a name="([^"]+)"></a>)?(.*?)</h[2-6]>"#));
static NEXT_LINE: LazyLock<Regex> =
    LazyLock::new(|| re(r#"<p align="right"><a href="page:[a-z_]+"><b>Next: [^<]*</b></a></p>\n?"#));
static BEFORE: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<p><i>Before this page: (.*?)\.</i></p>"));
static BEFORE_ITEM: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<a href="([^"]+)">(.*?)</a> \(([^)]*)\)"#));
static DERIVATION: LazyLock<Regex> =
    LazyLock::new(|| re(r#"(?s)<div class="derivation"><p><b>(.*?)</b></p>(.*?)</div>"#));
const FIG_SPAN: &str = r#"<span class="fig">(<svg.*?</svg>)</span>"#;
static FIG_WRAPPED: LazyLock<Regex> = LazyLock::new(|| {
    re(&format!(
        r"(?s)<table[^>]*>\s*<tr><td[^>]*>\s*{FIG_SPAN}\s*</td></tr>(?:\s*<tr><td[^>]*>(.*?)</td></tr>)?\s*</table>|<p[^>]*>\s*{FIG_SPAN}\s*</p>"
    ))
});
static CAPTION_ITALIC: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)^\s*<i>(.*)</i>\s*$"));
static NOTATION: LazyLock<Regex> = LazyLock::new(|| re(r#"(<table[^>]*>)(<tr><th align="left">Symbol</th>.*?</tr>)"#));
static NOTATION_TABLE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?s)<table[^>]*><caption>Each symbol on this page.*?</table>"));
static SYMBOL_CELL: LazyLock<Regex> =
    LazyLock::new(|| re(r#"<tr><td>((?:<a name="[^"]*"></a>)?)<span class="m"([^>]*)>(.*?)</span></td>"#));
static STEM: LazyLock<Regex> = LazyLock::new(|| re(r"[^a-z0-9]+"));
static SPAN_EDGE: LazyLock<Regex> = LazyLock::new(|| re(r"</?span\b"));

pub fn file_name(name: &str) -> String {
    format!("{name}.html")
}

/// Page `name`'s notes `html` (`load::page_html`'s) as a document of its own.
pub fn standalone(course: &Course, name: &str, html: &str) -> String {
    let html = if name == GLOSSARY {
        html.to_string()
    } else {
        quiz::with_quiz(html, &quiz::quiz_html(course, name))
    };
    let body = FIG_IMG.replace_all(&html, |c: &Captures| {
        let svg = course
            .sources
            .figure(&c[1])
            .unwrap_or_else(|| panic!("{name}'s notes show fig:{}, which native/data/figures lacks", &c[1]));
        format!("<span class=\"fig\">{}</span>", with_widget(&svg, &c[2]))
    });
    let body = figures(&body);
    let body = NOTATION.replace_all(&body, |c: &Captures| {
        let header = c[2].replace("<th ", "<th scope=\"col\" ");
        format!(
            "{}<caption>Each symbol on this page, what it means and its units</caption>{header}",
            &c[1]
        )
    });
    let body = symbol_lists(&body);
    let body = DERIVATION.replace_all(
        &body,
        "<details class=\"derivation\" open><summary>$1</summary>$2</details>",
    );
    let body = NEXT_LINE.replace_all(&body, ""); // the pager says it
    let body = PAGE_LINK.replace_all(&body, |c: &Captures| {
        format!("href=\"{}{}\"", file_name(&c[1]), c.get(2).map_or("", |m| m.as_str()))
    });
    let body = app_links(&body).replace(INLINE_MATH_STYLE, "");
    let body = modern(&body); // last: the steps above find the notes' own markup
    let title = if name == GLOSSARY {
        "Glossary of symbols".to_string()
    } else {
        course.page_title(name)
    };
    let (body, toc, title_anchor) = headings(&body, &title);
    let body = BEFORE.replacen(&body, 1, |c: &Captures| chips(&c[1])).into_owned();
    let body = if name == GLOSSARY {
        body
    } else {
        symbols(&body, &page_symbols(course, name))
    };
    let id = title_anchor.map_or(String::new(), |a| format!(" id=\"{a}\""));
    let (body, _, _) = crate::inline_tex::typeset(&body); // after the symbols, which find the spans as written
    let head = format!("<h1{id}>{}</h1>\n{toc}", escape(&title));
    let main = format!("{head}\n{body}\n{}", pager(course, name));
    let katex = body.contains("data-tex=\"");
    let main = if body.contains(" data-widget=\"") {
        format!("{main}\n<script type=\"module\" src=\"widgets/widgets.js\"></script>")
    } else {
        main
    };
    document(&title, &main, katex, &sidebar(course, name))
}

/// The `trial:` and `practice:` links as the app's `go` links, and a goal's pair in an `app-actions` span.
fn app_links(body: &str) -> String {
    let body = GOAL_ACTIONS.replace_all(body, " <span class=\"app-actions\">$1</span>");
    ACTION_LINK
        .replace_all(&body, |c: &Captures| {
            let (scheme, page, what, text) = (&c[1], &c[2], &c[3], &c[4]);
            let (ask, title) = if scheme == "trial" {
                ("trial", "Set this up in the app")
            } else {
                ("problem", "Open this problem in the app's Practice window")
            };
            format!(
                "<a class=\"app-link\" href=\"go?page={page}&amp;{ask}={}\" title=\"{title}\">{text}</a>",
                escape(what)
            )
        })
        .into_owned()
}

static OLD_TAG: LazyLock<Regex> = LazyLock::new(|| re(r"<(p|td|th|table)\b([^>]*)>"));
static OLD_ATTR: LazyLock<Regex> =
    LazyLock::new(|| re(r#"\s(align|cellspacing|cellpadding|border|width)=(?:"([^"]*)"|'([^']*)')"#));

/// The notes' Qt-era layout attributes as the stylesheet's classes: `align` a paragraph's, a cell's or a table's
/// `center` or `right` (left is the default, a header cell's too), `border` a table's `grid`; a table's
/// `cellspacing`, `cellpadding` and `width` dropped, the stylesheet's padding and collapsed borders in their place.
fn modern(body: &str) -> String {
    OLD_TAG
        .replace_all(body, |c: &Captures| {
            let mut classes: Vec<&str> = Vec::new();
            for a in OLD_ATTR.captures_iter(&c[2]) {
                let value = a.get(2).or(a.get(3)).map_or("", |m| m.as_str());
                match (&a[1], value) {
                    ("align", "center") => classes.push("center"),
                    ("align", "right") => classes.push("right"),
                    ("border", v) if v != "0" => classes.push("grid"),
                    _ => {}
                }
            }
            let rest = OLD_ATTR.replace_all(&c[2], "");
            let class = if classes.is_empty() {
                String::new()
            } else {
                format!(" class=\"{}\"", classes.join(" "))
            };
            format!("<{}{class}{rest}>", &c[1])
        })
        .into_owned()
}

/// A figure marked `data-widget="name"` keeps its SVG, the static fallback, with the mark on it: `widgets.js`
/// mounts the live widget in its place once the WebAssembly has loaded (`vib-widgets`, #950 B8).
fn with_widget(svg: &str, attrs: &str) -> String {
    match WIDGET_ATTR.captures(attrs) {
        Some(w) => match svg.find('>') {
            // at the end of the opening tag, after the figure's role and name
            Some(end) if svg.starts_with("<svg") => {
                let open = svg[..end].trim_end_matches('/');
                format!("{open} data-widget=\"{}\"{}", &w[1], &svg[open.len()..])
            }
            _ => svg.to_string(),
        },
        None => svg.to_string(),
    }
}

/// Each figure's wrapper (a centering table, its second row a caption, or a paragraph of its own) a `<figure>`.
fn figures(body: &str) -> String {
    let out = FIG_WRAPPED
        .replace_all(body, |c: &Captures| {
            let svg = c.get(1).or(c.get(3)).unwrap().as_str();
            match c.get(2) {
                Some(caption) if !caption.as_str().is_empty() => {
                    let caption = CAPTION_ITALIC.replace(caption.as_str(), "$1");
                    format!("<figure class=\"fig\">{svg}<figcaption>{caption}</figcaption></figure>")
                }
                _ => format!("<figure class=\"fig\">{svg}</figure>"),
            }
        })
        .into_owned();
    let left = out.matches("<span class=\"fig\">").count();
    assert_eq!(left, 0, "{left} figures in a wrapper the export doesn't know");
    out
}

/// `body`'s headings under the page's `<h1>`, each one's anchor its `id`, and the table of contents of its top level.
fn headings(body: &str, title: &str) -> (String, String, Option<String>) {
    let mut body = body.to_string();
    let named = HEADING
        .captures_iter(&body)
        .find(|c| text(&c[3]) == title) // the notes' own title, the <h1> now, at any level (N-12)
        .map(|c| (c.get(0).unwrap().range(), c.get(2).map(|a| a.as_str().to_string())));
    let mut title_anchor = None;
    if let Some((r, anchor)) = named {
        body = format!("{}{}", &body[..r.start], body[r.end..].trim_start_matches('\n'));
        title_anchor = anchor;
    }
    let levels: Vec<i32> = HEADING
        .captures_iter(&body)
        .filter(|c| c.get(2).is_none_or(|a| !TOP_LEVEL.contains(&a.as_str())))
        .map(|c| c[1].parse().unwrap())
        .collect();
    let shift = levels.iter().min().copied().unwrap_or(2) - 2;
    let mut taken: HashSet<String> = ANCHOR.captures_iter(&body).map(|c| c[1].to_string()).collect();
    let mut entries: Vec<String> = Vec::new();
    let headed = HEADING.replace_all(&body, |c: &Captures| {
        let mut level = c[1].parse::<i32>().unwrap() - shift;
        let inner = &c[3];
        let mut anchor = c.get(2).map_or(String::new(), |a| a.as_str().to_string());
        if TOP_LEVEL.contains(&anchor.as_str()) {
            level = 2;
        }
        if anchor.is_empty() {
            let stem = STEM
                .replace_all(&text(inner).to_lowercase(), "-")
                .trim_matches('-')
                .to_string();
            let stem = if stem.is_empty() { "section".to_string() } else { stem };
            anchor = stem.clone();
            let mut n = 2;
            while taken.contains(&anchor) {
                anchor = format!("{stem}-{n}");
                n += 1;
            }
            taken.insert(anchor.clone());
        }
        if level == 2 {
            entries.push(format!(
                "<li><a href=\"#{anchor}\">{}</a></li>",
                ANCHOR.replace_all(inner, "")
            ));
        }
        format!("<h{level} id=\"{anchor}\">{inner}</h{level}>")
    });
    let body = ANCHOR.replace_all(&headed, "<a id=\"$1\"></a>").into_owned();
    let toc = if entries.len() > 2 {
        format!(
            "<nav class=\"toc\" aria-label=\"On this page\"><details><summary>On this page</summary><ol>{}</ol></details></nav>",
            entries.concat()
        )
    } else {
        String::new()
    };
    (body, toc, title_anchor)
}

/// The "Before this page" line as a row of chips, each a section and the page it's on.
fn chips(line: &str) -> String {
    let chips: String = BEFORE_ITEM
        .captures_iter(line)
        .map(|c| {
            let page = c[3].strip_suffix(" page").unwrap_or(&c[3]);
            format!(
                "<li><a class=\"chip\" href=\"{}\">{}<span class=\"chip-page\">{page}</span></a></li>",
                &c[1], &c[2]
            )
        })
        .collect();
    format!("<nav class=\"before\" aria-label=\"Before this page\"><span>Before this page</span><ul>{chips}</ul></nav>")
}

/// The course down the side: Contents, the glossary, then each group's pages, `current` marked.
fn sidebar(course: &Course, current: &str) -> String {
    let item = |page: &str, title: &str| {
        let mark = if page == current { " aria-current=\"page\"" } else { "" };
        format!("<li><a href=\"{}\"{mark}>{}</a></li>", file_name(page), escape(title))
    };
    let groups: String = course
        .groups
        .iter()
        .map(|g| {
            let pages: String = g
                .pages
                .iter()
                .map(|p| item(&p.attr, &course.page_title(&p.attr)))
                .collect();
            format!("<p class=\"group\">{}</p><ul>{pages}</ul>", escape(&g.name))
        })
        .collect();
    format!(
        "<div class=\"side\">{SEARCH_FORM}<nav class=\"course\" aria-label=\"The course\"><details open><summary>The course</summary>\
         <ul class=\"top\"><li><a href=\"index.html\">Contents</a></li>{}</ul>{groups}</details></nav></div>",
        item(GLOSSARY, "Glossary of symbols")
    )
}

/// Previous and next in the course's order; none for the glossary.
fn pager(course: &Course, name: &str) -> String {
    let order = course.order();
    let Some(i) = order.iter().position(|a| *a == name) else {
        return String::new();
    };
    let mut parts = String::new();
    if i > 0 {
        let p = order[i - 1];
        parts += &format!(
            "<a rel=\"prev\" href=\"{}\">← {}</a>",
            file_name(p),
            escape(&course.page_title(p))
        );
    }
    if i + 1 < order.len() {
        let n = order[i + 1];
        parts += &format!(
            "<a rel=\"next\" href=\"{}\">{} →</a>",
            file_name(n),
            escape(&course.page_title(n))
        );
    }
    format!("<nav class=\"pager\" aria-label=\"Previous and next\">{parts}</nav>")
}

/// Each notation table's symbol cells (the glossary's too) with each symbol of a list (`m, k, c`) its own inline
/// maths, so the list wraps between them: KaTeX sets each `.m` as a box that never breaks, and one box a row
/// pushed the tables past a narrow window (#950 N3-1).
fn symbol_lists(body: &str) -> String {
    NOTATION_TABLE
        .replace_all(body, |table: &Captures| {
            SYMBOL_CELL
                .replace_all(&table[0], |c: &Captures| {
                    let spans: Vec<String> = top_level_parts(&c[3])
                        .iter()
                        .map(|part| format!("<span class=\"m\"{}>{part}</span>", &c[2]))
                        .collect();
                    format!("<tr><td>{}{}</td>", &c[1], spans.join(", "))
                })
                .into_owned()
        })
        .into_owned()
}

/// `maths` split at its commas outside any tag or bracket (`G<sub>ref,j</sub>` stays one), each part trimmed.
fn top_level_parts(maths: &str) -> Vec<&str> {
    let (mut parts, mut depth, mut start, mut in_tag) = (Vec::new(), 0i32, 0, false);
    let bytes = maths.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' => {
                in_tag = true;
                depth += if bytes.get(i + 1) == Some(&b'/') { -1 } else { 1 };
            }
            b'>' if in_tag => in_tag = false,
            b'(' | b'[' | b'{' if !in_tag => depth += 1,
            b')' | b']' | b'}' if !in_tag => depth -= 1,
            b',' if !in_tag && depth == 0 => {
                parts.push(maths[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(maths[start..].trim());
    parts.retain(|p| !p.is_empty());
    parts
}

/// The symbols page `page`'s notation table lists, in its order.
fn page_symbols(course: &Course, page: &str) -> Vec<Symbol> {
    static NOTATION_TAG: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<notation>(.*?)</notation>"));
    let source = course.sources.theory(&course.notes[page].file);
    NOTATION_TAG
        .captures_iter(&source)
        .flat_map(|c| c[1].split_whitespace().map(str::to_string).collect::<Vec<_>>())
        .map(|k| course.by_key.get(&k).unwrap_or_else(|| panic!("no symbol {k}")).clone())
        .collect()
}

/// The separate symbols a notation row writes (`m, k, c`: three), as plain text.
fn letters(symbol: &Symbol) -> Vec<String> {
    TAGS.replace_all(&symbol.symbol, "")
        .split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

/// Each `<span class="m">…</span>` with no span inside it: its range and its content's range.
fn inline_maths(body: &str) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    const OPEN: &str = "<span class=\"m\">";
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = body[from..].find(OPEN) {
        let start = from + at;
        let inner = start + OPEN.len();
        match SPAN_EDGE.find(&body[inner..]) {
            Some(edge) if body[inner + edge.start()..].starts_with("</span>") => {
                let end = inner + edge.start();
                found.push((start..end + "</span>".len(), inner..end));
                from = end + "</span>".len();
            }
            _ => from = start + 1,
        }
    }
    found
}

/// `body` with each inline maths that is one of `symbols`, alone, an `<abbr class="sym">` naming it (outside the
/// notation table), and the rows, for `notes.js`'s popover, as a JSON script at its end.
fn symbols(body: &str, symbols: &[Symbol]) -> String {
    let mut by_text: Vec<(String, &Symbol)> = Vec::new();
    for s in symbols {
        for letter in letters(s) {
            if !by_text.iter().any(|(t, _)| *t == letter) {
                by_text.push((letter, s));
            }
        }
    }
    if by_text.is_empty() {
        return body.to_string();
    }
    let mut used: Vec<&Symbol> = Vec::new();
    let mut wrap = |part: &str| -> String {
        let mut out = String::new();
        let mut at = 0;
        for (whole, inner) in inline_maths(part) {
            out.push_str(&part[at..whole.start]);
            let found = by_text
                .iter()
                .find(|(t, _)| *t == text(&part[inner.clone()]))
                .map(|(_, s)| *s);
            match found {
                Some(s) => {
                    if !used.iter().any(|u| u.key == s.key) {
                        used.push(s);
                    }
                    let units = if s.units == "–" || s.units.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", text(&s.units))
                    };
                    let tip = escape(&format!("{}: {}{units}", text(&s.symbol), text(&s.meaning)));
                    out.push_str(&format!(
                        "<abbr class=\"sym\" data-sym=\"{}\" title=\"{tip}\">{}</abbr>",
                        s.key,
                        &part[whole.clone()]
                    ));
                }
                None => out.push_str(&part[whole.clone()]),
            }
            at = whole.end;
        }
        out.push_str(&part[at..]);
        out
    };
    let body = match body.find("<caption>Each symbol on this page") {
        Some(caption) => {
            let start = body[..caption].rfind("<table").unwrap();
            let end = caption + body[caption..].find("</table>").unwrap() + "</table>".len();
            format!("{}{}{}", wrap(&body[..start]), &body[start..end], wrap(&body[end..]))
        }
        None => wrap(body),
    };
    if used.is_empty() {
        return body;
    }
    let rows: Vec<String> = used
        .iter()
        .map(|s| {
            let row = [
                maths::inline(&s.symbol).replace(INLINE_MATH_STYLE, ""),
                s.meaning.clone(),
                s.units.clone(),
            ];
            let cells: Vec<String> = row.iter().map(|c| Value::String(c.clone()).to_string()).collect();
            format!("{}: [{}]", Value::String(s.key.clone()), cells.join(", "))
        })
        .collect();
    let json = format!("{{{}}}", rows.join(", ")).replace("</", "<\\/");
    format!("{body}\n<script type=\"application/json\" id=\"symbols\">{json}</script>")
}

/// KaTeX's stylesheet and script from the copy beside the notes, and the line that typesets each `.eq`.
fn katex_head() -> String {
    let options = r#"{"displayMode": true, "throwOnError": false, "strict": "error", "output": "htmlAndMathml"}"#;
    // Inline maths (N-3) too, each kept as its Unicode if KaTeX can't set it.
    let inline = r#"{"throwOnError": true, "strict": "ignore", "output": "htmlAndMathml"}"#;
    let typeset = format!(
        "document.querySelectorAll('.eq[data-tex]').forEach(e => {{ katex.render(e.dataset.tex, e, {options}); \
         e.removeAttribute('role'); e.removeAttribute('aria-label') }}); \
         document.querySelectorAll('.m[data-tex]').forEach(e => {{ try {{ katex.render(e.dataset.tex, e, {inline}) }} \
         catch (err) {{}} }})"
    );
    format!(
        "<link rel=\"stylesheet\" href=\"katex/katex.min.css\">\n<script defer src=\"katex/katex.min.js\" onload=\"{}\"></script>\n",
        escape(&typeset)
    )
}

/// A page: `notes.css` and `notes.js` read before it paints; `body` in its `<main>`, beside the `sidebar` if any.
pub fn document(title: &str, body: &str, katex: bool, sidebar: &str) -> String {
    let main = format!("<main id=\"content\" tabindex=\"-1\">\n{body}\n</main>");
    let layout = if sidebar.is_empty() {
        main
    } else {
        format!("<div class=\"layout\">\n{sidebar}\n{main}\n</div>")
    };
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{}</title>\n\
         <script src=\"notes.js\"></script>\n<link rel=\"stylesheet\" href=\"notes.css\">\n{}</head>\n<body>\n\
         <a class=\"skip\" href=\"#content\">Skip to the notes</a>\n{layout}\n</body>\n</html>\n",
        escape(title),
        if katex { katex_head() } else { String::new() }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_widget_s_figure_keeps_its_svg_marked() {
        let svg = "<svg width='360'><line/></svg>";
        assert_eq!(
            with_widget(svg, r#" width="360" data-widget="response-map""#),
            "<svg width='360' data-widget=\"response-map\"><line/></svg>"
        );
        assert_eq!(with_widget(svg, r#" width="360""#), svg);
        assert_eq!(
            with_widget(svg, r#" data-widget="Bad name""#),
            svg,
            "a name the loader can't import"
        );
    }

    #[test]
    fn a_symbol_list_splits_at_its_own_commas_only() {
        assert_eq!(
            top_level_parts("<i>m</i>, <i>k</i>, <i>c</i>"),
            ["<i>m</i>", "<i>k</i>", "<i>c</i>"]
        );
        assert_eq!(
            top_level_parts("ODS, <i>G</i><sub>ref,j</sub>, <i>f</i>(<i>t</i>, <i>x</i>)"),
            ["ODS", "<i>G</i><sub>ref,j</sub>", "<i>f</i>(<i>t</i>, <i>x</i>)"]
        );
        assert_eq!(top_level_parts("<i>ω</i>"), ["<i>ω</i>"]);
    }

    #[test]
    fn a_notation_rows_symbols_are_each_their_own_maths() {
        let table = "<table><caption>Each symbol on this page, what it means and its units</caption>\
                     <tr><th>Symbol</th></tr><tr><td><a name=\"sym-m\"></a><span class=\"m\" style=\"s\">\
                     <i>m</i>, <i>k</i></span></td><td>mass, stiffness</td></tr></table>";
        let other = "<table><tr><td><span class=\"m\"><i>a</i>, <i>b</i></span></td></tr></table>";
        let out = symbol_lists(&format!("{table}{other}"));
        assert!(out.contains(
            "<td><a name=\"sym-m\"></a><span class=\"m\" style=\"s\"><i>m</i></span>, \
             <span class=\"m\" style=\"s\"><i>k</i></span></td><td>mass, stiffness</td>"
        ));
        assert!(out.ends_with(other), "only the notation tables");
    }
}
