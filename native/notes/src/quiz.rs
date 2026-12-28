//! A page's Check yourself: its practice problems to try in the browser, asked once by the Rust's models
//! (`vib_models::problems`), so a problem's text ships from one place. Every problem but the specs (which need
//! the page's controls); a number typed and checked within its tolerance, a choice saying why it's wrong, each
//! with its working as the answer. Each problem's draws are its own (seeded by its page and key), so neither its
//! numbers nor its choices' order follow from another's.

use vib_models::problems::{Asked, ask};

use crate::data::Course;
use crate::html::text;
use crate::maths::markup;

/// The seed a problem is asked with in the notes: the same in every export.
pub fn seed(page: &str, key: &str) -> u64 {
    u64::from(crc32fast::hash(format!("{page}/{key}").as_bytes()))
}

/// Page `page`'s Check yourself, or "" if it has nothing to ask.
pub fn quiz_html(course: &Course, page: &str) -> String {
    let mut blocks = Vec::new();
    for problem in course.problems.get(page).map_or(&[][..], |p| p) {
        let q = ask(page, &problem.key, seed(page, &problem.key))
            .unwrap_or_else(|| panic!("{page}'s problem {} isn't in vib_models::problems", problem.key));
        if q.spec {
            continue;
        }
        let kind = format!("Problem: {}", problem.title);
        blocks.push(if q.choices.is_empty() {
            number(&kind, &q)
        } else {
            choice(&kind, &q)
        });
    }
    if blocks.is_empty() {
        return String::new();
    }
    let lead = "<p>This page's practice problems, to try here with one set of numbers (the app's Practice window asks \
                them afresh each time).</p>";
    format!(
        "<h3><a name=\"check-yourself\"></a>Check yourself</h3>\n{lead}\n{}\n",
        blocks.join("\n")
    )
}

fn choice(kind: &str, q: &Asked) -> String {
    let right = q.answer as usize;
    let items: String = q
        .choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mark = if i == right { " data-right" } else { "" };
            let why = q.why.get(i).filter(|w| !w.is_empty() && i != right);
            let why = why.map_or(String::new(), |w| format!("<div class=\"quiz-why\" hidden>{w}</div>"));
            format!("<li><button type=\"button\" class=\"quiz-choice\"{mark}>{c}</button>{why}</li>")
        })
        .collect();
    format!(
        "<div class=\"quiz\"><p class=\"quiz-kind\">{kind}</p><div class=\"quiz-prompt\">{}</div>\
         <ul class=\"quiz-choices\">{items}</ul><p class=\"quiz-said\" aria-live=\"polite\"></p><details class=\"quiz-answer\"><summary>The answer</summary>\
         <p><b>{}</b></p><p>{}</p></details></div>",
        markup(&q.prompt),
        q.choices[right],
        markup(&q.solution)
    )
}

fn number(kind: &str, q: &Asked) -> String {
    let unit = if q.unit.is_empty() {
        String::new()
    } else {
        format!(" <span class=\"quiz-unit\">{}</span>", q.unit)
    };
    let label = if q.unit.is_empty() {
        String::new()
    } else {
        format!(" in {}", text(&q.unit))
    };
    format!(
        "<div class=\"quiz\"><p class=\"quiz-kind\">{kind}</p><div class=\"quiz-prompt\">{}</div>\
         <form class=\"quiz-number\" data-answer=\"{:?}\" data-tolerance=\"{:?}\">\
         <input type=\"text\" inputmode=\"decimal\" autocomplete=\"off\" aria-label=\"Your answer{label}\">\
         {unit} <button type=\"submit\">Check</button><span class=\"quiz-verdict\" aria-live=\"polite\"></span></form>\
         <details class=\"quiz-answer\"><summary>The answer</summary><p>{}</p></details></div>",
        markup(&q.prompt),
        q.answer,
        q.tolerance,
        markup(&q.solution)
    )
}

/// `html` with `quiz` before its notation (or its Further reading, or at its end).
pub fn with_quiz(html: &str, quiz: &str) -> String {
    for anchor in ["<h3><a name=\"notation\"></a>", "<h3><a name=\"further-reading\"></a>"] {
        if html.contains(anchor) {
            return html.replacen(anchor, &format!("{quiz}{anchor}"), 1);
        }
    }
    format!("{html}{quiz}")
}
