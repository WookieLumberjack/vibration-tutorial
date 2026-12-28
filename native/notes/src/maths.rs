//! The notes' maths (`course/maths.py`'s): `<m>` inline maths as HTML, its variables in italic, and a display
//! equation's plain-text reading, for its name and the search.

use std::sync::LazyLock;

use regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

use crate::html::escape;

pub const INLINE_SIZE: f64 = 1.1; // inline maths' size over the text's (STIX's x-height is smaller)

const UPRIGHT: &str = "sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan exp ln log lg Re Im det max min \
    sup inf lim sgn arg rms erf tr diag Hz kHz dB rpm rad mm cm kg kN MPa GPa kPa Pa ms µs dof DOF FRF MAC RMS PSD \
    SRS cpm";

// A letter: not upper-case Greek, ² ⁿ ₁ or ½ (Python's `[^\W\d_…]`: its \w has no combining marks, Rust's has).
const LETTER: &str = r"[\p{L}\p{Nl}\p{No}&&[^\x{391}-\x{3a9}\x{b2}\x{b3}\x{b9}\x{2070}-\x{209f}\x{bc}-\x{be}]]";
static WORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"&#?\w+;|[\x{{391}}-\x{{3a9}}]+|{LETTER}(?:{LETTER}|[\x{{300}}-\x{{36f}}])*"
    ))
    .unwrap()
});
static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());
static MATH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<m>(.*?)</m>").unwrap());
static MARKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\x{300}-\x{36f}]").unwrap());
const JOINER: char = '\u{2060}'; // after | and /, so a line never breaks inside the maths

/// `text` with each `<m>…</m>` set as inline maths.
pub fn markup(text: &str) -> String {
    MATH.replace_all(text, |c: &Captures| inline(&c[1])).into_owned()
}

/// `<m>` maths as HTML: its variables in italic, the whole in the maths font (`.m`).
pub fn inline(fragment: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let mut at = 0;
    for m in TAG.find_iter(fragment) {
        parts.push(&fragment[at..m.start()]);
        parts.push(m.as_str());
        at = m.end();
    }
    parts.push(&fragment[at..]);
    let mut out = String::new();
    let (mut script, mut upright) = (0i32, 0i32);
    for (i, part) in parts.iter().enumerate() {
        if part.starts_with('<') {
            let name = part.trim_matches(|c| matches!(c, '<' | '/' | '>'));
            let name = name.split_whitespace().next().unwrap_or("").to_lowercase();
            let closing = part.starts_with("</");
            let step = if closing { -1 } else { 1 };
            if name == "sub" || name == "sup" {
                script += step;
            } else if matches!(name.as_str(), "rm" | "i" | "b") {
                upright += step;
                if name == "rm" {
                    continue;
                }
            }
            out.push_str(part);
        } else if upright != 0 {
            out.push_str(part);
        } else {
            let joined: String = part
                .chars()
                .flat_map(|c| if c == '|' || c == '/' { vec![c, JOINER] } else { vec![c] })
                .collect();
            let mut text = WORD
                .replace_all(&joined, |c: &Captures| word(&c[0], script > 0))
                .into_owned();
            if text.ends_with("<i>e</i>") && parts.get(i + 1) == Some(&"<sup>") {
                text.truncate(text.len() - "<i>e</i>".len());
                text.push('e'); // e to a power: Euler's number, upright
            }
            out.push_str(&text);
        }
    }
    format!("<span class=\"m\">{out}</span>")
}

fn word(word: &str, in_script: bool) -> String {
    let first = word.chars().next().unwrap_or(' ');
    if word.starts_with('&') || UPRIGHT.split_whitespace().any(|u| u == word) || ('Α'..='Ω').contains(&first) {
        return word.to_string(); // an entity, a function or unit, upper-case Greek
    }
    if in_script && MARKS.replace_all(word, "").chars().count() > 1 {
        return word.to_string(); // a label: F_floor, δ_mm
    }
    format!("<i>{word}</i>")
}

// A minus that starts an operand is a sign: written {-}, TeX spaces it as one.
static SIGN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|[=(\[,<>]|\\(?:pm|mp|approx|le|ge|lt|gt|quad|qquad|left\(|left\[)\s?)\s*-").unwrap()
});

/// An `<eq>`'s HTML: its LaTeX for KaTeX (`data-tex`), its plain text shown until then and its name meanwhile.
pub fn display(latex: &str) -> String {
    let spaced = latex.split_whitespace().collect::<Vec<_>>().join(" ");
    let latex = SIGN.replace_all(&spaced, |c: &Captures| format!("{} {{-}}", &c[1]));
    let alt = escape(&plain(&latex));
    let tex = escape(&latex);
    format!(
        "<p align=\"center\"><span class=\"eq\" role=\"math\" aria-label=\"{alt}\" data-tex=\"{tex}\">{alt}</span></p>"
    )
}

static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[A-Za-z]+|\\.|[{}^_&]|[^\\{}^_&]").unwrap());
static WRAPPED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\w\p{No}\p{Nl}\x{370}-\x{3ff}\x{300}-\x{36f}]+$").unwrap());
static SPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

/// A rough Unicode reading of `latex` (fractions as a/b, roots as √): for a name and the search, not for show.
pub fn plain(latex: &str) -> String {
    let tokens: Vec<&str> = TOKEN.find_iter(latex).map(|m| m.as_str()).collect();
    let (text, _) = run(&tokens, 0, None);
    let text: String = SPACE.replace_all(&text, " ").trim().to_string();
    text.nfc().collect()
}

fn group(tokens: &[&str], mut i: usize) -> (String, usize) {
    while i < tokens.len() && tokens[i] == " " {
        i += 1;
    }
    if i >= tokens.len() {
        return (String::new(), i);
    }
    if tokens[i] == "{" {
        return run(tokens, i + 1, Some("}"));
    }
    (run(&tokens[i..i + 1], 0, None).0, i + 1)
}

fn wrap(s: &str) -> String {
    let s = s.trim();
    if s.chars().count() <= 1 || WRAPPED.is_match(s) {
        s.to_string()
    } else {
        format!("({s})")
    }
}

const SUPER_FROM: &str = "0123456789+-−()n";
const SUPER_TO: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁽⁾ⁿ";

fn superscript(s: &str) -> String {
    s.chars()
        .map(|c| {
            SUPER_FROM
                .chars()
                .position(|f| f == c)
                .map_or(c, |i| SUPER_TO.chars().nth(i).unwrap())
        })
        .collect()
}

fn run(tokens: &[&str], mut i: usize, stop: Option<&str>) -> (String, usize) {
    let mut out = String::new();
    while i < tokens.len() {
        let t = tokens[i];
        i += 1;
        if Some(t) == stop {
            break;
        }
        match t {
            "{" => {
                let (inner, j) = run(tokens, i, Some("}"));
                out.push_str(&inner);
                i = j;
            }
            "}" => {}
            r"\frac" | r"\dfrac" | r"\tfrac" => {
                let (a, j) = group(tokens, i);
                let (b, k) = group(tokens, j);
                out.push_str(&format!("{}/{}", wrap(&a), wrap(&b)));
                i = k;
            }
            r"\sqrt" => {
                let (a, j) = group(tokens, i);
                out.push_str(&format!("√{}", wrap(&a)));
                i = j;
            }
            r"\dot" | r"\ddot" | r"\bar" | r"\hat" | r"\tilde" => {
                let (a, j) = group(tokens, i);
                out.push_str(&a);
                out.push(match t {
                    r"\dot" => '\u{307}',
                    r"\ddot" => '\u{308}',
                    r"\bar" => '\u{304}',
                    r"\hat" => '\u{302}',
                    _ => '\u{303}',
                });
                i = j;
            }
            r"\mathrm" | r"\text" | r"\mathbf" | r"\boldsymbol" | r"\mathit" | r"\operatorname" | r"\mathsf"
            | r"\mathcal" => {
                let (a, j) = group(tokens, i);
                out.push_str(&a);
                i = j;
            }
            r"\begin" | r"\end" => i = group(tokens, i).1,
            "^" => {
                let (a, j) = group(tokens, i);
                let sup = a.trim();
                if sup.chars().all(|c| SUPER_FROM.contains(c)) {
                    out.push_str(&superscript(sup));
                } else {
                    out.push_str(&format!("^{}", wrap(sup)));
                }
                i = j;
            }
            "_" => {
                let (a, j) = group(tokens, i);
                out.push_str(&a);
                i = j;
            }
            "&" => out.push(' '),
            r"\\" => out.push_str("; "),
            r"\," | r"\;" | r"\:" | r"\!" | r"\ " | r"\quad" | r"\qquad" => out.push(' '),
            r"\left" | r"\right" | r"\big" | r"\Big" | r"\bigg" | r"\Bigg" | r"\displaystyle" | r"\limits" => {}
            r"\lt" => out.push('<'),
            r"\gt" => out.push('>'),
            r"\lbrace" => out.push('{'),
            r"\rbrace" => out.push('}'),
            r"\ldots" => out.push('…'),
            r"\cdots" => out.push('⋯'),
            _ if t.starts_with('\\') && t.len() > 1 => out.push_str(&symbol(t)),
            _ => out.push_str(t),
        }
    }
    (out, i)
}

/// A LaTeX command's character (latex2mathml's, for those the notes use), or its name if it has none.
fn symbol(command: &str) -> String {
    let name = &command[1..];
    if name.chars().count() == 1 && !name.chars().all(char::is_alphabetic) {
        return name.to_string(); // \{ \| \%
    }
    let found = SYMBOLS.iter().find(|(c, _)| *c == name).map(|(_, s)| *s);
    found.map_or_else(|| format!(" {name} "), str::to_string)
}

// latex2mathml's character for each command the notes' equations use (an operator name like \sin has none: its
// text stands in).
const SYMBOLS: &[(&str, &str)] = &[
    ("Delta", "Δ"),
    ("Gamma", "Γ"),
    ("Lambda", "Λ"),
    ("Omega", "Ω"),
    ("Phi", "Φ"),
    ("Psi", "Ψ"),
    ("Rightarrow", "⇒"),
    ("Theta", "Θ"),
    ("alpha", "α"),
    ("approx", "≈"),
    ("beta", "β"),
    ("cdot", "·"),
    ("chi", "χ"),
    ("circ", "∘"),
    ("ddots", "⋱"),
    ("delta", "δ"),
    ("dots", "…"),
    ("eta", "η"),
    ("gamma", "γ"),
    ("ge", "≥"),
    ("iint", "∬"),
    ("infty", "∞"),
    ("int", "∫"),
    ("kappa", "κ"),
    ("lambda", "λ"),
    ("langle", "⟨"),
    ("le", "≤"),
    ("lvert", "|"),
    ("mp", "∓"),
    ("mu", "μ"),
    ("nabla", "∇"),
    ("ne", "≠"),
    ("nu", "ν"),
    ("oint", "∮"),
    ("omega", "ω"),
    ("overline", "\u{305}"),
    ("partial", "∂"),
    ("phi", "ϕ"),
    ("pi", "π"),
    ("pm", "±"),
    ("propto", "∝"),
    ("psi", "ψ"),
    ("rangle", "⟩"),
    ("rho", "ρ"),
    ("rvert", "|"),
    ("sigma", "σ"),
    ("sum", "∑"),
    ("tau", "τ"),
    ("theta", "θ"),
    ("times", "×"),
    ("to", "→"),
    ("underbrace", "⏟"),
    ("varepsilon", "ε"),
    ("varphi", "φ"),
    ("vdots", "⋮"),
    ("xi", "ξ"),
    ("zeta", "ζ"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_maths_sets_its_variables_in_italic() {
        assert_eq!(
            inline("ζ = c/c<sub>c</sub>"),
            "<span class=\"m\"><i>ζ</i> = <i>c</i>/\u{2060}<i>c</i><sub><i>c</i></sub></span>"
        );
        assert_eq!(
            inline("F<sub>floor</sub>"),
            "<span class=\"m\"><i>F</i><sub>floor</sub></span>"
        );
        assert_eq!(inline("sin ωt"), "<span class=\"m\">sin <i>ωt</i></span>");
        assert_eq!(inline("e<sup>x</sup>"), "<span class=\"m\">e<sup><i>x</i></sup></span>");
    }

    #[test]
    fn an_equation_reads_as_plain_text() {
        assert_eq!(plain(r"\omega_n = \sqrt{k/m}"), "ωn = √(k/m)");
        assert_eq!(plain(r"x^2 + \frac{a}{b+c}"), "x² + a/(b+c)");
        assert_eq!(plain(r"\dot x"), "ẋ");
        assert_eq!(plain(r"\sin\theta"), "sin θ");
    }
}
