//! Inline maths for KaTeX (#950 B2, N-3): an `<m>` as `maths::inline` writes it (Unicode, its variables in
//! `<i>`, its scripts in `<sub>` and `<sup>`) read back as LaTeX, which the page puts in the span's `data-tex`
//! for KaTeX to typeset in the browser, as it does the display equations. The Unicode stays in the span: it is
//! what a page shows before KaTeX (or without the script, or printed from a reader), what the search reads, and
//! what the page keeps if KaTeX can't typeset the LaTeX.
//!
//! An italic letter is a variable (`x`), an upright word a function (`\sin`) or a label (`\mathrm{floor}`), a
//! Greek letter its command (upper case upright, as TeX sets it); a Unicode script (`²`, `₁`, `ᵀ`) a script; a
//! combining dot or hat an accent on the character before it; `√` a root over the next item or a bracket.
//!
//! Working on it: `tex` returns `None` for what it can't read (a tag or a character it doesn't know), which
//! stays Unicode; `tests/main.rs` checks that every form the course uses is read, and the tests here what each
//! reads as. A new character in the notes' maths goes in `SYMBOL` (or `GREEK`).

use std::sync::LazyLock;

use regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

use crate::html::{escape, unescape};

/// An `.m` span `maths::inline` wrote: its tags only these.
static SPAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"<span class="m">([^<]*(?:</?(?:i|sub|sup|b)>[^<]*)*)</span>"#).unwrap());
static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>|[^<]+").unwrap());

/// Each `.m` span in `body` given its LaTeX, as `data-tex`; the count given, and the count left as they were.
pub fn typeset(body: &str) -> (String, usize, usize) {
    let (mut read, mut left) = (0, 0);
    let out = SPAN.replace_all(body, |c: &Captures| match tex(&c[1]) {
        Some(t) => {
            read += 1;
            format!("<span class=\"m\" data-tex=\"{}\">{}</span>", escape(&t), &c[1])
        }
        None => {
            left += 1;
            c[0].to_string()
        }
    });
    (out.into_owned(), read, left)
}

const GREEK: &[(char, &str)] = &[
    ('α', "alpha"),
    ('β', "beta"),
    ('γ', "gamma"),
    ('δ', "delta"),
    ('ε', "varepsilon"),
    ('ϵ', "epsilon"),
    ('ζ', "zeta"),
    ('η', "eta"),
    ('θ', "theta"),
    ('ϑ', "vartheta"),
    ('ι', "iota"),
    ('κ', "kappa"),
    ('λ', "lambda"),
    ('μ', "mu"),
    ('µ', "mu"),
    ('ν', "nu"),
    ('ξ', "xi"),
    ('π', "pi"),
    ('ρ', "rho"),
    ('σ', "sigma"),
    ('τ', "tau"),
    ('υ', "upsilon"),
    ('φ', "varphi"),
    ('ϕ', "phi"),
    ('χ', "chi"),
    ('ψ', "psi"),
    ('ω', "omega"),
    ('Γ', "Gamma"),
    ('Δ', "Delta"),
    ('Θ', "Theta"),
    ('Λ', "Lambda"),
    ('Ξ', "Xi"),
    ('Π', "Pi"),
    ('Σ', "Sigma"),
    ('Υ', "Upsilon"),
    ('Φ', "Phi"),
    ('Ψ', "Psi"),
    ('Ω', "Omega"),
];

/// A character's LaTeX, and what kind of item it is (an operator or bracket is spaced by TeX: a space beside it is
/// dropped).
const SYMBOL: &[(char, &str, Kind)] = &[
    ('−', "-", Kind::Op),
    ('–', "-", Kind::Op),
    ('+', "+", Kind::Op),
    ('-', "-", Kind::Op),
    ('=', "=", Kind::Op),
    ('<', "<", Kind::Op),
    ('>', ">", Kind::Op),
    ('/', "/", Kind::Op),
    (',', ",", Kind::Op),
    (';', ";", Kind::Op),
    (':', ":", Kind::Op),
    ('(', "(", Kind::Open),
    (')', ")", Kind::Close),
    ('[', "[", Kind::Open),
    (']', "]", Kind::Close),
    ('|', "|", Kind::Op),
    ('!', "!", Kind::Atom),
    ('.', ".", Kind::Atom),
    ('·', r"\cdot", Kind::Op),
    ('×', r"\times", Kind::Op),
    ('≈', r"\approx", Kind::Op),
    ('≤', r"\le", Kind::Op),
    ('≥', r"\ge", Kind::Op),
    ('≪', r"\ll", Kind::Op),
    ('≫', r"\gg", Kind::Op),
    ('±', r"\pm", Kind::Op),
    ('∓', r"\mp", Kind::Op),
    ('∝', r"\propto", Kind::Op),
    ('→', r"\to", Kind::Op),
    ('≠', r"\ne", Kind::Op),
    ('∼', r"\sim", Kind::Op),
    ('~', r"\sim", Kind::Op),
    ('≡', r"\equiv", Kind::Op),
    ('⊗', r"\otimes", Kind::Op),
    ('∞', r"\infty", Kind::Atom),
    ('∂', r"\partial", Kind::Atom),
    ('∫', r"\int", Kind::Op),
    ('∑', r"\sum", Kind::Op),
    ('∇', r"\nabla", Kind::Atom),
    ('⟨', r"\langle", Kind::Open),
    ('⟩', r"\rangle", Kind::Close),
    ('‖', r"\|", Kind::Op),
    ('…', r"\dots", Kind::Atom),
    ('½', r"\tfrac12", Kind::Atom),
    ('¼', r"\tfrac14", Kind::Atom),
    ('¾', r"\tfrac34", Kind::Atom),
    ('ℓ', r"\ell", Kind::Atom),
    ('ℒ', r"\mathcal{L}", Kind::Atom),
    ('%', r"\%", Kind::Atom),
    ('&', r"\&", Kind::Atom),
    ('#', r"\#", Kind::Atom),
    ('{', r"\{", Kind::Open),
    ('}', r"\}", Kind::Close),
    ('*', "*", Kind::Op),
    ('\'', "'", Kind::Atom),
];
const ACCENTS: &[(char, &str)] = &[
    ('\u{307}', r"\dot"),
    ('\u{308}', r"\ddot"),
    ('\u{302}', r"\hat"),
    ('\u{303}', r"\tilde"),
    ('\u{304}', r"\bar"),
    ('\u{305}', r"\overline"),
];
const SUPERS: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿᵀᴴ°′″";
const SUPER_TEX: &[&str] = &[
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "+",
    "-",
    "(",
    ")",
    "n",
    r"\mathsf{T}",
    r"\mathsf{H}",
    r"\circ",
    r"\prime",
    r"\prime\prime",
];
const SUBS: &str = "₀₁₂₃₄₅₆₇₈₉₊₋₍₎";
/// The upright words KaTeX has as functions, spaced as operators.
const FUNCTIONS: &str = "sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan exp ln log lg det max min sup \
    inf lim arg";

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Atom,
    Op,
    Open,
    Close,
    Space,
}

/// An item of the formula: its LaTeX, its kind, and whether it already carries a sub- or superscript.
#[derive(Clone, Debug)]
struct Item {
    tex: String,
    kind: Kind,
    sub: bool,
    sup: bool,
}

impl Item {
    fn new(tex: impl Into<String>, kind: Kind) -> Self {
        Item {
            tex: tex.into(),
            kind,
            sub: false,
            sup: false,
        }
    }
}

/// What a `<sub>`, `<sup>` or `<b>` holds, while it's read.
struct Frame {
    tag: &'static str,
    items: Vec<Item>,
}

/// `inner`, an `.m` span's content, as LaTeX, or `None` if it holds something this can't read.
pub fn tex(inner: &str) -> Option<String> {
    let mut frames = vec![Frame {
        tag: "",
        items: Vec::new(),
    }];
    let mut italic = 0;
    for token in TOKEN.find_iter(inner).map(|m| m.as_str()) {
        match token {
            "<i>" => italic += 1,
            "</i>" => italic -= 1,
            "<sub>" | "<sup>" | "<b>" => frames.push(Frame {
                tag: match token {
                    "<sub>" => "sub",
                    "<sup>" => "sup",
                    _ => "b",
                },
                items: Vec::new(),
            }),
            "</sub>" | "</sup>" | "</b>" => {
                let frame = frames.pop()?;
                if frames.is_empty() || format!("</{}>", frame.tag) != token {
                    return None;
                }
                let body = join(&roots(frame.items)?);
                let items = &mut frames.last_mut()?.items;
                match frame.tag {
                    "b" => items.push(Item::new(format!(r"\boldsymbol{{{body}}}"), Kind::Atom)),
                    tag => script(items, tag == "sup", &body),
                }
            }
            t if t.starts_with('<') => return None,
            text => {
                let in_script = frames.len() > 1;
                read(&unescape(text), italic > 0, in_script, &mut frames.last_mut()?.items)?;
            }
        }
    }
    if frames.len() != 1 {
        return None;
    }
    let items = frames.pop()?.items;
    Some(join(&roots(items)?))
}

/// `body` as a script on the last item: a second superscript (`x⁺′`) on an empty base after it.
fn script(items: &mut Vec<Item>, sup: bool, body: &str) {
    let mark = if sup { '^' } else { '_' };
    match items.last_mut() {
        Some(last) if last.kind != Kind::Space && !(if sup { last.sup } else { last.sub }) => {
            last.tex = format!("{}{mark}{{{body}}}", last.tex);
            if sup {
                last.sup = true;
            } else {
                last.sub = true;
            }
        }
        _ => {
            let mut item = Item::new(format!("{{}}{mark}{{{body}}}"), Kind::Atom);
            item.sup = sup;
            item.sub = !sup;
            items.push(item);
        }
    }
}

/// `text`'s characters as items: letters, words, symbols, scripts and accents.
fn read(text: &str, italic: bool, in_script: bool, items: &mut Vec<Item>) -> Option<()> {
    let text: String = text
        .replace('≠', "\u{0}")
        .nfd()
        .collect::<String>()
        .replace('\u{0}', "≠");
    let chars: Vec<char> = text.chars().filter(|c| *c != '\u{2060}').collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            items.push(Item::new("", Kind::Space));
        } else if c == '\\' && chars.get(i + 1) == Some(&',') {
            items.push(Item::new(r"\,", Kind::Atom)); // the notes' thin space in a number: 18\,200
            i += 2;
            continue;
        } else if let Some((_, accent)) = ACCENTS.iter().find(|(a, _)| *a == c) {
            let last = items.last_mut().filter(|l| l.kind == Kind::Atom && !l.sub && !l.sup)?;
            last.tex = format!("{accent}{{{}}}", last.tex);
        } else if SUPERS.contains(c) {
            let mut body = String::new();
            let mut j = i;
            while let Some(at) = chars.get(j).and_then(|s| SUPERS.chars().position(|x| x == *s)) {
                body.push_str(SUPER_TEX[at]);
                if SUPER_TEX[at].starts_with('\\') {
                    body.push(' ');
                }
                j += 1;
            }
            if body.trim() == r"\prime" || body.trim() == r"\prime\prime" {
                // a prime is TeX's own superscript
                let primes = "'".repeat(if body.contains(r"\prime\prime") { 2 } else { 1 });
                match items.last_mut() {
                    Some(last) if last.kind != Kind::Space && !last.sup => last.tex.push_str(&primes),
                    _ => items.push(Item::new(format!("{{}}{primes}"), Kind::Atom)),
                }
            } else {
                script(items, true, body.trim());
            }
            i = j;
            continue;
        } else if SUBS.contains(c) {
            let mut body = String::new();
            let mut j = i;
            while let Some(at) = chars.get(j).and_then(|s| SUBS.chars().position(|x| x == *s)) {
                body.push("0123456789+-()".chars().nth(at)?);
                j += 1;
            }
            script(items, false, &body);
            i = j;
            continue;
        } else if let Some((_, name)) = GREEK.iter().find(|(g, _)| *g == c) {
            items.push(Item::new(format!(r"\{name}"), Kind::Atom));
        } else if c.is_ascii_alphabetic() {
            let mut j = i;
            while chars.get(j).is_some_and(|x| x.is_ascii_alphabetic()) {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect();
            if italic {
                items.extend(word.chars().map(|l| Item::new(l.to_string(), Kind::Atom)));
            } else if !in_script && FUNCTIONS.split_whitespace().any(|f| f == word) {
                items.push(Item::new(format!(r"\{word}"), Kind::Op));
            } else {
                items.push(Item::new(format!(r"\mathrm{{{word}}}"), Kind::Atom));
            }
            i = j;
            continue;
        } else if c.is_ascii_digit() {
            items.push(Item::new(c.to_string(), Kind::Atom));
        } else if c == '√' {
            items.push(Item::new("√", Kind::Op));
        } else {
            let (_, tex, kind) = SYMBOL.iter().find(|(s, _, _)| *s == c)?;
            items.push(Item::new(*tex, *kind));
        }
        i += 1;
    }
    Some(())
}

/// Each `√` a root over the bracket after it (its brackets dropped, the bar says it) or the item after it.
fn roots(items: Vec<Item>) -> Option<Vec<Item>> {
    let mut out: Vec<Item> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        if items[i].tex != "√" {
            out.push(items[i].clone());
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while items.get(j).is_some_and(|x| x.kind == Kind::Space) {
            j += 1;
        }
        let first = items.get(j)?;
        let (inside, next) = if first.tex == "(" && !first.sub && !first.sup {
            let mut depth = 0;
            let mut k = j;
            loop {
                let x = items.get(k)?;
                if x.kind == Kind::Open {
                    depth += 1;
                } else if x.kind == Kind::Close {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                k += 1;
            }
            if items[k].sub || items[k].sup {
                (items[j..=k].to_vec(), k + 1) // (…)² keeps its brackets for its script
            } else {
                (items[j + 1..k].to_vec(), k + 1)
            }
        } else {
            (vec![first.clone()], j + 1)
        };
        out.push(Item::new(format!(r"\sqrt{{{}}}", join(&roots(inside)?)), Kind::Atom));
        i = next;
    }
    Some(out)
}

/// The items as LaTeX: a space kept (`\ `) only between two items TeX would set touching, a word and a number.
fn join(items: &[Item]) -> String {
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        if item.kind == Kind::Space {
            let before = items[..i].iter().rev().find(|x| x.kind != Kind::Space);
            let after = items[i + 1..].iter().find(|x| x.kind != Kind::Space);
            let spaced = |x: Option<&Item>| x.is_some_and(|x| x.kind == Kind::Atom);
            let word =
                |x: Option<&Item>| x.is_some_and(|x| x.tex.starts_with(r"\mathrm{") || x.tex.starts_with(r"\text"));
            if spaced(before) && spaced(after) && (word(before) || word(after)) && !out.ends_with(r"\ ") {
                out.push_str(r"\ ");
            }
            continue;
        }
        if out.ends_with(|c: char| c.is_ascii_alphabetic())
            && out
                .rsplit('\\')
                .next()
                .is_some_and(|w| w.chars().all(|c| c.is_ascii_alphabetic()))
            && out.contains('\\')
            && item.tex.starts_with(|c: char| c.is_ascii_alphabetic())
        {
            out.push(' '); // \omega then n, not \omegan
        }
        out.push_str(&item.tex);
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::tex;

    #[test]
    fn a_span_reads_as_latex() {
        let t = |s: &str| tex(s).unwrap();
        assert_eq!(t("<i>ζ</i> = <i>η</i>/\u{2060}2"), r"\zeta=\eta/2");
        assert_eq!(t("<i>p</i><sub>0</sub>"), "p_{0}");
        assert_eq!(t("<i>ω</i><sub><i>n</i></sub>"), r"\omega_{n}");
        assert_eq!(t("<i>σ</i><sub>mn</sub>"), r"\sigma_{\mathrm{mn}}");
        assert_eq!(t("<i>α</i> = <i>ka</i> sin <i>θ</i>"), r"\alpha=ka\sin\theta");
        assert_eq!(
            t("√(<i>k</i><sub><i>x</i></sub><sup>2</sup> + <i>k</i>)"),
            r"\sqrt{k_{x}^{2}+k}"
        );
        assert_eq!(t("√<i>ω</i>"), r"\sqrt{\omega}");
        assert_eq!(t("Ω̇"), r"\dot{\Omega}");
        assert_eq!(t("<i>ẋ</i>"), r"\dot{x}");
        assert_eq!(t("<i>r</i> ≠ <i>s</i>"), r"r\ne s");
        assert_eq!(t("Φᵀ<i>M</i>Φ"), r"\Phi^{\mathsf{T}}M\Phi");
        assert_eq!(t("10⁻³"), "10^{-3}");
        assert_eq!(t("−<i>cw</i><sup>+</sup>′"), "-cw^{+}{}'");
        assert_eq!(t("<i>x</i>′"), "x'");
        assert_eq!(t("300 rpm"), r"300\ \mathrm{rpm}");
        assert_eq!(t("<b><i>q</i></b>"), r"\boldsymbol{q}");
        assert_eq!(t("√(18\\,200/\u{2060}300)"), r"\sqrt{18\,200/300}");
        assert_eq!(t("e<sup>−√<i>x</i></sup>"), r"\mathrm{e}^{-\sqrt{x}}");
        assert!(tex("<i>x</i> ☃").is_none(), "a character it doesn't know stays Unicode");
    }
}
