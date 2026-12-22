//! Numbers as the pages print them, in one place: `view_models/text.py`, which this mirrors (its docstring has the
//! rules). One rule for trailing zeros (dropped unless `zeros`), no "−0", no e-notation: thousands separators from
//! 10,000, and a power of ten only past 10⁹ or below 10⁻⁵ (2.5×10⁻⁶).

const PREFIXES: [(&str, f64); 8] = [
    ("G", 1e9),
    ("M", 1e6),
    ("k", 1e3),
    ("", 1.0),
    ("m", 1e-3),
    ("µ", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
];
const SEPARATE_FROM: i32 = 4; // 10⁴: thousands separators from 10,000
const POWER_FROM: i32 = 9; // a power of ten past 10⁹ ...
const POWER_BELOW: i32 = -5; // ... and below 10⁻⁵

/// `value` to `digits` significant figures, trailing zeros dropped (`number(v, digits)`).
pub fn number(value: f64, digits: usize) -> String {
    number_with(value, digits, false, false)
}

/// `number` with its options: `zeros` keeps trailing zeros, `plus` signs a positive value (a change).
pub fn number_with(value: f64, digits: usize, zeros: bool, plus: bool) -> String {
    if plus && value > 0.0 {
        return format!("+{}", number_with(value, digits, zeros, false));
    }
    if value == 0.0 {
        return "0".into();
    }
    if !value.is_finite() {
        return if value > 0.0 {
            "∞"
        } else if value < 0.0 {
            "−∞"
        } else {
            "–"
        }
        .into();
    }
    let digits = digits.max(1);
    let shown: f64 = format!("{:.*e}", digits - 1, value).parse().expect("a number");
    let power = shown.abs().log10().floor() as i32;
    if !(POWER_BELOW..POWER_FROM).contains(&power) {
        let mantissa = number_with(shown / 10f64.powi(power), digits, zeros, false);
        return format!("{mantissa}×10{}", superscript(power));
    }
    let decimals = (digits as i32 - 1 - power).max(0) as usize;
    let mut text = format!("{shown:.decimals$}");
    if power >= SEPARATE_FROM {
        text = separate(&text);
    }
    if !zeros && text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    if text.starts_with('-') && shown == 0.0 {
        text.remove(0);
    }
    text
}

/// A matrix's entry to `digits` figures, 0 where it's below 10⁻¹⁰ of `scale` (the matrix's largest).
pub fn entry(value: f64, scale: f64, digits: usize) -> String {
    if value.abs() <= 1e-10 * scale {
        "0".into()
    } else {
        number(value, digits)
    }
}

/// A number with an SI prefix from `largest` down to `smallest` (`fmt(0.0251, "m", 3, "k", "n")` is "25.1 mm").
pub fn fmt_with(value: f64, unit: &str, digits: usize, largest: &str, smallest: &str, zeros: bool) -> String {
    if !value.is_finite() {
        return format!("{} {unit}", number(value, 3));
    }
    if value == 0.0 {
        return format!("0 {unit}");
    }
    let index = |p: &str| PREFIXES.iter().position(|(n, _)| *n == p).expect("an SI prefix");
    let scales = &PREFIXES[index(largest)..=index(smallest)];
    let near = 1.0 - 0.5 * 10f64.powi(-(digits as i32)); // 999.6 µm rounds to 1.00 mm
    let (prefix, scale) = scales
        .iter()
        .find(|(_, s)| value.abs() >= s * near)
        .unwrap_or(&scales[scales.len() - 1]);
    format!("{} {prefix}{unit}", number_with(value / scale, digits, zeros, false))
}

/// `fmt_with` to 3 figures, from "k" down to "n".
pub fn fmt(value: f64, unit: &str) -> String {
    fmt_with(value, unit, 3, "k", "n", false)
}

/// A number and its unit, no prefix.
pub fn plain(value: f64, unit: &str, digits: usize) -> String {
    format!("{} {unit}", number(value, digits)).trim().to_string()
}

/// `value` to `decimals` places, trailing zeros and a bare point dropped, no −0.
pub fn fixed(value: f64, decimals: usize) -> String {
    let mut text = format!("{value:.decimals$}");
    if text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    if text == "-0" || text.is_empty() {
        "0".into()
    } else {
        text
    }
}

/// A number box's text, as the Python's `panels.NumberBox` shows it: `fixed` to its `decimals`, thousands separated
/// from 10,000 (12,500 N/m).
pub fn box_text(value: f64, decimals: usize) -> String {
    let text = fixed(value, decimals);
    if value.abs() < 1e4 {
        return text;
    }
    let (whole, part) = text
        .split_once('.')
        .map_or((text.as_str(), None), |(w, p)| (w, Some(p)));
    let (sign, digits) = whole.strip_prefix('-').map_or(("", whole), |d| ("-", d));
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    match part {
        Some(p) => format!("{sign}{grouped}.{p}"),
        None => format!("{sign}{grouped}"),
    }
}

/// A number box's text read back: separators and a typographic minus taken (None: not a number).
pub fn box_number(text: &str) -> Option<f64> {
    text.trim().replace(',', "").replace('−', "-").parse().ok()
}

/// 20 log₁₀ of an amplitude ratio.
pub fn db(ratio: f64) -> f64 {
    if ratio > 0.0 {
        20.0 * ratio.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// `text` in theme role `role`'s color, as `<span role="…">`, which the page paints.
pub fn tint(role: &str, text: &str, bold: bool) -> String {
    if bold {
        format!("<span role=\"{role}\"><b>{text}</b></span>")
    } else {
        format!("<span role=\"{role}\">{text}</span>")
    }
}

fn superscript(power: i32) -> String {
    power
        .to_string()
        .chars()
        .map(|c| match c {
            '-' => '⁻',
            d => ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).expect("a digit") as usize],
        })
        .collect()
}

/// "12345.6" as "12,345.6".
fn separate(text: &str) -> String {
    let (sign, rest) = text.strip_prefix('-').map_or(("", text), |r| ("-", r));
    let (whole, frac) = rest.split_once('.').map_or((rest, None), |(w, f)| (w, Some(f)));
    let mut out = String::new();
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    match frac {
        Some(f) => format!("{sign}{out}.{f}"),
        None => format!("{sign}{out}"),
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_box_shows_its_number_as_the_pythons_number_box() {
        assert_eq!(box_text(1.0, 3), "1");
        assert_eq!(box_text(0.25, 3), "0.25");
        assert_eq!(box_text(3.0, 2), "3");
        assert_eq!(box_text(0.0001, 6), "0.0001");
        assert_eq!(box_text(12500.0, 1), "12,500");
        assert_eq!(box_text(-1234567.5, 1), "-1,234,567.5");
        assert_eq!(box_number("12,500"), Some(12500.0));
        assert_eq!(box_number("−2.5"), Some(-2.5));
        assert_eq!(box_number("kg"), None);
    }

    use super::*;

    #[test]
    fn numbers_print_by_the_one_rule() {
        assert_eq!(number(2.5, 3), "2.5");
        assert_eq!(number_with(24.0, 3, true, false), "24.0");
        assert_eq!(number(12_345.0, 3), "12,300");
        assert_eq!(number(2.5e-6, 3), "2.5×10⁻⁶");
        assert_eq!(number(-1e-20, 3), "-1×10⁻²⁰");
        assert_eq!(fmt(0.0251, "m"), "25.1 mm");
        assert_eq!(fmt(999.6e-6, "m"), "1 mm");
        assert_eq!(fixed(-0.0001, 2), "0");
    }
}
