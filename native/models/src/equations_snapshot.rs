//! The equations of motion at one instant, written out with numbers: `course/equations_snapshot.py`, which this
//! mirrors (its docstring has the rules), for the 3D rigid body (and the Gyroscope later).
//!
//! The Python writes Qt rich text, brackets as tables; this gives the same as `Part`s, paragraphs and equations of
//! words and brackets, for a front end to lay out, and `html` writes them as the Python does, character for
//! character, which `tests/equations_snapshot.rs` holds to `tests/golden/equations_snapshot.json`.

use crate::rotation::{M3, Snapshot, Turning};
use crate::text::number;

/// A vector (a column) or a matrix in square brackets: its entries as written, those in bold, and the power of ten
/// in front (0: none).
#[derive(Clone, Debug, PartialEq)]
pub struct Bracket {
    pub power: i32,
    pub cells: Vec<Vec<String>>,
    pub bold: Vec<Vec<bool>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Words(String),
    Bracket(Bracket),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Para(String), // rich text, without its <p>
    Equation(Vec<Piece>),
}

const SUPERSCRIPT: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];

/// A power of ten's exponent as superscript.
pub fn superscript(power: i32) -> String {
    power
        .to_string()
        .chars()
        .map(|c| {
            if c == '-' {
                '⁻'
            } else {
                SUPERSCRIPT[c.to_digit(10).unwrap() as usize]
            }
        })
        .collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The power of ten a bracket is written in: 0 for numbers between 0.01 and 10 000.
fn power_of(values: &[f64]) -> i32 {
    let top = largest(values);
    if top == 0.0 || (1e-2..1e4).contains(&top) {
        0
    } else {
        top.log10().floor() as i32
    }
}

/// An entry to about four figures of the bracket's largest, "0" if it would round to zero there (not "−0.000",
/// which round-off about zero gives on one machine and not another).
fn entry(value: f64, scale: f64, top: f64) -> String {
    // nudged: a top within round-off of a power of ten (a rotation's 1 ± an ulp) counts as it, on every machine
    let digits = (3 - ((top / scale).max(1e-300).log10() + 1e-6).floor() as i32).max(0) as usize;
    let v = value / scale;
    if v.abs() < 0.5 * 10f64.powi(-(digits as i32)) {
        return "0".into();
    }
    format!("{:.*}", digits, v).replace('-', "−")
}

/// A matrix (rows) in brackets; its non-zero off-diagonal entries bold when asked (the products of inertia).
pub fn bracket(rows: &[Vec<f64>], bold_off_diagonal: bool) -> Bracket {
    let all: Vec<f64> = rows.iter().flatten().copied().collect();
    let power = power_of(&all);
    let scale = 10f64.powi(power);
    let top = largest(&all);
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.iter().map(|v| entry(*v, scale, top)).collect())
        .collect();
    let bold = cells
        .iter()
        .enumerate()
        .map(|(i, r)| {
            r.iter()
                .enumerate()
                .map(|(j, c)| bold_off_diagonal && i != j && c != "0")
                .collect()
        })
        .collect();
    Bracket { power, cells, bold }
}

/// A vector as a column in brackets.
pub fn column(values: &[f64]) -> Bracket {
    let rows: Vec<Vec<f64>> = values.iter().map(|v| vec![*v]).collect();
    bracket(&rows, false)
}

pub fn matrix(m: &M3, bold_off_diagonal: bool) -> Bracket {
    let rows: Vec<Vec<f64>> = m.iter().map(|r| r.to_vec()).collect();
    bracket(&rows, bold_off_diagonal)
}

pub fn words(text: &str) -> Piece {
    Piece::Words(text.into())
}

pub fn b(bracket: Bracket) -> Piece {
    Piece::Bracket(bracket)
}

/// diag(I₁, I₂, I₃) in one power of ten: 10⁻⁴ × diag(6.5, 6.5, 4).
fn diag_text(i: &M3) -> String {
    let moments = [i[0][0], i[1][1], i[2][2]];
    let power = power_of(&moments);
    let scale = 10f64.powi(power);
    let text = format!(
        "diag({})",
        moments
            .iter()
            .map(|v| number(v / scale, 4))
            .collect::<Vec<_>>()
            .join(", ")
    );
    if power == 0 {
        text
    } else {
        format!("10{} × {text}", superscript(power))
    }
}

fn all_close(a: &M3, b: &M3, atol: f64) -> bool {
    (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() <= atol + 1e-5 * b[i][j].abs()))
}

/// The equations at `s`'s instant, in its axes, `where_` saying which (see the module's docstring).
pub fn snapshot_parts(s: &Snapshot, where_: &str, frame_note: &str, turning_note: &str) -> Vec<Part> {
    let mut out = vec![Part::Para(format!("<b>At t = {:.3} s</b>, {where_}:", s.t))];
    let own = s.turning == Turning::Fixed || all_close(&s.frame, &s.orientation, 1e-8);
    let inertia = if own {
        out.push(Part::Para(
            "Where the body is: B, its axes in space, as columns.".into(),
        ));
        out.push(Part::Equation(vec![words("B ="), b(matrix(&s.orientation, false))]));
        if s.turning == Turning::Fixed {
            "I = B I<sub>body</sub> Bᵀ ="
        } else {
            "I = I<sub>body</sub> ="
        }
    } else {
        out.push(Part::Para(format!(
            "Where the body is: A, the frame's axes in space (its columns), and AᵀB, the body's axes in the frame's. \
             {frame_note} B = A·(AᵀB) is the body's axes in space."
        )));
        out.push(Part::Equation(vec![
            words("A ="),
            b(matrix(&s.frame, false)),
            words("AᵀB ="),
            b(matrix(&s.turn(), false)),
        ]));
        "I = (AᵀB) I<sub>body</sub> (AᵀB)ᵀ ="
    };
    let bi = &s.body_inertia;
    let diagonal = all_close(
        bi,
        &[[bi[0][0], 0.0, 0.0], [0.0, bi[1][1], 0.0], [0.0, 0.0, bi[2][2]]],
        1e-8,
    );
    let source = if diagonal {
        diag_text(bi)
    } else {
        "the tensor in the body's own axes (the Inertia tab)".into()
    };
    out.push(Part::Para(format!(
        "The inertia tensor, kg·m² (products of inertia in bold), from I<sub>body</sub> = {source}:"
    )));
    out.push(Part::Equation(vec![words(inertia), b(matrix(&s.inertia, true))]));
    out.push(Part::Para(
        "L = Iω: angular momentum (N·m·s) from the angular velocity (rad/s).".into(),
    ));
    out.push(Part::Equation(vec![
        words("L ="),
        b(column(&s.momentum)),
        words("="),
        b(matrix(&s.inertia, true)),
        b(column(&s.omega)),
    ]));
    if s.turning == Turning::Fixed {
        out.push(Part::Para(
            "dL/dt = τ (N·m): fixed axes don't turn (Ω = 0), so L's components change only by the torque.".into(),
        ));
        out.push(Part::Equation(vec![
            words("dL/dt"),
            b(column(&s.rate)),
            words("="),
            words("τ"),
            b(column(&s.torque)),
        ]));
    } else {
        let body = s.turning == Turning::Body;
        let name = if body { "ω" } else { "Ω" };
        let lead = if body {
            "Euler's equations: the axes turn with the body (Ω = ω), and I is constant in them, so dL/dt = Iω̇."
                .to_string()
        } else {
            format!("The axes turn at Ω ({turning_note}), so L's components change by the torque less Ω × L.")
        };
        let rates: Vec<String> = s.frame_rate.iter().map(|v| number(*v, 4)).collect();
        out.push(Part::Para(
            format!(
                "{lead} dL/dt + {name} × L = τ (N·m), with {name} = ({}) rad/s:",
                rates.join(", ")
            )
            .replace('-', "−"),
        ));
        out.push(Part::Equation(vec![
            words("dL/dt"),
            b(column(&s.rate)),
            words("+"),
            words(&format!("{name} × L")),
            b(column(&s.carried())),
            words("="),
            words("τ"),
            b(column(&s.torque)),
        ]));
    }
    out.push(Part::Para(format!(
        "The two sides agree to {} % (dL/dt is from the samples either side: the rest is the simulation's step error).",
        number(100.0 * s.mismatch(), 2)
    )));
    out
}

/// A bracket as the Python's table.
pub fn bracket_html(br: &Bracket) -> String {
    let n = br.cells.len();
    let glyph = |i: usize, top: char, mid: char, bottom: char| {
        if i == 0 {
            top
        } else if i == n - 1 {
            bottom
        } else {
            mid
        }
    };
    let mut rows = String::new();
    for (i, r) in br.cells.iter().enumerate() {
        let cells: String = r
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let text = if br.bold[i][j] {
                    format!("<b>{c}</b>")
                } else {
                    c.clone()
                };
                format!("<td align='right'>&nbsp;{text}&nbsp;</td>")
            })
            .collect();
        rows += &format!(
            "<tr><td>{}</td>{cells}<td>{}</td></tr>",
            glyph(i, '⎡', '⎢', '⎣'),
            glyph(i, '⎤', '⎥', '⎦')
        );
    }
    let table = format!("<table cellspacing='0' cellpadding='0'>{rows}</table>");
    if br.power == 0 {
        return table;
    }
    format!(
        "<table cellspacing='0' cellpadding='0'><tr><td valign='middle'>10{}&nbsp;×</td><td>{table}</td></tr></table>",
        superscript(br.power)
    )
}

/// The parts as the Python's rich text.
pub fn html(parts: &[Part]) -> String {
    parts
        .iter()
        .map(|p| match p {
            Part::Para(text) => format!("<p>{text}</p>"),
            Part::Equation(pieces) => {
                let cells: String = pieces
                    .iter()
                    .map(|piece| match piece {
                        Piece::Bracket(br) => format!("<td valign='middle'>{}</td>", bracket_html(br)),
                        Piece::Words(w) => format!("<td valign='middle'>&nbsp;{w}&nbsp;</td>"),
                    })
                    .collect();
                format!("<table cellspacing='0' cellpadding='0'><tr>{cells}</tr></table>")
            }
        })
        .collect()
}
