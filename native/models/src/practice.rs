//! Practice problems, as `core/practice.py`: questions made afresh from random draws, answered from the same models
//! the pages draw.
//!
//! A `Problem` makes a `Question` from a `Draw`, so each attempt has new numbers; its answer is worked out from the
//! numbers as the question prints them (`rounded`, `number`). A question is a number, typed in its `unit` and right
//! within a relative `tolerance`; a choice among `choices`, each wrong one with its reason in `why`; or a *spec*,
//! whose `goal` takes the page's state `S` and says which `Requirement`s it meets. `check` marks an answer and names
//! the usual slip behind a wrong number.
//!
//! The draws: the Python draws from NumPy's generator, which isn't ported. `tests/golden.py` keeps the draws each
//! seed made (`Replay` draws them again), so the questions are checked against the Python's from the same draws;
//! the app draws from `Rng`, its own.
//!
//! Working on it: `tests/golden.rs` holds every problem to `tests/golden/<page>_problems.json`, texts exactly.

use std::f64::consts::{PI, SQRT_2};

pub const TOLERANCE: f64 = 0.02; // a number's relative tolerance, unless the question sets its own
const TAU: f64 = 2.0 * PI;
/// (factor, what it suggests) for a number that's out by a factor, either way.
pub const SLIPS: [(f64, &str); 4] = [
    (
        TAU,
        "a factor of 2π: rad/s where the question wants Hz, or the other way?",
    ),
    (
        1000.0,
        "a factor of 1000: check the unit's prefix (mm against m, g against kg).",
    ),
    (
        2.0,
        "a factor of 2: an amplitude against a peak to peak, or a missing 2 in 2ζ?",
    ),
    (
        SQRT_2,
        "a factor of √2: the half-power points are where |H| falls to 1/√2 of the peak.",
    ),
];
const SLIP_BAND: f64 = 0.03; // how close the ratio has to come to a slip's factor for the hint
pub const KEEP: f64 = 0.005; // how near a spec's given number has to stay to what it says (the boxes round)

/// Where a problem's numbers come from: an index below `n`, an order of `0..n`, or `k` different indices below `n`
/// (NumPy's `choice(a, k, replace=False)`).
pub trait Draw {
    fn below(&mut self, n: usize) -> usize;
    fn permutation(&mut self, n: usize) -> Vec<usize>;
    fn choose(&mut self, n: usize, k: usize) -> Vec<usize>;
    /// Uniform on [low, high) (`Generator.uniform`): by default from 53 bits, drawn 26 and 27 at a time (a `usize`
    /// is 32 bits in WebAssembly).
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let bits = ((self.below(1 << 26) as u64) << 27) | self.below(1 << 27) as u64;
        low + (high - low) * (bits as f64 / (1u64 << 53) as f64)
    }
}

/// One of `values`, at random (`practice.pick`).
pub fn pick(draw: &mut dyn Draw, values: &[f64]) -> f64 {
    values[draw.below(values.len())]
}

/// The app's generator: xoshiro256** seeded through splitmix64. Not NumPy's: `core/xoshiro.py` is it in Python, for
/// the draws both apps must make alike.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    /// Uniform on [0, 1), from the top 53 bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A standard normal draw (Box–Muller, one of the pair).
    pub fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (TAU * self.uniform()).cos()
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
}

impl Draw for Rng {
    /// Unbiased: a draw in the last, short stretch of the range is drawn again.
    fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "a draw from nothing");
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let x = self.next();
            if x < zone {
                return (x % n) as usize;
            }
        }
    }

    /// Fisher–Yates.
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.below(i + 1);
            order.swap(i, j);
        }
        order
    }

    /// The first `k` of a Fisher–Yates shuffle.
    fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "{k} different from {n}");
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.below(n - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }
}

/// One step of what was drawn, as `tests/golden.py` keeps it.
#[derive(Clone, Debug, PartialEq)]
pub enum Drawn {
    Below(usize, usize),
    Permutation(Vec<usize>),
    Choice(usize, Vec<usize>),
    Uniform(f64, f64, f64), // low, high, the value
}

/// The draws the Python made, drawn again in order: a problem drawing otherwise than it did fails.
pub struct Replay {
    pub draws: std::collections::VecDeque<Drawn>,
}

impl Draw for Replay {
    fn below(&mut self, n: usize) -> usize {
        match self.draws.pop_front() {
            Some(Drawn::Below(m, i)) if m == n => i,
            other => panic!("drew below {n}, the Python drew {other:?}"),
        }
    }

    fn permutation(&mut self, n: usize) -> Vec<usize> {
        match self.draws.pop_front() {
            Some(Drawn::Permutation(order)) if order.len() == n => order,
            other => panic!("drew an order of {n}, the Python drew {other:?}"),
        }
    }

    fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        match self.draws.pop_front() {
            Some(Drawn::Choice(m, picked)) if m == n && picked.len() == k => picked,
            other => panic!("drew {k} of {n}, the Python drew {other:?}"),
        }
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        match self.draws.pop_front() {
            Some(Drawn::Uniform(a, b, v)) if a == low && b == high => v,
            other => panic!("drew uniform on [{low}, {high}), the Python drew {other:?}"),
        }
    }
}

/// One condition of a spec: what's wanted, what the page has now, and whether that meets it (rich text). `given`: a
/// number the spec gives, to be left as it is (`kept`).
#[derive(Clone, Debug, PartialEq)]
pub struct Requirement {
    pub wanted: String,
    pub now: String,
    pub met: bool,
    pub given: bool,
}

/// A spec's goal: what the page's state `S` meets.
pub type Goal<S> = Box<dyn Fn(&S) -> Vec<Requirement>>;

/// One problem's question, its numbers filled in (`practice.Question`). `answer` is the number (in `unit`) or the
/// right choice's index (unused by a spec). `setup` is the page's state that shows the situation, offered only
/// once answered with `predict`; a spec's starts the tuning, and `design` meets it.
pub struct Question<S> {
    pub prompt: String,
    pub answer: f64,
    pub solution: String,
    pub unit: String,
    pub choices: Vec<String>,
    pub tolerance: f64,
    pub setup: Option<S>,
    pub predict: bool,
    pub goal: Option<Goal<S>>,
    pub design: Option<S>,
    pub why: Vec<String>,
}

impl<S> Question<S> {
    /// A number's question: `prompt`, its `answer` in `unit`, the working.
    pub fn number(prompt: String, answer: f64, solution: String, unit: &str) -> Self {
        Self {
            prompt,
            answer,
            solution,
            unit: unit.into(),
            choices: Vec::new(),
            tolerance: TOLERANCE,
            setup: None,
            predict: false,
            goal: None,
            design: None,
            why: Vec::new(),
        }
    }

    /// A choice's question: the right one's index, each choice with why it's wrong (the right one's "").
    pub fn choice(prompt: String, answer: usize, solution: String, choices: &[String], why: &[&str]) -> Self {
        assert!(why.is_empty() || why.len() == choices.len(), "a reason for each choice");
        Self {
            choices: choices.to_vec(),
            why: why.iter().map(|w| w.to_string()).collect(),
            ..Self::number(prompt, answer as f64, solution, "")
        }
    }

    /// A spec's question: the goal, where the tuning starts, and settings that meet it.
    pub fn spec(prompt: String, solution: String, setup: S, goal: Goal<S>, design: S) -> Self {
        Self {
            setup: Some(setup),
            goal: Some(goal),
            design: Some(design),
            ..Self::number(prompt, 0.0, solution, "")
        }
    }

    pub fn tolerance(self, tolerance: f64) -> Self {
        Self { tolerance, ..self }
    }

    pub fn setup(self, setup: S) -> Self {
        Self {
            setup: Some(setup),
            ..self
        }
    }

    /// A prediction: its setup held back until it's answered.
    pub fn predict(self, setup: S) -> Self {
        Self {
            setup: Some(setup),
            predict: true,
            ..self
        }
    }

    pub fn is_choice(&self) -> bool {
        !self.choices.is_empty()
    }

    pub fn is_spec(&self) -> bool {
        self.goal.is_some()
    }
}

/// A kind of question on a page: `make` gives a fresh one. `key` is stable (progress is kept by it); its title,
/// hint and figure are the Python's, in the page's exported data.
pub struct Problem<S> {
    pub key: &'static str,
    pub make: fn(&mut dyn Draw) -> Question<S>,
}

impl<S> Problem<S> {
    /// A fresh question; a choice's options are shuffled (`make` may list the right one anywhere).
    pub fn ask(&self, draw: &mut dyn Draw) -> Question<S> {
        let mut q = (self.make)(draw);
        if q.is_choice() {
            let order = draw.permutation(q.choices.len());
            q.answer = order
                .iter()
                .position(|&i| i as f64 == q.answer)
                .expect("the answer is a choice") as f64;
            q.choices = order.iter().map(|&i| q.choices[i].clone()).collect();
            if !q.why.is_empty() {
                q.why = order.iter().map(|&i| q.why[i].clone()).collect();
            }
        }
        q
    }
}

/// An answer to mark: the typed text for a number, the choice's index, the page's state for a spec.
pub enum Response<'a, S> {
    Text(&'a str),
    Choice(usize),
    State(&'a S),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub right: bool,
    pub message: String, // rich text
    pub details: String, // a spec's requirements, each met or not; why a wrong choice is wrong
}

impl Verdict {
    fn new(right: bool, message: impl Into<String>, details: impl Into<String>) -> Self {
        Self {
            right,
            message: message.into(),
            details: details.into(),
        }
    }
}

/// A typed number: a comma for the decimal point, a Unicode minus and ×10^ are taken too.
pub fn parse_number(text: &str) -> Option<f64> {
    let s = text.trim().replace('−', "-").replace(',', ".").replace(' ', "");
    let s = s.replace("×10^", "e").replace("x10^", "e").replace("*10^", "e");
    // Python's float() takes what Rust's parse does, and "infinity", "nan" and underscores between digits.
    let value: f64 = s.replace('_', "").parse().ok()?;
    value.is_finite().then_some(value)
}

pub fn is_close(value: f64, answer: f64, tolerance: f64) -> bool {
    (value - answer).abs() <= tolerance * answer.abs()
}

/// Mark `response` (`practice.check`).
pub fn check<S>(question: &Question<S>, response: Response<'_, S>) -> Verdict {
    match response {
        Response::State(state) => {
            let goal = question.goal.as_ref().expect("a spec's response is the page's state");
            let found = goal(state);
            let missed = found.iter().filter(|r| !r.met).count();
            let rows: String = found
                .iter()
                .map(|r| {
                    format!(
                        "<tr><td>{}&nbsp;</td><td>{}</td><td>&nbsp;&nbsp;now {}</td></tr>",
                        if r.met { '✓' } else { '✗' },
                        r.wanted,
                        r.now
                    )
                })
                .collect();
            let message = if missed == 0 {
                "It meets the spec.".to_string()
            } else {
                format!("Not yet: {missed} of {} not met.", found.len())
            };
            Verdict::new(missed == 0, message, format!("<table>{rows}</table>"))
        }
        Response::Choice(picked) => {
            if picked as f64 == question.answer {
                return Verdict::new(true, "Right.", "");
            }
            let why = question.why.get(picked).map_or("", String::as_str);
            Verdict::new(
                false,
                "Not that one.",
                if why.is_empty() {
                    String::new()
                } else {
                    format!("<p>{why}</p>")
                },
            )
        }
        Response::Text(text) => {
            let Some(value) = parse_number(text) else {
                return Verdict::new(false, "That isn't a number.", "");
            };
            let answer = question.answer;
            if is_close(value, answer, question.tolerance) {
                let said = format!("Right: {} {}", number(answer, 3), question.unit);
                return Verdict::new(true, format!("{}.", said.trim()), "");
            }
            let mut message = "Not quite.".to_string();
            if value != 0.0 && answer != 0.0 {
                let ratio = (value / answer).abs();
                let slip = SLIPS
                    .iter()
                    .find(|(f, _)| [*f, 1.0 / f].iter().any(|g| (ratio * g - 1.0).abs() < SLIP_BAND));
                if let Some((_, slip)) = slip {
                    message = format!("Not quite: you're out by {slip}");
                } else if value * answer < 0.0 && is_close(-value, answer, question.tolerance) {
                    message = "Not quite: check the sign.".into();
                }
            }
            Verdict::new(false, message, "")
        }
    }
}

fn with_unit(value: f64, unit: &str, digits: usize) -> String {
    format!("{} {unit}", number(value, digits)).trim().to_string()
}

/// `what` (now `value`) no more than `limit`, both in `unit`.
pub fn at_most(what: &str, value: f64, limit: f64, unit: &str) -> Requirement {
    Requirement {
        wanted: format!("{what} ≤ {}", with_unit(limit, unit, 3)),
        now: with_unit(value, unit, 3),
        met: value <= limit,
        given: false,
    }
}

pub fn at_least(what: &str, value: f64, limit: f64, unit: &str) -> Requirement {
    Requirement {
        wanted: format!("{what} ≥ {}", with_unit(limit, unit, 3)),
        now: with_unit(value, unit, 3),
        met: value >= limit,
        given: false,
    }
}

/// A number the spec gives, left as it is (within `KEEP`).
pub fn kept(what: &str, value: f64, given: f64, unit: &str) -> Requirement {
    Requirement {
        wanted: format!("{what} kept at {}", with_unit(given, unit, 4)),
        now: with_unit(value, unit, 4),
        met: is_close(value, given, KEEP),
        given: true,
    }
}

/// Python's `f"{value:g}"` for the values `number` and `rounded` leave alone: zero, infinite or NaN.
fn odd(value: f64) -> String {
    if value.is_nan() {
        "nan".into()
    } else if value.is_infinite() {
        if value > 0.0 { "inf" } else { "-inf" }.into()
    } else if value.is_sign_negative() {
        "-0".into()
    } else {
        "0".into()
    }
}

/// `value` to `digits` significant figures, as a question prints it (`practice.number`: trailing zeros kept, no
/// exponent between 10⁻³ and 10⁶).
pub fn number(value: f64, digits: usize) -> String {
    if value == 0.0 || !value.is_finite() {
        return odd(value);
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-3..6).contains(&exponent) {
        let decimals = (digits as i32 - 1 - exponent).max(0) as usize;
        return format!("{:.decimals$}", rounded(value, digits));
    }
    let mantissa = format!("{:.*}", digits - 1, value / 10f64.powf(f64::from(exponent)));
    format!("{mantissa}×10<sup>{exponent}</sup>")
}

/// `value` as `number` prints it, so an answer worked from the printed numbers matches what the reader has
/// (Python's `round(value, digits − 1 − ⌊log₁₀|value|⌋)`, correctly rounded, ties to even).
pub fn rounded(value: f64, digits: usize) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return value;
    }
    let places = digits as i32 - 1 - value.abs().log10().floor() as i32;
    let text = if places >= 0 {
        format!("{:.*}", places as usize, value)
    } else {
        format!("{:.*e}", digits - 1, value)
    };
    text.parse().expect("a number formatted")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_and_printing_as_the_python_does() {
        assert_eq!(rounded(1234.5, 3), 1230.0);
        assert_eq!(rounded(0.012345, 2), 0.012);
        assert_eq!(rounded(2.5, 1), 2.0); // ties to even, as Python's round
        assert_eq!(number(3.0, 3), "3.00");
        assert_eq!(number(1234567.0, 3), "1.23×10<sup>6</sup>");
        assert_eq!(number(0.0001234, 3), "1.23×10<sup>-4</sup>");
        assert_eq!(number(0.0, 3), "0");
        assert_eq!(parse_number(" 1,5 "), Some(1.5));
        assert_eq!(parse_number("−2×10^3"), Some(-2000.0));
        assert_eq!(parse_number("inf"), None);
    }

    #[test]
    fn the_generator_draws_every_index_and_order() {
        let mut rng = Rng::new(7);
        let mut seen = [0; 5];
        for _ in 0..500 {
            seen[rng.below(5)] += 1;
        }
        assert!(seen.iter().all(|&n| n > 60), "{seen:?}");
        let mut order = rng.permutation(6);
        order.sort_unstable();
        assert_eq!(order, (0..6).collect::<Vec<_>>());
    }
}
