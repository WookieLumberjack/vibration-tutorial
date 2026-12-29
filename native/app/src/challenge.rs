//! A page's spec problems as challenges on the page itself, checked live while the reader tunes its controls, as
//! the Python app's `gui/challenge.py`'s `ChallengeBox` is.
//!
//! A spec asks for settings that meet some requirements: an isolation at a speed, a ride within a travel. The
//! Practice window asks them too, but there the reader checks by pressing Check. The box, under a page's Things to
//! try, lists the page's specs:
//!
//! - picking one makes its question (new numbers each time; New numbers again), shows it, and sets the page up where
//!   the tuning starts (its setup, which the page loads as a trial);
//! - while one is picked, the page's settings are checked whenever they change, and it lists each requirement, met
//!   (✓) or not (✗), with what the page has now (a number the spec gives only once it's been moved: the rest are
//!   counted);
//! - once every one is met it says so and counts the problem solved, as the Practice window does (`take_solved`,
//!   which the shell passes on).
//!
//! Defaults puts the box back at its prompt (`clear`).

use std::hash::{BuildHasher, RandomState};

use eframe::egui;
use vib_models::practice::{Problem, Question, Requirement, Rng};

use crate::rich;

pub const PROMPT: &str = "Pick a challenge…";
const TIP: &str = "<p>A spec to meet by tuning the page's controls: pick one and the page sets up where to start; \
each requirement is ticked as you meet it.</p>";

/// A spec's title without its "Spec: " (the box says what they are), its first letter capitalized (`title`).
pub fn title(name: &str) -> String {
    let name = name.strip_prefix("Spec: ").unwrap_or(name);
    let mut c = name.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

pub struct ChallengeBox<S: 'static> {
    /// The specs among the page's problems, in their order, each with its title.
    pub problems: Vec<(&'static Problem<S>, String)>,
    pub picked: Option<usize>,
    pub question: Option<Question<S>>,
    pub met: bool,
    /// The next pick's numbers (tests), or new ones.
    pub seed: Option<u64>,
    last: Option<S>,
    found: Vec<Requirement>,
    seeds: RandomState,
    asked: u64,
    solved: Option<String>,
}

impl<S: Clone + PartialEq + 'static> ChallengeBox<S> {
    /// The box for a page's `problems`, their titles from its exported data (`data`).
    pub fn new(problems: &'static [Problem<S>], data: &str) -> Self {
        let data: serde_json::Value = serde_json::from_str(data).expect("a page's exported data");
        let titles = data["problems"].as_array().cloned().unwrap_or_default();
        let title_of = |key: &str| {
            titles
                .iter()
                .find(|p| p["key"].as_str() == Some(key))
                .and_then(|p| p["title"].as_str())
                .map(title)
                .unwrap_or_else(|| key.to_string())
        };
        Self {
            problems: problems
                .iter()
                .filter(|p| p.ask(&mut Rng::new(0)).is_spec())
                .map(|p| (p, title_of(p.key)))
                .collect(),
            picked: None,
            question: None,
            met: false,
            seed: None,
            last: None,
            found: Vec::new(),
            seeds: RandomState::new(),
            asked: 0,
            solved: None,
        }
    }

    /// Pick the challenge `key`, as the reader would; `seed` fixes its numbers (tests). The page loads what it
    /// returns: the spec's setup.
    pub fn pick(&mut self, key: &str, seed: Option<u64>) -> Option<S> {
        let i = self.problems.iter().position(|(p, _)| p.key == key)?;
        self.seed = seed;
        self.ask(i)
    }

    /// Back to the prompt, checking nothing (the page put back as it opened).
    pub fn clear(&mut self) {
        self.picked = None;
        self.question = None;
        self.found.clear();
        self.last = None;
        self.met = false;
    }

    /// A problem newly solved here, once: its key, for the shell to count.
    pub fn take_solved(&mut self) -> Option<String> {
        self.solved.take()
    }

    fn ask(&mut self, i: usize) -> Option<S> {
        let seed = self.seed.take().unwrap_or_else(|| {
            self.asked += 1;
            self.seeds.hash_one(self.asked)
        });
        let q = self.problems[i].0.ask(&mut Rng::new(seed));
        let setup = q.setup.clone();
        self.picked = Some(i);
        self.question = Some(q);
        self.met = false;
        self.last = None;
        setup
    }

    /// The setup again, where the tuning starts.
    fn start_over(&mut self) -> Option<S> {
        self.last = None;
        self.question.as_ref().and_then(|q| q.setup.clone())
    }

    /// Check the page's `state` against the spec, if it's changed.
    pub fn check(&mut self, state: &S) {
        let (Some(q), Some(i)) = (&self.question, self.picked) else {
            return;
        };
        if self.last.as_ref() == Some(state) {
            return;
        }
        self.last = Some(state.clone());
        let goal = q.goal.as_ref().expect("only specs are challenges");
        self.found = goal(state);
        if self.found.iter().all(|r| r.met) && !self.met {
            self.met = true;
            self.solved = Some(self.problems[i].0.key.to_string());
        }
    }

    /// The status under the prompt (rich text, as the Python's).
    pub fn status(&self) -> String {
        let n = self.found.len();
        let missed = self.found.iter().filter(|r| !r.met).count();
        let head = if missed == 0 {
            "<b>✓ It meets the spec.</b> Solved.".to_string()
        } else {
            format!("<b>Not yet: {missed} of {n} not met.</b>")
        };
        let rows: String = self
            .found
            .iter()
            .filter(|r| !(r.given && r.met)) // a number the spec gives is listed only once it's been moved
            .map(|r| format!("<p>{} {} (now {})</p>", if r.met { "✓" } else { "✗" }, r.wanted, r.now))
            .collect();
        let kept = self.found.iter().filter(|r| r.given && r.met).count();
        let tail = match kept {
            0 => String::new(),
            1 => "<p><i>1 given number kept as it is.</i></p>".into(),
            k => format!("<p><i>{k} given numbers kept as they are.</i></p>"),
        };
        format!("<p>{head}</p>{rows}{tail}")
    }

    /// The box under the Things to try, checking `state`; what the page should load (a challenge's setup).
    pub fn ui(&mut self, ui: &mut egui::Ui, state: &S) -> Option<S> {
        if self.problems.is_empty() {
            return None;
        }
        let mut load = None;
        crate::controls::heading(ui, "Challenge");
        let shown = self.picked.map_or(PROMPT.to_string(), |i| self.problems[i].1.clone());
        let mut picked = self.picked;
        let r = egui::ComboBox::from_id_salt("challenge")
            .selected_text(shown)
            .width(ui.available_width() - 8.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut picked, None, PROMPT);
                for (i, (_, name)) in self.problems.iter().enumerate() {
                    ui.selectable_value(&mut picked, Some(i), name);
                }
            })
            .response;
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Challenge"));
        rich::tip(r, TIP);
        if picked != self.picked {
            match picked {
                Some(i) => load = self.ask(i),
                None => self.clear(),
            }
        }
        if let Some(q) = &self.question {
            rich::label(ui, &q.prompt, false);
            if load.is_none() {
                self.check(state);
                rich::label(ui, &self.status(), true);
            }
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Start over")
                    .on_hover_text("Set the page up where this challenge starts again.")
                    .clicked()
                {
                    load = self.start_over();
                }
                if ui
                    .button("New numbers")
                    .on_hover_text("The same challenge with new numbers.")
                    .clicked()
                    && let Some(i) = self.picked
                {
                    load = self.ask(i);
                }
            });
        }
        load
    }
}
