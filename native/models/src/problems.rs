//! Every page's practice problems by the page's attribute, asked without its state (`Asked`): what the notes'
//! Check yourself shows (`native/notes`). The Practice window asks them with their state (`vib-app`'s
//! `practice.rs`).
//!
//! Working on it: a page with problems gets its line in `by_page!`; `tests/problems_by_page.rs` asks every one.

use crate::practice::{Problem, Question, Rng};

/// A question asked, its page's state set aside: a number to type in its unit, or a choice with why each wrong one
/// is wrong; a spec (answered on the page's controls) says so.
#[derive(Clone, Debug)]
pub struct Asked {
    pub prompt: String,
    pub solution: String,
    pub unit: String,
    pub choices: Vec<String>,
    pub why: Vec<String>,
    pub answer: f64,
    pub tolerance: f64,
    pub spec: bool,
}

impl<S> From<Question<S>> for Asked {
    fn from(q: Question<S>) -> Self {
        let spec = q.is_spec();
        Self {
            prompt: q.prompt,
            solution: q.solution,
            unit: q.unit,
            choices: q.choices,
            why: q.why,
            answer: q.answer,
            tolerance: q.tolerance,
            spec,
        }
    }
}

fn asked<S>(problems: &[Problem<S>], key: &str, seed: u64) -> Option<Asked> {
    problems
        .iter()
        .find(|p| p.key == key)
        .map(|p| p.ask(&mut Rng::new(seed)).into())
}

fn keys<S>(problems: &[Problem<S>]) -> Vec<&'static str> {
    problems.iter().map(|p| p.key).collect()
}

macro_rules! by_page {
    ($($attr:literal => $module:ident,)*) => {
        /// Page `attr`'s problem `key`, asked with the draws from `seed`; None if the page has no such problem.
        pub fn ask(attr: &str, key: &str, seed: u64) -> Option<Asked> {
            match attr {
                $($attr => asked(&crate::$module::PROBLEMS, key, seed),)*
                _ => None,
            }
        }

        /// Page `attr`'s problems' keys, in their order (none for a page without problems).
        pub fn problem_keys(attr: &str) -> Vec<&'static str> {
            match attr {
                $($attr => keys(&crate::$module::PROBLEMS),)*
                _ => Vec::new(),
            }
        }

        /// Every page with problems.
        pub const PAGES: &[&str] = &[$($attr),*];
    };
}

by_page! {
    "sdof_page" => sdof_problems,
    "pendulum_page" => pendulum_problems,
    "isolation_page" => isolation_problems,
    "forcing_page" => forcing_problems,
    "deriving_page" => deriving_problems,
    "bases_page" => bases_problems,
    "state_page" => state_space_problems,
    "rigid_body_page" => rigid_body_problems,
    "sim_page" => sim_problems,
    "frf_page" => frf_problems,
    "mounts_page" => mounts_problems,
    "coupling_page" => coupling_problems,
    "cms_page" => cms_problems,
    "integration_page" => integration_problems,
    "continuum_page" => continuum_problems,
    "frame_page" => frame_problems,
    "signals_page" => signals_problems,
    "random_page" => random_problems,
    "gyroscope_page" => gyroscope_problems,
    "torsional_page" => torsional_problems,
    "rotor_page" => jeffcott_problems,
    "stability_page" => stability_problems,
    "bearings_page" => bearings_problems,
    "rotor_builder_page" => rotor_builder_problems,
    "diagnostics_page" => diagnostics_problems,
    "test_page" => modal_test_problems,
    "oma_page" => oma_problems,
    "rotor_measurements_page" => rotor_measurements_problems,
    "updating_page" => updating_problems,
    "planning_page" => planning_problems,
    "variability_page" => variability_problems,
    "shock_page" => shock_problems,
    "quarter_car_page" => quarter_car_problems,
    "fatigue_page" => fatigue_problems,
    "acoustics_page" => acoustics_problems,
    "duffing_page" => duffing_problems,
    "fluid_page" => fluid_problems,
    "self_excited_page" => self_problems,
    "active_control_page" => control_problems,
}
