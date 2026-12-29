//! The Practice window, as the Python app's (`gui/practice.py`): each page's practice problems, with new numbers
//! every time, in a window over the page.
//!
//! - Left: a filter, then the pages that have problems (in the course's order, numbered as the course is) and their
//!   problems, ticked once solved, each page with its count solved. Right: the question, a number typed in its
//!   unit or a choice, and Check (Enter in the box), Hint, Solution (once an answer is checked or the hint read),
//!   New numbers, Next unsolved (in the course's order) and Show on the page.
//! - A wrong number says if it's out by one of the usual slips; a wrong choice says why it's wrong. A prediction's
//!   setup is offered only once it's answered, and checking it runs it on the page: predict, then see. A spec is
//!   answered on the page: tune its controls, and Check reads them (`Page::practice_state`) and lists each
//!   requirement, met or not; once the solution shows, Show on the page loads a design that meets it.
//! - The hint's link opens the page's notes in the browser at its section (the notes the shell's Notes opens).
//! - Follow the page turns to the problems of each page the shell turns to.
//! - Review, beside each group's name, asks a round of that group's problems mixed together (`start_review`): up
//!   to `ROUND`, one page's after another's in turn, each with new numbers, no spec among them (a spec is tuned on
//!   its page). Next in review moves on; the round's end says how many were right first time, and counts the
//!   group reviewed (kept with the problems solved). Picking another problem, or Next unsolved, leaves the round.
//!
//! The questions are `native/models`' (`<page>_problems`, checked against the Python's); their titles, hints and
//! figures are in the page's exported data. A page's problems are found without building it (`problems`).
//!
//! The problems solved are kept between runs, in the shell's settings (`settings`). Not yet: a problem's
//! figure isn't drawn (the notes' figures aren't ported).
//!
//! Working on it: `tests/shell.rs` drives it through AccessKit: a number, a choice, a prediction run on the page,
//! a spec checked on the page and its design, the hint's link, Next unsolved and the filter.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasher, RandomState};

use eframe::egui::{self, Color32, RichText};
use serde_json::Value;
use vib_models::practice::{Question, Requirement, Response, Rng, Verdict, check};

use crate::data::{PageInfo, ThemeData};
use crate::look::color;
use crate::rich;

/// A question asked, whatever page's state it reads: what the window shows and marks.
pub trait Asked {
    fn prompt(&self) -> &str;
    fn solution(&self) -> &str;
    fn unit(&self) -> &str;
    fn choices(&self) -> &[String];
    /// The number, or the right choice's index.
    fn answer(&self) -> f64;
    fn predict(&self) -> bool;
    fn is_spec(&self) -> bool;
    /// The page's state that shows the question, and a spec's design: the page's state type.
    fn setup(&self) -> Option<&dyn Any>;
    fn design(&self) -> Option<&dyn Any>;
    fn check_text(&self, text: &str) -> Verdict;
    fn check_choice(&self, picked: usize) -> Verdict;
    /// A spec checked on the page's state, and its requirements; None if `state` isn't the page's type.
    fn check_state(&self, state: &dyn Any) -> Option<(Verdict, Vec<Requirement>)>;
}

impl<S: 'static> Asked for Question<S> {
    fn prompt(&self) -> &str {
        &self.prompt
    }

    fn solution(&self) -> &str {
        &self.solution
    }

    fn unit(&self) -> &str {
        &self.unit
    }

    fn choices(&self) -> &[String] {
        &self.choices
    }

    fn answer(&self) -> f64 {
        self.answer
    }

    fn predict(&self) -> bool {
        self.predict
    }

    fn is_spec(&self) -> bool {
        Question::is_spec(self)
    }

    fn setup(&self) -> Option<&dyn Any> {
        self.setup.as_ref().map(|s| s as &dyn Any)
    }

    fn design(&self) -> Option<&dyn Any> {
        self.design.as_ref().map(|s| s as &dyn Any)
    }

    fn check_text(&self, text: &str) -> Verdict {
        check(self, Response::Text(text))
    }

    fn check_choice(&self, picked: usize) -> Verdict {
        check(self, Response::Choice(picked))
    }

    fn check_state(&self, state: &dyn Any) -> Option<(Verdict, Vec<Requirement>)> {
        let state = state.downcast_ref::<S>()?;
        let goal = self.goal.as_ref()?;
        Some((check(self, Response::State(state)), goal(state)))
    }
}

/// A problem's names, from the page's exported data.
#[derive(Clone, Debug)]
pub struct ProblemInfo {
    pub key: String,
    pub title: String,
    pub hint: String,
    pub figure: String,
}

/// What asks a page's problem `key` with the draws from `seed`.
pub type AskFn = fn(&str, u64) -> Box<dyn Asked>;

/// A page's problems: their names and what asks them.
pub struct PageProblems {
    pub attr: String,
    pub title: String,
    pub group: String,
    pub number: usize, // its place in the course, from 1
    pub infos: Vec<ProblemInfo>,
    pub ask: AskFn,
}

fn infos(data: &str) -> Vec<ProblemInfo> {
    let data: Value = serde_json::from_str(data).expect("a page's exported data");
    let text = |p: &Value, k: &str| p[k].as_str().unwrap_or_default().to_string();
    data["problems"]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|p| ProblemInfo {
                    key: text(p, "key"),
                    title: text(p, "title"),
                    hint: text(p, "hint"),
                    figure: text(p, "figure"),
                })
                .collect()
        })
        .unwrap_or_default()
}

fn ask_sdof(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::sdof_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Single oscillator problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_stability(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::stability_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Rotor stability problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_pendulum(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::pendulum_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Pendulums problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_isolation(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::isolation_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Vibration isolation problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_forcing(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::forcing_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Forcing an oscillator problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_deriving(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::deriving_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Deriving the equations problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_state(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::state_space_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no State-space modes problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_sim(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::sim_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Simulation & modal analysis problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_frf(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::frf_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no FRF matrix problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_mounts(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::mounts_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Rigid body on mounts problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_coupling(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::coupling_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Modal coupling problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_cms(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::cms_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Substructuring problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_integration(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::integration_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Numerical integration problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_continuum(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::continuum_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Continuous systems problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_frame(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::frame_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Frame builder problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_signals(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::signals_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Signals & spectra problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_random(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::random_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Random vibration problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_gyroscope(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::gyroscope_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Gyroscope problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_jeffcott(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::jeffcott_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Jeffcott rotor problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_bearings(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::bearings_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Bearings problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_builder(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::rotor_builder_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Rotor builder problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_diagnostics(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::diagnostics_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Machinery diagnostics problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_modal_test(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::modal_test_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Virtual modal test problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_oma(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::oma_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Operational modal analysis problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_measurements(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::rotor_measurements_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Rotor measurements problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_updating(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::updating_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Model updating problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_planning(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::planning_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Test planning problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_variability(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::variability_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Variability problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_shock(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::shock_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Shock and earthquakes problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_quarter_car(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::quarter_car_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Quarter-car problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_fatigue(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::fatigue_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Fatigue problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_acoustics(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::acoustics_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Vibro-acoustics problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_duffing(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::duffing_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Duffing & Mathieu problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_fluid(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::fluid_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Fluid–structure problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_self(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::self_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Self-excited vibration problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_control(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::control_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Active control problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_torsional(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::torsional_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Torsional vibration problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_rigid(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::rigid_body_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no 3D rigid body problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

fn ask_bases(key: &str, seed: u64) -> Box<dyn Asked> {
    let problem = vib_models::bases_problems::PROBLEMS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no Coordinates & bases problem {key}"));
    Box::new(problem.ask(&mut Rng::new(seed)))
}

/// Page `attr`'s problems' names and what asks them, if it has any (the page isn't built).
pub fn problems(attr: &str) -> Option<(Vec<ProblemInfo>, AskFn)> {
    match attr {
        "sdof_page" => Some((infos(crate::sdof_page::DATA), ask_sdof as AskFn)),
        "pendulum_page" => Some((infos(crate::pendulum_page::DATA), ask_pendulum as AskFn)),
        "isolation_page" => Some((infos(crate::isolation_page::DATA), ask_isolation as AskFn)),
        "forcing_page" => Some((infos(crate::forcing_page::DATA), ask_forcing as AskFn)),
        "deriving_page" => Some((infos(crate::deriving_page::DATA), ask_deriving as AskFn)),
        "bases_page" => Some((infos(crate::bases_page::DATA), ask_bases as AskFn)),
        "state_page" => Some((infos(crate::state_page::DATA), ask_state as AskFn)),
        "rigid_body_page" => Some((infos(crate::rigid_body_page::DATA), ask_rigid as AskFn)),
        "sim_page" => Some((infos(crate::sim_page::DATA), ask_sim as AskFn)),
        "frf_page" => Some((infos(crate::frf_page::DATA), ask_frf as AskFn)),
        "mounts_page" => Some((infos(crate::mounts_page::DATA), ask_mounts as AskFn)),
        "coupling_page" => Some((infos(crate::coupling_page::DATA), ask_coupling as AskFn)),
        "cms_page" => Some((infos(crate::cms_page::DATA), ask_cms as AskFn)),
        "integration_page" => Some((infos(crate::integration_page::DATA), ask_integration as AskFn)),
        "continuum_page" => Some((infos(crate::continuum_page::DATA), ask_continuum as AskFn)),
        "frame_page" => Some((infos(crate::frame_page::DATA), ask_frame as AskFn)),
        "signals_page" => Some((infos(crate::signals_page::DATA), ask_signals as AskFn)),
        "random_page" => Some((infos(crate::random_page::DATA), ask_random as AskFn)),
        "gyroscope_page" => Some((infos(crate::gyroscope_page::DATA), ask_gyroscope as AskFn)),
        "torsional_page" => Some((infos(crate::torsional_page::DATA), ask_torsional as AskFn)),
        "rotor_page" => Some((infos(crate::jeffcott_page::DATA), ask_jeffcott as AskFn)),
        "stability_page" => Some((infos(crate::stability_page::DATA), ask_stability as AskFn)),
        "bearings_page" => Some((infos(crate::bearings_page::DATA), ask_bearings as AskFn)),
        "rotor_builder_page" => Some((infos(crate::builder_page::DATA), ask_builder as AskFn)),
        "diagnostics_page" => Some((infos(crate::diagnostics_page::DATA), ask_diagnostics as AskFn)),
        "test_page" => Some((infos(crate::test_page::DATA), ask_modal_test as AskFn)),
        "oma_page" => Some((infos(crate::oma_page::DATA), ask_oma as AskFn)),
        "rotor_measurements_page" => Some((infos(crate::measurements_page::DATA), ask_measurements as AskFn)),
        "updating_page" => Some((infos(crate::updating_page::DATA), ask_updating as AskFn)),
        "planning_page" => Some((infos(crate::planning_page::DATA), ask_planning as AskFn)),
        "variability_page" => Some((infos(crate::variability_page::DATA), ask_variability as AskFn)),
        "shock_page" => Some((infos(crate::shock_page::DATA), ask_shock as AskFn)),
        "quarter_car_page" => Some((infos(crate::quarter_car_page::DATA), ask_quarter_car as AskFn)),
        "fatigue_page" => Some((infos(crate::fatigue_page::DATA), ask_fatigue as AskFn)),
        "acoustics_page" => Some((infos(crate::acoustics_page::DATA), ask_acoustics as AskFn)),
        "duffing_page" => Some((infos(crate::duffing_page::DATA), ask_duffing as AskFn)),
        "fluid_page" => Some((infos(crate::fluid_page::DATA), ask_fluid as AskFn)),
        "self_excited_page" => Some((infos(crate::self_page::DATA), ask_self as AskFn)),
        "active_control_page" => Some((infos(crate::control_page::DATA), ask_control as AskFn)),
        _ => None,
    }
}

/// The most problems a review round asks.
pub const ROUND: usize = 6;

/// A review round under way: a group's problems, mixed.
struct Review {
    group: String,
    queue: Vec<(usize, usize)>, // (page, problem), in the order asked
    at: usize,
    right: usize, // right first time
    marked: bool, // the problem asked has had its first answer marked
}

/// What the window asks of the shell.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Show page `attr` set up as the question says (its design, for a spec whose solution shows).
    SetUp { attr: String, design: bool },
    /// Check the spec on page `attr`'s state (`check_spec`).
    CheckSpec { attr: String },
    /// Open page `attr`'s notes at `anchor`.
    OpenNotes { attr: String, anchor: String },
}

pub struct PracticeWindow {
    pub open: bool,
    pub follow: bool,
    filter: String,
    pages: Vec<PageProblems>,
    at: Option<(usize, usize)>, // (page, problem) asked
    asked: Option<Box<dyn Asked>>,
    pub seed: u64,
    typed: String,
    picked: Option<usize>,
    verdict: Option<Verdict>,
    requirements: Vec<Requirement>,
    note: String, // "Pick one first.", "Every problem is solved."
    hint: bool,
    solution: bool,
    checked: bool,  // an answer checked: Solution offered (or after the hint), not before
    answered: bool, // a choice answered, or the solution shown: a prediction's setup offered
    solved: BTreeSet<(String, String)>,
    seeds: RandomState,
    asked_count: u64,
    focus: bool, // the answer box takes the focus next frame
    review: Option<Review>,
    reviewed: BTreeMap<String, usize>, // each group's review rounds finished
}

impl PracticeWindow {
    /// The window over the course's pages `order` (with their groups' names, `groups`), closed.
    pub fn new(order: &[PageInfo], groups: &[String]) -> Self {
        let pages = order
            .iter()
            .zip(groups)
            .enumerate()
            .filter_map(|(i, (info, group))| {
                let (infos, ask) = problems(&info.attr)?;
                (!infos.is_empty()).then(|| PageProblems {
                    attr: info.attr.clone(),
                    title: info.title.replace("&&", "&"),
                    group: group.clone(),
                    number: i + 1,
                    infos,
                    ask,
                })
            })
            .collect();
        Self {
            open: false,
            follow: false,
            filter: String::new(),
            pages,
            at: None,
            asked: None,
            seed: 0,
            typed: String::new(),
            picked: None,
            verdict: None,
            requirements: Vec::new(),
            note: String::new(),
            hint: false,
            solution: false,
            checked: false,
            answered: false,
            solved: BTreeSet::new(),
            seeds: RandomState::new(),
            asked_count: 0,
            focus: false,
            review: None,
            reviewed: BTreeMap::new(),
        }
    }

    pub fn pages(&self) -> &[PageProblems] {
        &self.pages
    }

    /// The question asked, if one is.
    pub fn asked(&self) -> Option<&dyn Asked> {
        self.asked.as_deref()
    }

    /// The page and problem asked.
    pub fn at(&self) -> Option<(&str, &str)> {
        self.at
            .map(|(p, k)| (self.pages[p].attr.as_str(), self.pages[p].infos[k].key.as_str()))
    }

    pub fn is_solved(&self, attr: &str, key: &str) -> bool {
        self.solved.contains(&(attr.to_string(), key.to_string()))
    }

    fn find(&self, attr: &str, key: &str) -> Option<(usize, usize)> {
        let p = self.pages.iter().position(|p| p.attr == attr)?;
        let k = self.pages[p].infos.iter().position(|i| i.key == key)?;
        Some((p, k))
    }

    /// Ask page `attr`'s problem `key`, with the draws from `seed` (new ones if None).
    pub fn show_problem(&mut self, attr: &str, key: &str, seed: Option<u64>) {
        let Some((p, k)) = self.find(attr, key) else { return };
        self.asked_count += 1;
        self.seed = seed.unwrap_or_else(|| self.seeds.hash_one(self.asked_count));
        self.asked = Some((self.pages[p].ask)(key, self.seed));
        self.at = Some((p, k));
        self.typed.clear();
        self.picked = None;
        self.verdict = None;
        self.requirements.clear();
        self.note.clear();
        self.hint = false;
        self.solution = false;
        self.checked = false;
        self.answered = false;
        self.focus = true;
    }

    /// Turn to page `attr`'s problems (its first unsolved one), if it has any and isn't showing them.
    pub fn show_page(&mut self, attr: &str) {
        let Some(p) = self.pages.iter().position(|p| p.attr == attr) else {
            return;
        };
        if self.at.is_some_and(|(q, _)| q == p) {
            return;
        }
        let infos = &self.pages[p].infos;
        let first = infos
            .iter()
            .find(|i| !self.is_solved(attr, &i.key))
            .unwrap_or(&infos[0]);
        let key = first.key.clone();
        self.show_problem(attr, &key, None);
    }

    /// The shell turned to page `attr`: its problems, if following (not during a review: a prediction's setup
    /// turns the shell to its page).
    pub fn follow_page(&mut self, attr: &str) {
        if self.follow && self.review.is_none() {
            self.show_page(attr);
        }
    }

    /// Start a round of group `group`'s problems, mixed (`ROUND`, one page's after another's in turn, no spec),
    /// and ask its first.
    pub fn start_review(&mut self, group: &str) {
        self.asked_count += 1;
        let mut rng = Rng::new(self.seeds.hash_one(("review", self.asked_count)));
        let mut shuffle = |list: &mut Vec<usize>| {
            for i in (1..list.len()).rev() {
                let j = ((rng.uniform() * (i + 1) as f64) as usize).min(i);
                list.swap(i, j);
            }
        };
        let mut pages: Vec<usize> = (0..self.pages.len())
            .filter(|&p| self.pages[p].group == group)
            .collect();
        shuffle(&mut pages);
        let mut left: Vec<Vec<usize>> = pages
            .iter()
            .map(|&p| {
                let mut ks: Vec<usize> = (0..self.pages[p].infos.len()).collect();
                shuffle(&mut ks);
                ks
            })
            .collect();
        let mut queue = Vec::new();
        while queue.len() < ROUND && left.iter().any(|ks| !ks.is_empty()) {
            for (n, &p) in pages.iter().enumerate() {
                if queue.len() == ROUND {
                    break;
                }
                while let Some(k) = left[n].pop() {
                    let page = &self.pages[p];
                    if !(page.ask)(&page.infos[k].key, 0).is_spec() {
                        queue.push((p, k));
                        break;
                    }
                }
            }
        }
        if queue.is_empty() {
            return;
        }
        self.review = Some(Review {
            group: group.to_string(),
            queue,
            at: 0,
            right: 0,
            marked: false,
        });
        self.ask_in_review();
    }

    fn ask_in_review(&mut self) {
        let Some(r) = &self.review else { return };
        let (p, k) = r.queue[r.at];
        let (attr, key) = (self.pages[p].attr.clone(), self.pages[p].infos[k].key.clone());
        self.show_problem(&attr, &key, None);
    }

    /// The review round under way: its group, the problem asked (from 1) and how many it has.
    pub fn review(&self) -> Option<(&str, usize, usize)> {
        self.review
            .as_ref()
            .map(|r| (r.group.as_str(), r.at + 1, r.queue.len()))
    }

    /// The review round's problems, as (page, key), in the order it asks them.
    pub fn review_queue(&self) -> Vec<(&str, &str)> {
        self.review.as_ref().map_or_else(Vec::new, |r| {
            r.queue
                .iter()
                .map(|&(p, k)| (self.pages[p].attr.as_str(), self.pages[p].infos[k].key.as_str()))
                .collect()
        })
    }

    /// The review round's next problem; after its last, the round is done and the group counted reviewed.
    pub fn next_in_review(&mut self) {
        let Some(r) = self.review.as_mut() else { return };
        r.at += 1;
        r.marked = false;
        if r.at < r.queue.len() {
            self.ask_in_review();
            return;
        }
        let r = self.review.take().expect("under way");
        *self.reviewed.entry(r.group.clone()).or_default() += 1;
        self.at = None;
        self.asked = None;
        self.note = format!(
            "Review of {} done: {} of {} right first time.",
            r.group,
            r.right,
            r.queue.len()
        );
    }

    /// Each group's review rounds finished, in this run or an earlier one.
    pub fn reviewed(&self) -> &BTreeMap<String, usize> {
        &self.reviewed
    }

    /// Group `group`'s review rounds finished in an earlier run.
    pub fn mark_reviewed(&mut self, group: &str, rounds: usize) {
        self.reviewed.insert(group.to_string(), rounds);
    }

    /// The first problem after this one (round to the start) not yet solved.
    pub fn next_unsolved(&mut self) {
        self.review = None;
        let all: Vec<(String, String)> = self
            .pages
            .iter()
            .flat_map(|p| p.infos.iter().map(|i| (p.attr.clone(), i.key.clone())))
            .collect();
        let at = self
            .at()
            .and_then(|(a, k)| all.iter().position(|(pa, pk)| pa == a && pk == k))
            .map_or(0, |i| i + 1);
        let next = all[at..]
            .iter()
            .chain(&all[..at])
            .find(|(a, k)| !self.is_solved(a, k))
            .cloned();
        match next {
            Some((a, k)) => self.show_problem(&a, &k, None),
            None => self.note = "Every problem is solved.".into(),
        }
    }

    /// Every problem solved, as (page, key).
    pub fn solved(&self) -> &BTreeSet<(String, String)> {
        &self.solved
    }

    /// Problem `key` of page `attr` solved elsewhere (a challenge met on the page, or in an earlier run).
    pub fn mark_solved(&mut self, attr: &str, key: &str) {
        self.solved.insert((attr.to_string(), key.to_string()));
    }

    fn solve(&mut self) {
        if let Some((a, k)) = self.at().map(|(a, k)| (a.to_string(), k.to_string())) {
            self.solved.insert((a, k));
        }
    }

    /// Mark the answer typed or picked; a spec asks the shell for the page's state (`check_spec`).
    pub fn check(&mut self) -> Vec<Action> {
        let (Some(q), Some((p, _))) = (self.asked.as_ref(), self.at) else {
            return Vec::new();
        };
        let attr = self.pages[p].attr.clone();
        if q.is_spec() {
            return vec![Action::CheckSpec { attr }];
        }
        let mut out = Vec::new();
        let choice = !q.choices().is_empty();
        let verdict = if choice {
            let Some(picked) = self.picked else {
                self.note = "Pick one first.".into();
                return out;
            };
            if q.predict() && q.setup().is_some() {
                out.push(Action::SetUp { attr, design: false }); // predicted: now it runs
            }
            q.check_choice(picked)
        } else {
            q.check_text(&self.typed)
        };
        self.mark(verdict);
        if choice {
            self.answered = true; // a choice, right or wrong, is answered: the working follows
            self.solution = true;
        }
        out
    }

    /// A verdict shown; right before the solution was, the problem is solved.
    fn mark(&mut self, verdict: Verdict) {
        self.note.clear();
        self.checked = true;
        if let Some(r) = self.review.as_mut().filter(|r| !r.marked) {
            r.marked = true;
            r.right += usize::from(verdict.right && !self.solution);
        }
        if verdict.right && !self.solution {
            self.solve();
        }
        self.verdict = Some(verdict);
    }

    /// The spec checked on the page's `state` (None: the page has none).
    pub fn check_spec(&mut self, state: Option<&dyn Any>) {
        let Some(q) = self.asked.as_ref() else { return };
        let Some((verdict, requirements)) = state.and_then(|s| q.check_state(s)) else {
            self.note = "This page can't be checked yet.".into();
            return;
        };
        self.requirements = requirements;
        self.mark(Verdict {
            details: String::new(),
            ..verdict
        });
    }

    /// Whether Show on the page loads a spec's design (once its solution shows).
    fn shows_design(&self) -> bool {
        self.solution && self.asked.as_ref().is_some_and(|q| q.design().is_some())
    }

    /// The state Show on the page loads: the setup, or a spec's design.
    pub fn setup(&self, design: bool) -> Option<&dyn Any> {
        let q = self.asked.as_ref()?;
        if design { q.design() } else { q.setup() }
    }

    /// The window, if it's open: what it asks of the shell.
    pub fn ui(&mut self, ctx: &egui::Context, theme: &ThemeData) -> Vec<Action> {
        let mut out = Vec::new();
        let mut open = self.open;
        egui::Window::new("Practice")
            .open(&mut open)
            .default_size([860.0, 520.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.checkbox(&mut self.follow, "Follow the page")
                    .on_hover_text("Turn to the problems of each page the main window turns to.");
                ui.separator();
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(250.0);
                        self.list(ui);
                    });
                    ui.separator();
                    ui.vertical(|ui| out.extend(self.question(ui, theme)));
                });
            });
        self.open = open;
        out
    }

    fn list(&mut self, ui: &mut egui::Ui) {
        let label = ui.label("Filter");
        ui.add(
            egui::TextEdit::singleline(&mut self.filter)
                .hint_text("a page or a problem")
                .desired_width(f32::INFINITY),
        )
        .labelled_by(label.id);
        let words: Vec<String> = self
            .filter
            .to_lowercase()
            .split_whitespace()
            .map(String::from)
            .collect();
        let matches = |name: &str| words.iter().all(|w| name.to_lowercase().contains(w));
        let mut chosen = None;
        let mut review = None;
        egui::ScrollArea::vertical()
            .id_salt("practice list")
            .max_height(420.0)
            .show(ui, |ui| {
                let mut group = "";
                for (p, page) in self.pages.iter().enumerate() {
                    let whole = matches(&page.title);
                    let shown: Vec<usize> = (0..page.infos.len())
                        .filter(|&k| whole || matches(&page.infos[k].title))
                        .collect();
                    if shown.is_empty() {
                        continue;
                    }
                    if page.group != group {
                        group = &page.group;
                        ui.horizontal(|ui| {
                            crate::controls::heading(ui, group);
                            let r = ui
                                .small_button("Review")
                                .on_hover_text("A round of this group's problems mixed together, with new numbers.");
                            let (enabled, name) = (r.enabled(), format!("Review: {group}"));
                            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, &name));
                            if r.clicked() {
                                review = Some(group.to_string());
                            }
                            if let Some(n) = self.reviewed.get(group) {
                                ui.weak(format!("reviewed {n}×"));
                            }
                        });
                    }
                    let done = page.infos.iter().filter(|i| self.is_solved(&page.attr, &i.key)).count();
                    ui.label(format!(
                        "{}. {}  ({done}/{})",
                        page.number,
                        page.title,
                        page.infos.len()
                    ));
                    ui.indent(("practice page", p), |ui| {
                        for k in shown {
                            let info = &page.infos[k];
                            let solved = self.is_solved(&page.attr, &info.key);
                            let text = format!("{}{}", if solved { "✓ " } else { "" }, info.title);
                            if ui.selectable_label(self.at == Some((p, k)), text).clicked() {
                                chosen = Some((page.attr.clone(), info.key.clone()));
                            }
                        }
                    });
                }
            });
        if let Some((a, k)) = chosen {
            self.review = None;
            self.show_problem(&a, &k, None);
        }
        if let Some(group) = review {
            self.start_review(&group);
        }
    }

    fn question(&mut self, ui: &mut egui::Ui, theme: &ThemeData) -> Vec<Action> {
        let mut out = Vec::new();
        let Some((p, k)) = self.at else {
            ui.heading("Practice");
            rich::label(
                ui,
                "Pick a problem on the left. Each asks with new numbers every time; New numbers asks again.",
                false,
            );
            if !self.note.is_empty() {
                ui.label(RichText::new(&self.note).italics());
            }
            if ui.button("Next unsolved").clicked() {
                self.next_unsolved();
            }
            return out;
        };
        let (attr, key) = (self.pages[p].attr.clone(), self.pages[p].infos[k].key.clone());
        let (title, hint) = (
            self.pages[p].infos[k].title.clone(),
            self.pages[p].infos[k].hint.clone(),
        );
        let shows_design = self.shows_design();
        let q = self.asked.as_deref().expect("asked with its place");
        let tint = |role: &str| theme.role(role).and_then(color).unwrap_or(Color32::GRAY);
        let mut click = None;
        egui::ScrollArea::vertical()
            .id_salt("practice question")
            .max_height(330.0)
            .show(ui, |ui| {
                if let Some((group, n, of)) = self.review() {
                    ui.weak(format!("Review: {group}, {n} of {of}"));
                }
                ui.heading(&title);
                rich::label(ui, q.prompt(), false);
                if q.predict() {
                    rich::label(
                        ui,
                        "<i>Predict it first: once you've answered, the page shows it.</i>",
                        true,
                    );
                }
                if q.is_spec() {
                    rich::label(
                        ui,
                        "<i>Start from <b>Show on the page</b>, tune the page's controls until it meets the spec, then \
                     <b>Check</b>: it reads the page as it stands.</i>",
                        true,
                    );
                }
                if !self.note.is_empty() {
                    ui.label(RichText::new(&self.note).italics());
                }
                if let Some(v) = &self.verdict {
                    let role = if v.right { "good" } else { "poor" };
                    ui.label(RichText::new(rich::plain(&v.message)).strong().color(tint(role)));
                    if !v.details.is_empty() {
                        rich::label(ui, &v.details, false);
                    }
                }
                if !self.requirements.is_empty() {
                    egui::Grid::new("requirements").striped(true).show(ui, |ui| {
                        for r in &self.requirements {
                            let (mark, role) = if r.met { ("✓", "good") } else { ("✗", "poor") };
                            ui.label(RichText::new(mark).color(tint(role)));
                            rich::label(ui, &r.wanted, false);
                            rich::label(ui, &format!("now {}", r.now), true);
                            ui.end_row();
                        }
                    });
                }
                if self.hint {
                    rich::label(ui, &format!("<i>Hint:</i> {hint}"), false);
                    if let Some((page, anchor)) = link(&hint)
                        && ui.button("Read it in the notes").clicked()
                    {
                        out.push(Action::OpenNotes { attr: page, anchor });
                    }
                }
                if self.solution {
                    rich::label(ui, &format!("<i>Solution:</i> {}", q.solution()), false);
                }
            });
        ui.separator();
        if !q.is_spec() {
            if q.choices().is_empty() {
                ui.horizontal(|ui| {
                    let label = ui.label("Your answer");
                    let r = ui
                        .add(egui::TextEdit::singleline(&mut self.typed).desired_width(140.0))
                        .labelled_by(label.id);
                    if self.focus {
                        // until it has it: a window's first frame only sizes it, and takes no focus
                        if r.has_focus() {
                            self.focus = false;
                        } else {
                            r.request_focus();
                        }
                    }
                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        click = Some(Click::Check);
                    }
                    ui.label(q.unit());
                });
            } else {
                for (i, choice) in q.choices().iter().enumerate() {
                    if ui.radio(self.picked == Some(i), rich::plain(choice)).clicked() {
                        self.picked = Some(i);
                    }
                }
            }
        }
        let offered = self.checked || self.hint || self.solution;
        let can_set_up = q.setup().is_some() && (!q.predict() || self.answered);
        let solution_tip = "The working and the answer, once you've checked an answer or seen the hint.";
        ui.horizontal_wrapped(|ui| {
            if ui.button("Check").on_hover_text("Mark your answer (Enter).").clicked() {
                click = Some(Click::Check);
            }
            if ui
                .button("Hint")
                .on_hover_text("Where the page's notes explain it (Read it in the notes opens them).")
                .clicked()
            {
                click = Some(Click::Hint);
            }
            if ui
                .add_enabled(offered, egui::Button::new("Solution"))
                .on_hover_text(solution_tip)
                .on_disabled_hover_text(solution_tip)
                .clicked()
            {
                click = Some(Click::Solution);
            }
            if ui
                .button("New numbers")
                .on_hover_text("The same problem with new numbers.")
                .clicked()
            {
                click = Some(Click::New);
            }
            if let Some((_, n, of)) = self.review() {
                let label = if n < of { "Next in review" } else { "Finish the review" };
                if ui.button(label).on_hover_text("The round's next problem.").clicked() {
                    click = Some(Click::NextInReview);
                }
            } else if ui
                .button("Next unsolved")
                .on_hover_text("The next problem you haven't solved yet, in the course's order.")
                .clicked()
            {
                click = Some(Click::Next);
            }
            let label = if shows_design {
                "Show a design on the page"
            } else {
                "Show on the page"
            };
            if ui
                .add_enabled(can_set_up, egui::Button::new(label))
                .on_hover_text("Set the page up as the question describes, to see it for yourself.")
                .clicked()
            {
                click = Some(Click::SetUp);
            }
        });
        match click {
            Some(Click::Check) => out.extend(self.check()),
            Some(Click::Hint) => self.hint = true,
            Some(Click::Solution) => {
                self.solution = true;
                self.answered = true;
            }
            Some(Click::New) => self.show_problem(&attr, &key, None),
            Some(Click::Next) => self.next_unsolved(),
            Some(Click::NextInReview) => self.next_in_review(),
            Some(Click::SetUp) => out.push(Action::SetUp {
                attr,
                design: shows_design,
            }),
            None => {}
        }
        out
    }
}

/// A button pressed under the question, acted on once it's drawn.
enum Click {
    Check,
    Hint,
    Solution,
    New,
    Next,
    NextInReview,
    SetUp,
}

/// The first `page:<attr>#<anchor>` link in rich text.
pub fn link(text: &str) -> Option<(String, String)> {
    let start = text.find("href=\"page:")? + "href=\"page:".len();
    let end = start + text[start..].find('"')?;
    let (attr, anchor) = text[start..end].split_once('#').unwrap_or((&text[start..end], ""));
    Some((attr.to_string(), anchor.to_string()))
}
