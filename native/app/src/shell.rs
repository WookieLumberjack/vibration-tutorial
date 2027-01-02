//! The app shell: the course's pages in order down the left, in their groups; the run bar across the top (Pages,
//! Previous, n / N and Next, the page's name in bold with the list folded; Start/Pause, Reset and Defaults; the theme;
//! the keys; the notes; Practice); the page in the middle.
//!
//! - Practice (Ctrl+F2) opens the Practice window (`practice`) over the page: each page's problems, new numbers
//!   each time; it shows a page set up as a question says, and checks a spec on it.
//! - Defaults (Ctrl+R) puts the page showing back as it opened (`Page::defaults`), as the Python app's does.
//! - Pages folds the course list away, giving the page its width (230 px, much of a 1280 px screen); folded, the
//!   run bar names the group and the page showing.
//! - Once every page of a group is done, a strip puts up the group's recap (`group_recap`, once a group, kept in
//!   the settings) with Review: a round of the group's problems mixed together in Practice (`practice`); a done
//!   group's *Recap* in the course list puts it up again, and the notes' contents fold each group's. Once every
//!   page is done, another (`course_end`, once) points to the closing note in the last page's notes.
//! - A group's header shows its progress (`group_label`): "n/N" pages done once one is, a ✓ once all are; a
//!   page is done when every goal is met (`page_done`), and the run bar's group name carries the same.
//! - Pages are made the first time they're shown and kept after (a page once built stays built, as in the Python
//!   app): a page keeps its run, and whether it's running, while another shows. Only the page showing steps.
//! - The keys are the Python app's (`links.KEYS`): Space starts or pauses the page's motion, Ctrl+PgDown/PgUp the
//!   next or previous page, Ctrl+Shift+PgDown/PgUp the next or previous group (at the page it last showed),
//!   Ctrl+1 … Ctrl+9 a group, F1 the page's notes.
//! - The notes stay HTML (#689 item 14): `vib-notes` (`native/notes`) writes them, `<attr>.html` a page, and Notes
//!   opens the page's in the browser. The running app serves them (`serve_notes`, `notes_server`: on the loopback
//!   address, behind a random token), so a goal's *Try it* and *Practice it* in the notes come back to the app
//!   (`follow`: the page shown, its trial set up or its problem in Practice); unserved (a test, or the server
//!   failing to start), they open as files (`notes_link`: a percent-encoded URL, a section reached through a
//!   redirect page) and those links stay hidden. Without the notes, Notes says how to export them.
//! - A page's first show (ever) puts up a strip over it (`first_visit`): what it builds on, its first goal with
//!   Try it, F1 for the notes; it goes when closed, or when the reader moves on.
//! - F5 presents (`present`): the pages' side panes folded away level by level, the course list with them, and
//!   *Show panes* in the run bar; Size (`size_box`) is egui's zoom factor, which Ctrl+= / − / 0 step too, kept in
//!   the settings.
//! - P (`pluck_key`) pulls the page's body out while it's down and lets go when it comes up, as the body's drag
//!   grip does (`Page::can_pluck`); on a page with nothing to pluck it says what moves it. A page at rest ends the
//!   run bar on a muted note of how to set it going (`run_bar_note`).
//! - A page whose goals are all met (each one's trial tried and its problem solved) is ticked in the course list.
//! - A path (`links.PATHS`, picked over the course list, #950 B8 C-2) is a shorter way through: Previous and Next
//!   (and Ctrl+PgUp/PgDown) step along its pages, n / N counts them, the course list mutes the pages off it, and a
//!   group's progress and its recap count only the path's pages in it: a group the path holds in part recaps a line
//!   on each of its pages on the path and names the rest, and its Review asks only their problems (#1073 CRS1-2). Once every page of the path is done, a strip
//!   says so (`path_end`, once a path) with a Review of the path's problems. *Whole course* is no path.
//! - The theme, the pages seen, the trials tried and the problems solved are kept between runs (`settings`, `with_settings`): saved
//!   when one changes, not every frame.
//! - Under `--timings` (`main.rs`), a `timing::Scenarios` drives the pages, and every frame's step, measure, draw
//!   and paint go to its frame log.
//!
//! Working on it: every control needs a name a screen reader can read (`tests/shell.rs` checks through AccessKit).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{self, Key, Modifiers};

use vib_models::chain::ChainSystem;
use vib_models::rotor_builder::Rotor;
use vib_models::rotor_builder_trials as builder_trials;

use crate::data::{self, CoursePath, Group, Key as KeyInfo, PageInfo, ThemeData};
use crate::look;
use crate::notes_link;
use crate::notes_server::{Go, NotesServer};
use crate::page::{self, Page};
use crate::plots;
use crate::practice::{Action, PracticeWindow};
use crate::present;
use crate::settings::{Place, Saved, Settings};
use crate::timing::{self, Ask, Scenario, Scenarios};

/// Defaults' tooltip, the Python app's (`main_window.DEFAULTS_TIP`).
const DEFAULTS_TIP: &str = "Put this page's controls back as they were when it opened (Ctrl+R): its motion at rest, \
                            waiting for Start. A page that shows the chain puts back the chain it opened with too, on \
                            every page.";

/// The app's version, the release's (native/Cargo.toml's workspace version, pyproject.toml's too).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What the Python app's About box said under its keys (#950 A9): the Keys window says it under the version.
pub const DISCLAIMER: &str = "For educational use only, with no warranty: its results aren't guaranteed to be \
     technically correct (the README's disclaimer). Released under the MIT License (LICENSE, in the download).";

/// How long a plot's "Saved …" note shows in the run bar (s).
const SAVED_SECONDS: f64 = 8.0;

/// What was last kept, to tell when to save: the theme, the counts of pages seen, problems solved, trials tried,
/// groups recapped and review rounds, whether the course's end has shown, and the Size in percent.
type Kept = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    bool,
    u32,
    Option<usize>,
    usize,
);

/// The Size box's sizes, the Python's (`display_size.SIZES`).
const SIZES: [f32; 4] = [1.0, 1.25, 1.5, 2.0];
/// A kept Size outside these is ignored (egui's own zoom keys stop at 0.2 and 5).
const MIN_PERCENT: u32 = 50;
const MAX_PERCENT: u32 = 300;

const SIZE_TIP: &str = "Everything larger, for a projector or a screen across the room: text, lines, plots and \
                        figures alike (Ctrl+= and Ctrl+- step it, Ctrl+0 puts it back). Presenting (F5) folds the \
                        side panes away to give a larger size the room.";

/// A size as a whole percentage.
fn size_percent(size: f32) -> u32 {
    (size * 100.0).round() as u32
}

/// How long P's note shows, on a page it doesn't pluck (s).
const NOTE_SECONDS: f64 = 4.0;
/// The frame a running page is drawn at most once in: 60 a second.
const FRAME_S: f64 = 1.0 / 60.0;
/// Asked for this much early: eframe counts a repaint's delay from when it's asked (here, `update_began` plus the
/// time so far), so frames start `FRAME_S` less this apart, and a timer that wakes a little late doesn't push a
/// frame past its vsync to the one after (a 120 Hz display's 25 ms, 40 a second).
const FRAME_MARGIN_S: f64 = 0.001;

/// What opens a URL: the browser, or a test's recorder.
pub type Opener = Box<dyn FnMut(&str)>;

pub struct Shell {
    groups: Vec<Group>,
    order: Vec<PageInfo>,
    /// Each page's group, by its place in `order`.
    group_of: Vec<usize>,
    /// The page each group last showed.
    last_in_group: Vec<usize>,
    pages: Vec<Option<Box<dyn Page>>>,
    current: usize,
    themes: Vec<ThemeData>,
    theme: usize,
    applied: Option<usize>,
    keys: Vec<KeyInfo>,
    show_keys: bool,
    /// Whether the course list shows down the left (folded while presenting, whatever this says).
    show_list: bool,
    /// The Size: egui's zoom factor, kept between runs (Ctrl+= / − / 0 change it too).
    size: f32,
    /// Whether `size` has been set on egui's context (the first frame does it).
    size_applied: bool,
    practice: PracticeWindow,
    notes: Option<PathBuf>,
    /// The notes served to the browser, once `serve_notes` has started it.
    served: Option<NotesServer>,
    opener: Opener,
    /// The chain the pages that show one follow (`Page::chain`): the last one a page left.
    chain: ChainSystem,
    /// The course's rotor, the Rotor builder's, and its top speed (rpm): the pages that follow it share it.
    rotor: (Rotor, f64),
    /// The timing scenarios driving the pages, and their frame log (`--timings`).
    timing: Option<Scenarios>,
    /// The frame-rate overlay (`VIB_FRAME_STATS`, or a timing run).
    stats: Option<timing::Overlay>,
    /// The start-up timed, the window closed once it's painted (`--startup`).
    startup: Option<timing::Startup>,
    /// What's kept between runs (`settings`): none until `with_settings`.
    settings: Settings,
    place: Option<Place>, // the window's, as the platform last told it: kept as it closes
    /// The pages shown, in this run or an earlier one.
    seen: BTreeSet<String>,
    /// Each page's Things to try tried (by number from 0), in this run or an earlier one, by its place in `order`.
    tried: Vec<BTreeSet<usize>>,
    /// Whether each page's trial box has had the trials tried in earlier runs put back.
    restored: Vec<bool>,
    /// What was last kept: the theme, how many pages seen, problems solved, trials tried, groups recapped and
    /// review rounds finished (each but the theme only grows), and whether the course's end has shown; None before
    /// the first frame.
    kept: Option<Kept>,
    /// The groups whose recap has shown, by name.
    recapped: BTreeSet<String>,
    /// The group whose recap strip shows, until it's closed or its review starts.
    recap: Option<usize>,
    /// Whether the course's end has shown, in this run or an earlier one (once every page is done).
    finished: bool,
    /// Whether the course's end strip is up.
    ending: bool,
    /// The course's paths (`links.PATHS`), and the one followed (None: the whole course).
    paths: Vec<CoursePath>,
    path: Option<usize>,
    /// The paths whose end has shown, by name, and the path whose end strip shows.
    paths_done: BTreeSet<String>,
    path_end: Option<usize>,
    /// The page whose first-visit strip shows, until it's closed or the reader moves on.
    strip: Option<usize>,
    /// Whether P is down, holding the page's body pulled out.
    plucking: bool,
    /// F6's pointer and F7's ink over the page (`ink.rs`).
    ink: crate::ink::Ink,
    /// A note in the run bar until a time (egui's clock, s): what P does on a page it doesn't pluck.
    note: Option<(String, f64)>,
}

impl Shell {
    /// The shell on the course's first page, in the Light theme, with the notes in `notes` (a folder
    /// `vib-notes` wrote), opened by `opener`.
    pub fn new(notes: Option<PathBuf>, opener: Opener) -> Self {
        let groups = data::course();
        let order: Vec<PageInfo> = groups.iter().flat_map(|g| g.pages.clone()).collect();
        let group_of = groups
            .iter()
            .enumerate()
            .flat_map(|(i, g)| std::iter::repeat_n(i, g.pages.len()))
            .collect();
        let mut first = 0;
        let last_in_group = groups
            .iter()
            .map(|g| {
                let at = first;
                first += g.pages.len();
                at
            })
            .collect();
        let pages = order.iter().map(|_| None).collect();
        let n_pages = order.len();
        let group_names: Vec<String> = groups
            .iter()
            .flat_map(|g| std::iter::repeat_n(g.name.clone(), g.pages.len()))
            .collect();
        let practice = PracticeWindow::new(&order, &group_names);
        Self {
            groups,
            order,
            group_of,
            last_in_group,
            pages,
            current: 0,
            themes: data::themes(),
            theme: 0,
            applied: None,
            keys: data::keys(cfg!(target_os = "macos")),
            show_keys: false,
            show_list: true,
            size: 1.0,
            size_applied: false,
            practice,
            notes,
            served: None,
            opener,
            chain: ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the default chain"),
            rotor: (builder_trials::opening_rotor(), builder_trials::opening().top_rpm),
            timing: None,
            stats: timing::overlay_asked(std::env::var("VIB_FRAME_STATS").ok()).then(timing::Overlay::new),
            startup: None,
            settings: Settings::none(),
            place: None,
            seen: BTreeSet::new(),
            tried: vec![BTreeSet::new(); n_pages],
            restored: vec![false; n_pages],
            kept: None,
            recapped: BTreeSet::new(),
            recap: None,
            finished: false,
            ending: false,
            paths: data::paths(),
            path: None,
            paths_done: BTreeSet::new(),
            path_end: None,
            strip: None,
            plucking: false,
            ink: Default::default(),
            note: None,
        }
    }

    /// Run `scenarios`, logging every frame, and close the window after the last.
    pub fn time(&mut self, scenarios: Scenarios) {
        self.timing = Some(scenarios);
        self.show_list = false; // each page with the room the Python's window gives it (#910)
        self.stats.get_or_insert_with(timing::Overlay::new);
    }

    /// The frame-rate overlay's summary now, if it's shown.
    pub fn frame_stats(&self) -> Option<String> {
        self.stats.as_ref().map(timing::Overlay::summary)
    }

    /// Whether the course list shows.
    pub fn list_shown(&self) -> bool {
        self.show_list
    }

    /// Time the start-up: once the first frame is painted, write its times and close.
    pub fn time_startup(&mut self, startup: timing::Startup) {
        self.startup = Some(startup);
    }

    /// Whether every timing scenario has run.
    pub fn timed(&self) -> bool {
        self.timing.as_ref().is_some_and(Scenarios::done)
    }

    /// Set up a timing scenario: its page shown, its trial picked (which may start it) and tab shown, its speed
    /// set, and its run started. What can't be found is noted in the log, and the scenario runs as far as it got.
    fn set_up(&mut self, s: &Scenario) -> Result<(), String> {
        if !self.order.iter().any(|p| p.attr == s.page) {
            return Err(format!("no page {}", s.page));
        }
        self.show(&s.page);
        let page = self.page();
        if let Some(trial) = &s.trial {
            let i = timing::find(&page.trial_names(), trial).ok_or(format!("no trial {trial:?}"))?;
            page.load_trial(i);
        }
        if let Some(tab) = &s.tab {
            let i = timing::find(&page.tab_names(), tab).ok_or(format!("no tab {tab:?}"))?;
            page.set_tab(i);
        }
        if let Some(speed) = s.speed
            && !page.set_speed(speed)
        {
            return Err(format!("no speed {speed}×"));
        }
        if page.has_motion() && !page.running() {
            page.set_running(true);
        }
        Ok(())
    }

    /// What the timing scenarios ask this frame.
    fn timing_frame(&mut self, ctx: &egui::Context) {
        let Some(ask) = self.timing.as_mut().map(Scenarios::ask) else {
            return;
        };
        match ask {
            Ask::Nothing => {}
            Ask::SetUp(s) => {
                if let Err(why) = self.set_up(&s)
                    && let Some(t) = &mut self.timing
                {
                    t.log.note("info", &format!("failed {}: {why}", s.label));
                }
                let info = ctx.input(|i| {
                    let v = i.viewport();
                    let size = v.inner_rect.map(|r| r.size()).unwrap_or_default();
                    let monitor = v.monitor_size.unwrap_or_default();
                    format!(
                        "window {:.0}×{:.0}; monitor {:.0}×{:.0} @{}x; theme {}",
                        size.x, size.y, monitor.x, monitor.y, i.pixels_per_point, self.themes[self.theme].name
                    )
                });
                if let Some(t) = &mut self.timing {
                    t.log.note("info", &info);
                }
            }
            Ask::Stop => {
                let page = self.page();
                if page.running() {
                    page.set_running(false);
                }
            }
            Ask::Close => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
        }
    }

    /// The pages, in the course's order.
    pub fn order(&self) -> &[PageInfo] {
        &self.order
    }

    pub fn current(&self) -> &PageInfo {
        &self.order[self.current]
    }

    pub fn theme(&self) -> &ThemeData {
        &self.themes[self.theme]
    }

    /// Put `page` in place of the page `attr` (a port, or a test's page).
    pub fn set_page(&mut self, attr: &str, page: Box<dyn Page>) {
        let i = self.index(attr).unwrap_or_else(|| panic!("no page {attr}"));
        self.pages[i] = Some(page);
    }

    /// F6's pointer and F7's ink over the page.
    pub fn ink(&self) -> &crate::ink::Ink {
        &self.ink
    }

    pub fn show(&mut self, attr: &str) {
        let i = self.index(attr).unwrap_or_else(|| panic!("no page {attr}"));
        self.go(i);
    }

    fn index(&self, attr: &str) -> Option<usize> {
        self.order.iter().position(|p| p.attr == attr)
    }

    fn go(&mut self, i: usize) {
        if self.plucking {
            self.page().pluck_release(); // let go of the page being left
            self.plucking = false;
        }
        self.note = None; // it was about the page left
        self.ink.page_changed(); // drawn on the page left
        self.current = i;
        self.last_in_group[self.group_of[i]] = i;
        let attr = self.order[i].attr.clone();
        self.practice.follow_page(&attr);
        let chain = self.chain.clone();
        let page = self.page();
        if page.chain().is_some_and(|c| !c.same_as(&chain)) {
            page.follow_chain(&chain);
        }
        let (rotor, top) = self.rotor.clone();
        let page = self.page();
        if page.rotor().is_some_and(|(r, t)| *r != rotor || t != top) {
            page.follow_rotor(&rotor, top);
        }
    }

    /// The rotor the page showing leaves, for the other pages that follow it.
    fn take_rotor(&mut self) {
        let left = self.page().rotor().map(|(r, t)| (r.clone(), t));
        if let Some(left) = left
            && left != self.rotor
        {
            self.rotor = left;
        }
    }

    /// The course's rotor (the Rotor builder's) and its top speed.
    pub fn rotor(&self) -> &(Rotor, f64) {
        &self.rotor
    }

    /// The chain the page showing leaves, for the other pages to follow.
    fn take_chain(&mut self) {
        if let Some(c) = self.page().chain().cloned()
            && !c.same_as(&self.chain)
        {
            self.chain = c;
        }
    }

    /// The course's chain set, for the pages that follow it, as the Simulation page's boxes would (the screenshots).
    pub fn set_chain(&mut self, chain: ChainSystem) {
        self.chain = chain;
    }

    /// The course's rotor and its top speed set, for the pages that follow it (the screenshots).
    pub fn set_rotor(&mut self, rotor: Rotor, top_rpm: f64) {
        self.rotor = (rotor, top_rpm);
    }

    /// Every page counted as seen, so no first-visit strip shows (the screenshots, `examples/screenshots.rs`).
    pub fn hide_first_visits(&mut self) {
        self.seen = self.order.iter().map(|p| p.attr.clone()).collect();
    }

    /// The chain the pages that show one follow.
    pub fn chain(&self) -> &ChainSystem {
        &self.chain
    }

    /// The page showing.
    pub fn page_mut(&mut self) -> &mut dyn Page {
        self.page()
    }

    /// The shell keeping what `settings` keeps, and starting from what they hold: the theme, the pages seen, the
    /// problems solved.
    pub fn with_settings(mut self, settings: Settings) -> Self {
        let saved = settings.saved().clone();
        if let Some(theme) = &saved.theme {
            self.set_theme(theme);
        }
        self.seen.extend(saved.seen.iter().cloned());
        for (attr, keys) in &saved.solved {
            for key in keys {
                self.practice.mark_solved(attr, key);
            }
        }
        for (i, page) in self.order.iter().enumerate() {
            let names = crate::page::trial_names(&page.attr);
            let mut tried: BTreeSet<&str> = saved
                .trials_tried
                .get(&page.attr)
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            let then: Vec<String> = saved
                .tried
                .get(&page.attr)
                .into_iter()
                .flatten()
                .filter_map(|&n| crate::settings::trial_name_then(&page.attr, n, names))
                .collect();
            tried.extend(then.iter().map(String::as_str));
            // a name no longer in the list (a trial cut) is dropped
            self.tried[i].extend(
                names
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| tried.contains(n.as_str()))
                    .map(|(k, _)| k),
            );
        }
        self.recapped.extend(saved.recapped.iter().cloned());
        self.finished = saved.finished;
        self.path = saved
            .path
            .as_ref()
            .and_then(|name| self.paths.iter().position(|p| &p.name == name));
        self.paths_done.extend(saved.paths_done.iter().cloned());
        self.place = saved.window;
        if let Some(percent) = saved.size.filter(|p| (MIN_PERCENT..=MAX_PERCENT).contains(p)) {
            self.size = percent as f32 / 100.0;
        }
        for (group, &rounds) in &saved.reviewed {
            self.practice.mark_reviewed(group, rounds);
        }
        self.settings = settings;
        self
    }

    /// The settings the shell keeps.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Whether problem `key` of page `attr` is solved, in this run or an earlier one.
    pub fn practice_solved(&self, attr: &str, key: &str) -> bool {
        self.practice.is_solved(attr, key)
    }

    /// Whether page `attr` has been shown, in this run or an earlier one.
    pub fn seen(&self, attr: &str) -> bool {
        self.seen.contains(attr)
    }

    fn keeping(&self) -> Option<Kept> {
        let tried = self.tried.iter().map(BTreeSet::len).sum();
        let reviewed = self.practice.reviewed().values().sum();
        Some((
            self.theme,
            self.seen.len(),
            self.practice.solved().len(),
            tried,
            self.recapped.len(),
            reviewed,
            self.finished,
            size_percent(self.size),
            self.path,
            self.paths_done.len(),
        ))
    }

    /// Whether every one of page `i`'s goals is met: its trial tried and its problem solved (as the Python app ticks
    /// a goal, `progress.marks`). A page with no goals is never done.
    pub fn page_done(&self, i: usize) -> bool {
        let page = &self.order[i];
        !page.goals.is_empty()
            && page
                .goals
                .iter()
                .all(|g| self.tried[i].contains(&(g.trial - 1)) && self.practice.is_solved(&page.attr, &g.problem))
    }

    /// Group `g`'s progress: how many of its pages are done (`page_done`), and how many it has; on a path, only its
    /// pages on the path (none: (0, 0)).
    pub fn group_progress(&self, g: usize) -> (usize, usize) {
        let pages = (0..self.order.len()).filter(|&i| self.group_of[i] == g && self.on_path(i));
        let (done, total) = pages.fold((0, 0), |(d, t), i| (d + usize::from(self.page_done(i)), t + 1));
        (done, total)
    }

    /// Group `g`'s name as the course list and the run bar show it: "✓ name" once every page is done, else
    /// "name n/N" once one is, else just the name.
    pub fn group_label(&self, g: usize) -> String {
        let name = &self.groups[g].name;
        match self.group_progress(g) {
            (_, 0) => name.clone(),
            (done, total) if done == total => format!("✓ {name}"),
            (0, _) => name.clone(),
            (done, total) => format!("{name} {done}/{total}"),
        }
    }

    /// The paths through the course (`links.PATHS`).
    pub fn paths(&self) -> &[CoursePath] {
        &self.paths
    }

    /// The path followed, by name (None: the whole course).
    pub fn path(&self) -> Option<&str> {
        self.path.map(|p| self.paths[p].name.as_str())
    }

    /// Follow the path named `name` (None or an unknown name: the whole course).
    pub fn set_path(&mut self, name: Option<&str>) {
        self.path = name.and_then(|n| self.paths.iter().position(|p| p.name == n));
        self.path_end = None;
    }

    /// Whether page `i` is on the path followed (every page is on the whole course).
    pub fn on_path(&self, i: usize) -> bool {
        self.path
            .is_none_or(|p| self.paths[p].pages.contains(&self.order[i].attr))
    }

    /// The pages on the path followed, in the course's order.
    fn path_pages(&self) -> Vec<usize> {
        (0..self.order.len()).filter(|&i| self.on_path(i)).collect()
    }

    /// The page Previous (`by` −1) or Next (+1) goes to: the path's page before or after the one showing, in the
    /// course's order (from a page off the path, the nearest on it that way); None at the path's end.
    pub fn step_page(&self, by: i32) -> Option<usize> {
        let pages = self.path_pages();
        if by > 0 {
            pages.into_iter().find(|&i| i > self.current)
        } else {
            pages.into_iter().rev().find(|&i| i < self.current)
        }
    }

    /// Where the page showing is on the path, from 1, and how many pages it has (None: off the path).
    fn path_place(&self) -> (Option<usize>, usize) {
        let pages = self.path_pages();
        (
            pages.iter().position(|&i| i == self.current).map(|k| k + 1),
            pages.len(),
        )
    }

    /// Whether trial `n` (from 0) of page `attr` has been tried, in this run or an earlier one.
    pub fn trial_tried(&self, attr: &str, n: usize) -> bool {
        self.index(attr).is_some_and(|i| self.tried[i].contains(&n))
    }

    /// The page showing's trial box and the shell's record of what's been tried there, kept in step: the trials
    /// tried in earlier runs put back the first time, and any newly tried noted.
    fn sync_tried(&mut self) {
        let i = self.current;
        let restore = (!self.restored[i]).then(|| self.tried[i].clone());
        self.restored[i] = true;
        let known = self.tried[i].len();
        let grown = self.page().trial_box().and_then(|b| {
            if let Some(earlier) = restore {
                b.tried.extend(earlier);
            }
            (b.tried.len() != known).then(|| b.tried.clone())
        });
        if let Some(now) = grown {
            self.tried[i].extend(now);
        }
    }

    /// Note the page showing as seen, and save the settings if anything they keep has changed.
    fn keep(&mut self) {
        let attr = &self.order[self.current].attr;
        if !self.seen.contains(attr) {
            self.seen.insert(attr.clone());
            self.strip = Some(self.current); // its first visit, ever
        } else if self.strip.is_some_and(|i| i != self.current) {
            self.strip = None; // moved on: it was for that page's first visit
        }
        if self.keeping() == self.kept {
            return; // nothing new done: no group newly finished either
        }
        self.recap_done_group();
        self.kept = self.keeping(); // the first frame too: a group finished in an earlier run recaps now
        self.save_settings();
    }

    /// Everything kept written out now: `keep` when something's newly done, and the window's place as it closes.
    fn save_settings(&mut self) {
        let mut solved: std::collections::BTreeMap<String, BTreeSet<String>> = Default::default();
        for (attr, key) in self.practice.solved() {
            solved.entry(attr.clone()).or_default().insert(key.clone());
        }
        let trials_tried = self
            .order
            .iter()
            .zip(&self.tried)
            .filter(|(_, t)| !t.is_empty())
            .map(|(p, t)| {
                let names = crate::page::trial_names(&p.attr);
                (
                    p.attr.clone(),
                    t.iter().filter_map(|&n| names.get(n).cloned()).collect(),
                )
            })
            .collect();
        self.settings.save(Saved {
            theme: Some(self.themes[self.theme].name.clone()),
            seen: self.seen.clone(),
            solved,
            trials_tried,
            tried: Default::default(),
            recapped: self.recapped.clone(),
            reviewed: self.practice.reviewed().clone(),
            finished: self.finished,
            size: Some(size_percent(self.size)).filter(|&p| p != 100),
            window: self.place,
            path: self.path.map(|p| self.paths[p].name.clone()),
            paths_done: self.paths_done.clone(),
            serve_notes: self.settings.saved().serve_notes, // set by hand in the file, kept as it is
        });
    }

    /// Put up the recap of a group the reader has finished (every page done) and not yet seen it for: once a group.
    fn recap_done_group(&mut self) {
        if !self.finished && (0..self.order.len()).all(|i| self.page_done(i)) {
            self.finished = true; // every page done: the course's end, once, beside the last group's recap
            self.ending = true;
        }
        if self.recap.is_some() {
            return;
        }
        if let Some(p) = self.path
            && !self.paths_done.contains(&self.paths[p].name)
            && self.path_pages().iter().all(|&i| self.page_done(i))
        {
            self.paths_done.insert(self.paths[p].name.clone());
            self.path_end = Some(p);
        }
        let done = (0..self.groups.len()).find(|&g| {
            let (done, total) = self.group_progress(g);
            total > 0 && done == total && !self.recapped.contains(&self.recap_key(g))
        });
        if let Some(g) = done {
            self.recapped.insert(self.recap_key(g));
            self.recap = Some(g);
        }
    }

    /// Whether the course's end strip is up.
    pub fn ending_showing(&self) -> bool {
        self.ending
    }

    /// The course's end, once every page is done: the last page's closing note (`#course-end` in its notes), and
    /// Practice's Review for coming back.
    fn course_end(&mut self, ui: &mut egui::Ui) {
        let (mut read, mut close) = (false, false);
        ui.horizontal_wrapped(|ui| {
            ui.strong("✓ Every page done: that's the whole course.");
            read = ui
                .button("The closing note")
                .on_hover_text("The last page's notes, where the course sums itself up")
                .clicked();
            ui.weak("Practice's Review mixes a group's problems, for coming back to them.");
            let r = ui.small_button("✕").on_hover_text("Close this");
            let enabled = r.enabled();
            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, "Close the course's end"));
            close = r.clicked();
        });
        if read {
            let last = self.order.last().expect("a course").attr.clone();
            self.show(&last);
            if let Some(url) = self.notes_url_at(&last, "course-end") {
                (self.opener)(&url);
            }
        }
        if read || close {
            self.ending = false;
        }
    }

    /// The path whose end strip shows, if one does.
    pub fn path_end_showing(&self) -> Option<&str> {
        self.path_end.map(|p| self.paths[p].name.as_str())
    }

    /// A path's end, once every page on it is done: what it covered, a Review of its problems, and the whole course.
    fn path_end(&mut self, ui: &mut egui::Ui) {
        let Some(p) = self.path_end else { return };
        let (name, about) = (self.paths[p].name.clone(), self.paths[p].about.clone());
        let (mut review, mut whole, mut close) = (false, false, false);
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("✓ The {name} path is done:"));
            ui.label(format!("{about}."));
            review = ui
                .button(format!("Review: {name}"))
                .on_hover_text("A round of the path's problems mixed together, with new numbers, in Practice")
                .clicked();
            whole = ui
                .button("The whole course")
                .on_hover_text("Leave the path: Next goes on through every page")
                .clicked();
            let r = ui.small_button("✕").on_hover_text("Close this");
            let enabled = r.enabled();
            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, "Close the path's end"));
            close = r.clicked();
        });
        if review {
            let pages = self.paths[p].pages.clone();
            self.practice.open = true;
            self.practice.start_review_of(&format!("{name} path"), &pages);
        }
        if whole {
            self.set_path(None);
        }
        if review || whole || close {
            self.path_end = None;
        }
    }

    /// The group whose recap strip shows, if one does.
    pub fn recap_showing(&self) -> Option<&str> {
        self.recap.map(|g| self.groups[g].name.as_str())
    }

    /// Group `g`'s pages on the path followed and off it, in the course's order (all on it for the whole course).
    fn group_pages(&self, g: usize) -> (Vec<usize>, Vec<usize>) {
        (0..self.order.len())
            .filter(|&i| self.group_of[i] == g)
            .partition(|&i| self.on_path(i))
    }

    /// How a group's recap is kept as shown: by its name, or on a path that leaves some of its pages out, by its
    /// name and the path's, so the whole group's still recaps once the reader finishes it (#1073 CRS1-2).
    fn recap_key(&self, g: usize) -> String {
        let name = &self.groups[g].name;
        match self.path {
            Some(p) if !self.group_pages(g).1.is_empty() => format!("{name} · {}", self.paths[p].name),
            _ => name.clone(),
        }
    }

    /// The recap a group shows: its own, or on a path that leaves some of its pages out, a line on each page the
    /// path holds and the names of the rest, so it never tells the reader they've read a page they skipped
    /// (#1073 CRS1-2).
    pub fn recap_text(&self, g: usize) -> String {
        let (on, off) = self.group_pages(g);
        if off.is_empty() {
            return self.groups[g].recap.clone();
        }
        let read: Vec<String> = on
            .iter()
            .map(|&i| {
                format!(
                    "<b>{}</b>: {}",
                    self.order[i].title,
                    self.order[i].about.trim_end_matches('.')
                )
            })
            .collect();
        let skipped: Vec<&str> = off.iter().map(|&i| self.order[i].title.as_str()).collect();
        format!("On this path, {}. Not on it: {}.", read.join("; "), skipped.join(", "))
    }

    /// The recap strip, once a group is done: what the group built, and a round of its problems mixed in Practice
    /// (on a path, only its pages' problems).
    fn group_recap(&mut self, ui: &mut egui::Ui) {
        let Some(g) = self.recap else { return };
        let (name, text) = (self.groups[g].name.clone(), self.recap_text(g));
        let (on, off) = self.group_pages(g);
        let (mut review, mut close) = (false, false);
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("✓ {name}."));
            crate::rich::label(ui, &text, false);
            let tip = if off.is_empty() {
                "A round of the group's problems mixed together, with new numbers, in Practice"
            } else {
                "A round of the problems of the group's pages on this path, mixed together, with new numbers"
            };
            review = ui.button(format!("Review: {name}")).on_hover_text(tip).clicked();
            let r = ui.small_button("✕").on_hover_text("Close this");
            let enabled = r.enabled();
            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, "Close the recap"));
            close = r.clicked();
        });
        if review {
            self.practice.open = true;
            if off.is_empty() {
                self.practice.start_review(&name);
            } else {
                let attrs: Vec<String> = on.iter().map(|&i| self.order[i].attr.clone()).collect();
                self.practice.start_review_of(&self.recap_key(g), &attrs);
            }
        }
        if review || close {
            self.recap = None;
        }
    }

    /// Whether the page showing has its first-visit strip up.
    pub fn strip_showing(&self) -> bool {
        self.strip == Some(self.current)
    }

    /// The first-visit strip, on a page's first show (ever): what it builds on, a link to each; its first goal, with
    /// its trial a click away (before play, the first whose trial asks no prediction, or where every goal's does, a
    /// line to handle the system first); and F1 for its notes. A page opens on its system, its notes a key away.
    fn first_visit(&mut self, ui: &mut egui::Ui) {
        enum Do {
            Show(String),
            Try(usize),
            Close,
        }
        let info = self.order[self.current].clone();
        let has_notes = self.notes_url().is_some();
        // the trials that would ask a prediction, which before play would run and show their answer instead
        let early: BTreeSet<usize> = self.page().trial_box().map_or_else(BTreeSet::new, |b| {
            let before = !b.played;
            (0..b.names.len()).filter(|&i| before && b.predicts(i)).collect()
        });
        let mut act = None;
        ui.horizontal_wrapped(|ui| {
            if info.builds_on.is_empty() {
                ui.label("The course starts here.");
            } else {
                ui.label("Builds on");
                let n = info.builds_on.len();
                for (k, attr) in info.builds_on.iter().enumerate() {
                    let title = self.index(attr).map_or(attr.as_str(), |i| self.order[i].title.as_str());
                    // no gap between a title and its full stop or comma ("Builds on Single oscillator ." it was)
                    let gap = std::mem::replace(&mut ui.spacing_mut().item_spacing.x, 0.0);
                    let clicked = ui.link(title).on_hover_text("Go to that page").clicked();
                    ui.spacing_mut().item_spacing.x = gap;
                    if clicked {
                        act = Some(Do::Show(attr.clone()));
                    }
                    let joint = match n - 1 - k {
                        0 => ".",
                        1 => " and",
                        _ => ",",
                    };
                    ui.label(joint);
                }
            }
            // before play, the first goal whose trial asks nothing: one with a prediction, run now, would show its
            // answer before the reader has played and been asked (#1073 WLK-3); after, it's asked first
            let first = info.goals.iter().find(|g| !early.contains(&(g.trial - 1)));
            if let Some(goal) = first {
                ui.label("First:");
                crate::rich::label(ui, &format!("{}.", goal.text.trim_end_matches([';', '.', ','])), false);
                let r = ui
                    .button("Try it")
                    .on_hover_text("Set up the trial it names, in Things to try");
                if r.clicked() {
                    act = Some(Do::Try(goal.trial - 1));
                }
            } else if !info.goals.is_empty() {
                ui.label(
                    "First, handle it: change what you like while it runs. Things to try then asks you to predict.",
                );
            }
            if has_notes {
                ui.weak("F1 opens the page's notes."); // only where there are notes to open (#950 B7, U-7)
            }
            let r = ui.small_button("✕").on_hover_text("Close this");
            let enabled = r.enabled();
            r.widget_info(move || {
                egui::WidgetInfo::labeled(egui::Role::Button, enabled, "Close the first-visit strip")
            });
            if r.clicked() {
                act = Some(Do::Close);
            }
        });
        match act {
            Some(Do::Show(attr)) => self.show(&attr),
            Some(Do::Try(i)) => {
                self.try_trial(i);
                self.strip = None;
            }
            Some(Do::Close) => self.strip = None,
            None => {}
        }
    }

    /// Put on the theme named `name`, if there is one.
    pub fn set_theme(&mut self, name: &str) {
        if let Some(i) = self.themes.iter().position(|t| t.name == name) {
            self.theme = i;
        }
    }

    /// The frame-rate overlay, in the window's bottom-right corner, never in the way of the mouse.
    fn stats_overlay(ctx: &egui::Context, text: &str) {
        egui::Area::new(egui::Id::unique("frame stats"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -40.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(text).monospace().size(11.0)).extend());
                });
            });
    }

    /// Show or fold the course list.
    pub fn set_list(&mut self, shown: bool) {
        self.show_list = shown;
    }

    /// The Practice window.
    pub fn practice(&mut self) -> &mut PracticeWindow {
        &mut self.practice
    }

    /// Open or close the Practice window; opened with nothing asked, it turns to the page showing's problems.
    pub fn toggle_practice(&mut self) {
        self.practice.open = !self.practice.open;
        if self.practice.open && self.practice.asked().is_none() {
            let attr = self.order[self.current].attr.clone();
            self.practice.show_page(&attr);
        }
    }

    /// What the Practice window asked: a page set up, a spec checked on its page, notes opened at a section.
    fn act(&mut self, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::SetUp { attr, design } => {
                    let Some(i) = self.index(&attr) else { continue };
                    self.go(i);
                    let Shell {
                        pages, order, practice, ..
                    } = self;
                    if let Some(setup) = practice.setup(design) {
                        built(pages, order, i).load_setup(setup);
                    }
                }
                Action::CheckSpec { attr } => {
                    let Some(i) = self.index(&attr) else { continue };
                    let Shell {
                        pages, order, practice, ..
                    } = self;
                    practice.check_spec(built(pages, order, i).practice_state());
                }
                Action::OpenNotes { attr, anchor } => {
                    if let Some(url) = self.notes_url_at(&attr, &anchor) {
                        (self.opener)(&url);
                    }
                }
            }
        }
    }

    fn go_group(&mut self, g: usize) {
        if g < self.groups.len() {
            self.go(self.last_in_group[g]);
        }
    }

    fn page(&mut self) -> &mut dyn Page {
        built(&mut self.pages, &self.order, self.current)
    }

    /// The URL of the page's notes, if they've been exported.
    pub fn notes_url(&self) -> Option<String> {
        self.notes_url_at(&self.current().attr, "")
    }

    /// The URL of page `attr`'s notes at section `anchor` (none if empty): served (`serve_notes`), or a file's,
    /// percent-encoded (`notes_link`).
    fn notes_url_at(&self, attr: &str, anchor: &str) -> Option<String> {
        let path = self.notes.as_ref()?.join(format!("{attr}.html"));
        if !path.is_file() {
            return None;
        }
        let url = match &self.served {
            Some(server) => {
                let fragment = if anchor.is_empty() {
                    String::new()
                } else {
                    format!("#{anchor}")
                };
                format!("{}{attr}.html{fragment}", server.base())
            }
            None => notes_link::file_url(&path, anchor)?,
        };
        Some(notes_link::with_theme(&url, &self.themes[self.theme].name)) // the notes in the app's theme
    }

    /// Serve the notes to the browser from here on (`notes_server`), `wake` asking for a frame when a link in them
    /// asks something of the app; false if there are none, or the server couldn't start (they open as files).
    /// The same address each run (`notes_server::PORT`, the token kept beside the settings) when the settings are
    /// kept; any free port and a new token when they aren't (the tests').
    pub fn serve_notes(&mut self, wake: impl Fn() + Send + Sync + 'static) -> bool {
        let Some(folder) = self.notes.clone() else { return false };
        let kept = self.settings.path().and_then(std::path::Path::parent);
        let port = if kept.is_some() { crate::notes_server::PORT } else { 0 };
        match NotesServer::start(folder, crate::notes_server::kept_token(kept), port, wake) {
            Ok(server) => {
                self.served = Some(server);
                true
            }
            Err(_) => false,
        }
    }

    /// Where the served notes are (`serve_notes`), if they are.
    pub fn notes_base(&self) -> Option<&str> {
        self.served.as_ref().map(NotesServer::base)
    }

    /// What a link in the served notes asked: its page shown, with the trial set up or the problem in Practice,
    /// and the window brought forward.
    fn follow(&mut self, ctx: &egui::Context, go: Go) {
        let attr = match &go {
            Go::Trial { attr, .. } | Go::Problem { attr, .. } => attr.clone(),
        };
        let Some(i) = self.index(&attr) else { return };
        self.go(i);
        match go {
            Go::Trial { trial, .. } => self.try_trial(trial - 1),
            Go::Problem { key, .. } => {
                self.practice.open = true;
                self.practice.show_problem(&attr, &key, None);
            }
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    }

    /// The page showing's trial `i` (from 0) picked as if in Things to try: its prediction asked first when
    /// picking it there would ask (#950 C3-1), else set up and run.
    fn try_trial(&mut self, i: usize) {
        let page = self.page();
        if i >= page.trial_names().len() {
            return;
        }
        page.pick_trial(i);
    }

    fn open_notes(&mut self) {
        if let Some(url) = self.notes_url() {
            (self.opener)(&url);
        }
    }

    /// The page as it opened, its held curves taken off (as the Python's Defaults).
    fn defaults(&mut self, ctx: &egui::Context) {
        plots::clear_held(ctx);
        self.page().defaults();
    }

    fn toggle_run(&mut self) {
        let page = self.page();
        if page.has_motion() {
            let on = !page.running();
            page.set_running(on);
        }
    }

    fn keys_pressed(&mut self, ctx: &egui::Context) {
        let ctrl_shift = Modifiers::COMMAND | Modifiers::SHIFT;
        let (mut step, mut group_step, mut group) = (0i32, 0i32, None);
        let (mut notes, mut run, mut defaults, mut practice) = (false, false, false, false);
        let (mut hold, mut unhold, mut trial, mut present) = (false, false, 0, false);
        let (mut pointer, mut ink, mut unink) = (false, false, false);
        let inked = self.ink.active(); // Esc is the ink's only while there's some, or a pointer
        ctx.input_mut(|i| {
            if i.consume_key(ctrl_shift, Key::PageDown) {
                group_step = 1;
            } else if i.consume_key(ctrl_shift, Key::PageUp) {
                group_step = -1;
            } else if i.consume_key(Modifiers::COMMAND, Key::PageDown) {
                step = 1;
            } else if i.consume_key(Modifiers::COMMAND, Key::PageUp) {
                step = -1;
            } else if i.consume_key(Modifiers::ALT, Key::PageDown) {
                trial = 1;
            } else if i.consume_key(Modifiers::ALT, Key::PageUp) {
                trial = -1;
            }
            let digits = [
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Num4,
                Key::Num5,
                Key::Num6,
                Key::Num7,
                Key::Num8,
                Key::Num9,
            ];
            group = digits.iter().position(|&k| i.consume_key(Modifiers::COMMAND, k));
            notes = i.consume_key(Modifiers::NONE, Key::F1);
            practice = i.consume_key(Modifiers::COMMAND, Key::F2);
            defaults = i.consume_key(Modifiers::COMMAND, Key::R);
            present = i.consume_key(Modifiers::NONE, Key::F5);
            pointer = i.consume_key(Modifiers::NONE, Key::F6);
            ink = i.consume_key(Modifiers::NONE, Key::F7);
            unink = inked && i.consume_key(Modifiers::NONE, Key::Escape);
        });
        // Space is a text box's while it has the focus.
        if !ctx.egui_wants_keyboard_input() {
            ctx.input_mut(|i| {
                run = i.consume_key(Modifiers::NONE, Key::Space);
                unhold = i.consume_key(Modifiers::SHIFT, Key::H);
                hold = i.consume_key(Modifiers::NONE, Key::H);
            });
        }
        if hold {
            plots::hold_next(ctx);
        }
        self.pluck_key(ctx);
        if unhold {
            plots::clear_held(ctx);
        }
        if let Some(i) = (step != 0).then(|| self.step_page(step)).flatten() {
            self.go(i);
        }
        if group_step != 0 {
            let g = self.group_of[self.current] as i32 + group_step;
            if (0..self.groups.len() as i32).contains(&g) {
                self.go_group(g as usize);
            }
        }
        if let Some(g) = group {
            self.go_group(g);
        }
        if notes {
            self.open_notes();
        }
        if run {
            self.toggle_run();
        }
        if defaults {
            self.defaults(ctx);
        }
        if trial != 0 {
            self.page().step_trial(trial);
        }
        if practice {
            self.toggle_practice();
        }
        if present {
            present::set_level(ctx, present::next(present::level(ctx)));
        }
        if pointer {
            self.ink.toggle(crate::ink::Mode::Pointer);
        }
        if ink {
            self.ink.toggle(crate::ink::Mode::Ink);
        }
        if unink {
            self.ink.clear();
        }
    }

    /// P down pulls the page's body out and holds it; P up lets go. On a page with nothing to pluck, a note says what
    /// moves it. P is a text box's while one has the focus, but letting go always lets go.
    fn pluck_key(&mut self, ctx: &egui::Context) {
        let (down, up, plain, now) = ctx.input(|i| {
            (
                i.key_pressed(Key::P),
                i.key_released(Key::P),
                i.modifiers.is_none(),
                i.time,
            )
        });
        if down && plain && !self.plucking && !ctx.egui_wants_keyboard_input() {
            let page = self.page();
            if page.can_pluck() {
                page.pluck_hold();
                self.plucking = true;
            } else {
                let text = if page.has_motion() {
                    page.no_pluck()
                } else {
                    "Nothing moves on this page.".into()
                };
                self.note = Some((text, now + NOTE_SECONDS));
            }
            ctx.request_repaint();
        }
        if up && self.plucking {
            self.page().pluck_release();
            self.plucking = false;
            ctx.request_repaint();
        }
    }

    /// Whether P is holding the page's body.
    pub fn plucking(&self) -> bool {
        self.plucking
    }

    /// The note the run bar ends on: P's on a page it doesn't pluck, for a few seconds; else, a page at rest, how to
    /// set it going.
    pub fn run_bar_note(&self, now: f64) -> Option<String> {
        if let Some((text, until)) = &self.note
            && now < *until
        {
            return Some(text.clone());
        }
        let page = self.pages[self.current].as_deref()?;
        (page.has_motion() && !page.running() && !page.started() && !self.plucking).then(|| {
            if page.can_pluck() {
                "At rest: Space starts it, P plucks it.".to_string()
            } else {
                "At rest: Space starts it.".to_string()
            }
        })
    }

    fn run_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let hint = if self.show_list {
                "Hide the course list, giving the page its width"
            } else {
                "Show the course list"
            };
            ui.toggle_value(&mut self.show_list, "Pages").on_hover_text(hint);
            let level = present::level(ui.ctx());
            if level != 0
                && ui
                    .button("Show panes")
                    .on_hover_text(format!("{} Now: {}.", present::TIP, present::LEVELS[level]))
                    .clicked()
            {
                present::set_level(ui.ctx(), 0);
            }
            ui.separator();
            // along the path followed, if one is (`step_page`)
            let (back, on) = (self.step_page(-1), self.step_page(1));
            if ui
                .add_enabled(back.is_some(), egui::Button::new("Previous"))
                .on_hover_text("Ctrl+PgUp")
                .clicked()
                && let Some(i) = back
            {
                self.go(i);
            }
            let (at, n) = self.path_place();
            let place = ui.label(format!("{} / {n}", at.map_or("–".to_string(), |k| k.to_string())));
            if let Some(p) = self.path {
                let name = &self.paths[p].name;
                place.on_hover_text(match at {
                    Some(_) => format!("On the {name} path"),
                    None => format!("This page is off the {name} path: Next goes on along it"),
                });
            }
            if ui
                .add_enabled(on.is_some(), egui::Button::new("Next"))
                .on_hover_text("Ctrl+PgDown")
                .clicked()
                && let Some(i) = on
            {
                self.go(i);
            }
            if !self.list_showing(ui.ctx()) {
                // the page's name in the headings' bold, so it stands out from the page's own headings; its group
                // in the tooltip (the bar keeps to one row at 1280 px) and in what a screen reader reads
                let group = self.group_label(self.group_of[self.current]);
                let title = &self.order[self.current].title;
                let strong = ui.visuals().strong_text_color();
                let full = format!("{group}: {title}");
                ui.label(egui::RichText::new(title).family(egui::FontFamily::Name(look::BOLD.into())).color(strong))
                    .on_hover_text(&full)
                    .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, &full));
            }
            ui.separator();
            let page = self.page();
            let (motion, running, started) = (page.has_motion(), page.running(), page.started());
            let what = page.motion_label().to_string();
            if !what.is_empty() {
                ui.label(what);
            }
            let label = if running {
                "Pause"
            } else if started {
                "Resume"
            } else {
                "Start"
            };
            if ui
                .add_enabled(motion, egui::Button::new(label))
                .on_hover_text("Space")
                .clicked()
            {
                self.page().set_running(!running);
            }
            if ui.add_enabled(motion, egui::Button::new("Reset")).clicked() {
                self.page().reset();
            }
            let defaults = self.page().has_defaults();
            if ui
                .add_enabled(defaults, egui::Button::new("Defaults"))
                .on_hover_text(DEFAULTS_TIP)
                .clicked()
            {
                self.defaults(ui.ctx());
            }
            ui.separator();
            if ui
                .button("Hold curves")
                .on_hover_text("Keep the plots' curves in gray, to compare a change against (H).")
                .clicked()
            {
                plots::hold_next(ui.ctx());
            }
            if ui
                .add_enabled(plots::any_held(), egui::Button::new("Clear held"))
                .on_hover_text("Take the held curves off (Shift+H).")
                .clicked()
            {
                plots::clear_held(ui.ctx());
            }
            ui.separator();
            let names: Vec<String> = self.themes.iter().map(|t| t.name.clone()).collect();
            let label = ui.label("Theme");
            // each box as wide as its longest choice, not egui's 100 px: at 1280 px the bar keeps to one row
            let font = egui::TextStyle::Button.resolve(ui.style());
            let widest = |items: &mut dyn Iterator<Item = String>| {
                items
                    .map(|t| ui.painter().layout_no_wrap(t, font.clone(), egui::Color32::WHITE).size().x)
                    .fold(0.0, f32::max)
                    + ui.spacing().icon_width
                    + 2.0 * ui.spacing().button_padding.x
            };
            let theme_w = widest(&mut names.iter().cloned());
            let size_w = widest(&mut SIZES.iter().map(|&s| format!("{} %", size_percent(s))));
            egui::ComboBox::from_id_salt("theme")
                .width(theme_w)
                .selected_text(&names[self.theme])
                .show_ui(ui, |ui| {
                    for (i, name) in names.iter().enumerate() {
                        ui.selectable_value(&mut self.theme, i, name);
                    }
                })
                .response
                .labelled_by(label.id);
            self.size_box(ui, size_w);
            ui.toggle_value(&mut self.show_keys, "Keys");
            let notes = self.notes_url().is_some();
            let hint = if let Some(base) = self.notes_base().filter(|_| notes) {
                let address = base.split('/').take(3).collect::<Vec<_>>().join("/");
                format!(
                    "The page's notes, in the browser (F1). The app serves them from this computer alone, at \
                     {address}, which nothing else on the network can reach."
                )
            } else if notes {
                "The page's notes, in the browser (F1), opened as files: the notes server is off, so their Try it \
                 and Practice it links and live figures are too."
                    .to_owned()
            } else {
                "The notes aren't beside the app: unpack the whole download, keeping the notes folder next to \
                 the app. (Built from source: cargo run -p vib-notes -- <folder> writes them, and VIB_NOTES names their folder.)"
                    .to_owned()
            };
            if ui
                .add_enabled(notes, egui::Button::new("Notes"))
                .on_hover_text(hint.clone())
                .on_disabled_hover_text(hint)
                .clicked()
            {
                self.open_notes();
            }
            let mut open = self.practice.open;
            if ui
                .toggle_value(&mut open, "Practice")
                .on_hover_text("Practice problems, with new numbers each time (Ctrl+F2)")
                .clicked()
            {
                self.practice.open = !open;
                self.toggle_practice();
            }
            let now = ui.input(|i| i.time);
            if let Some(text) = self.run_bar_note(now) {
                ui.separator();
                // one line: in a narrow window only its head ("At rest"), whole on hover (#950 A11: at 1280 px it wrapped under the bar)
                let font = egui::TextStyle::Body.resolve(ui.style());
                let color = ui.visuals().weak_text_color();
                let w = ui.painter().layout_no_wrap(text.clone(), font, color).size().x;
                let short = match text.split_once(':') {
                    Some((head, _)) if w > ui.available_size_before_wrap().x => head.to_string(), // what's left of the row
                    _ => text.clone(),
                };
                ui.add(egui::Label::new(egui::RichText::new(short).color(color)).wrap_mode(egui::TextWrapMode::Extend))
                    .on_hover_text(text);
            }
            if let Some((_, until)) = &self.note {
                if now < *until {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_secs_f64(until - now));
                } else {
                    self.note = None;
                }
            }
        });
    }

    fn course_list(&mut self, ui: &mut egui::Ui) {
        self.path_picker(ui);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let done: Vec<bool> = (0..self.order.len()).map(|i| self.page_done(i)).collect();
            let mut at = 0;
            let labels: Vec<String> = (0..self.groups.len()).map(|g| self.group_label(g)).collect();
            let done_groups: Vec<bool> = (0..self.groups.len())
                .map(|g| matches!(self.group_progress(g), (d, t) if t > 0 && d == t))
                .collect();
            let mut chosen = None;
            let mut recap = None;
            for (g, group) in self.groups.iter().enumerate() {
                let open = self.group_of[self.current] == g;
                // a group with no page on the path followed muted
                let header = if self.group_progress(g).1 == 0 {
                    egui::RichText::new(&labels[g]).weak()
                } else {
                    egui::RichText::new(&labels[g])
                };
                egui::CollapsingHeader::new(header)
                    .id_salt(("group", g))
                    .open(open.then_some(true))
                    .show(ui, |ui| {
                        // a group done: its recap again, as the strip showed it (#950 B8, C-4)
                        if done_groups[g]
                            && ui
                                .small_button("Recap")
                                .on_hover_text("What this group built, and its Review")
                                .clicked()
                        {
                            recap = Some(g);
                        }
                        for (k, page) in group.pages.iter().enumerate() {
                            let title = if done[at + k] {
                                format!("✓ {}", page.title)
                            } else {
                                page.title.clone()
                            };
                            // a page off the path followed muted, still a click away
                            let title = if self.on_path(at + k) {
                                egui::RichText::new(title)
                            } else {
                                egui::RichText::new(title).weak()
                            };
                            let r = ui.selectable_label(self.current == at + k, title);
                            let r = if done[at + k] {
                                r.on_hover_text("Every goal met: each one's trial tried and its problem solved")
                            } else {
                                r
                            };
                            if r.clicked() {
                                chosen = Some(at + k);
                            }
                        }
                    });
                at += group.pages.len();
            }
            if let Some(i) = chosen {
                self.go(i);
            }
            if recap.is_some() {
                self.recap = recap;
            }
        });
    }

    /// The path picker over the course list: the whole course, or one of `links.PATHS`.
    fn path_picker(&mut self, ui: &mut egui::Ui) {
        let mut picked = None;
        ui.horizontal(|ui| {
            let label = ui.label("Path:");
            let shown = self.path().unwrap_or("Whole course").to_string();
            egui::ComboBox::from_id_salt("path")
                .width(ui.available_width())
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(self.path.is_none(), "Whole course").clicked() {
                        picked = Some(None);
                    }
                    for (p, path) in self.paths.iter().enumerate() {
                        let r = ui
                            .selectable_label(self.path == Some(p), &path.name)
                            .on_hover_text(format!("{} ({} pages)", path.about, path.pages.len()));
                        if r.clicked() {
                            picked = Some(Some(p));
                        }
                    }
                })
                .response
                .labelled_by(label.id)
                .on_hover_text("A shorter way through: Next follows the path's pages, and its groups recap on them");
        });
        if let Some(p) = picked {
            let name = p.map(|p| self.paths[p].name.clone());
            self.set_path(name.as_deref());
        }
    }

    /// Whether the course list shows: as Pages says, but folded while presenting.
    fn list_showing(&self, ctx: &egui::Context) -> bool {
        self.show_list && present::level(ctx) == 0
    }

    /// The Size, as egui's zoom factor.
    pub fn size(&self) -> f32 {
        self.size
    }

    /// Size: the whole app larger or smaller, text, lines and plots alike (egui's zoom factor), as the Python's Size
    /// box scales its window; Ctrl+= / − / 0 step it too. Kept between runs.
    fn size_box(&mut self, ui: &mut egui::Ui, width: f32) {
        let label = ui.label("Size");
        let mut picked = None;
        egui::ComboBox::from_id_salt("size")
            .width(width)
            .selected_text(format!("{} %", size_percent(self.size)))
            .show_ui(ui, |ui| {
                for s in SIZES {
                    if ui
                        .selectable_label(
                            size_percent(self.size) == size_percent(s),
                            format!("{} %", size_percent(s)),
                        )
                        .clicked()
                    {
                        picked = Some(s);
                    }
                }
            })
            .response
            .labelled_by(label.id)
            .on_hover_text(SIZE_TIP);
        if let Some(s) = picked {
            self.size = s;
            ui.ctx().set_zoom_factor(s);
        }
    }

    fn keys_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_keys;
        egui::Window::new("Keys").open(&mut open).show(ctx, |ui| {
            egui::Grid::new("keys").striped(true).show(ui, |ui| {
                for k in &self.keys {
                    ui.strong(&k.keys);
                    ui.label(&k.what);
                    ui.end_row();
                }
            });
            ui.separator();
            ui.weak(format!("Vibration tutorial {}", VERSION));
            ui.weak(DISCLAIMER);
        });
        self.show_keys = open;
    }
}

impl Shell {
    /// The window's place as the platform tells it, noted each frame (written out as it closes, `on_exit`):
    /// not while it's maximized or full screen, whose size isn't the reader's to come back to. The platform's
    /// rectangles are in points, which Size scales; the place is kept at 100 % (points × the zoom), as `main.rs`
    /// opens the window before Size is applied (#950 U3-1: at 150 % it shrank by a third each run).
    fn track_place(&mut self, ctx: &egui::Context) {
        let zoom = ctx.zoom_factor();
        let place = ctx.input(|i| {
            let v = i.viewport();
            if v.maximized == Some(true) || v.fullscreen == Some(true) || v.minimized == Some(true) {
                return None;
            }
            let inner = v.inner_rect?;
            let outer = v.outer_rect;
            Some(Place {
                x: outer.map(|r| (r.min.x * zoom).round()),
                y: outer.map(|r| (r.min.y * zoom).round()),
                width: (inner.width() * zoom).round(),
                height: (inner.height() * zoom).round(),
            })
        });
        if place.is_some() {
            self.place = place;
        }
    }

    /// The window's place as last noted, if any.
    pub fn place(&self) -> Option<Place> {
        self.place
    }
}

impl eframe::App for Shell {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let update_began = Instant::now();
        let ctx = ui.ctx().clone();
        self.track_place(&ctx);
        self.timing_frame(&ctx);
        for go in self.served.as_ref().map(NotesServer::take).unwrap_or_default() {
            self.follow(&ctx, go);
        }
        if self.applied != Some(self.theme) {
            look::apply(&ctx, &self.themes[self.theme]);
            self.applied = Some(self.theme);
        }
        if self.size_applied {
            self.size = ctx.zoom_factor(); // as Ctrl+= / − / 0 left it
        } else {
            ctx.set_zoom_factor(self.size);
            self.size_applied = true;
        }
        let theme = &self.themes[self.theme];
        look::set_scales(theme); // each frame: a test's or a timing run's theme set straight on the shell too
        let grey = theme.role("grey").and_then(look::color).unwrap_or(egui::Color32::GRAY);
        plots::frame_start(grey);
        self.keys_pressed(&ctx);
        let dt = f64::from(ctx.input(|i| i.stable_dt).min(0.1));
        let step_began = Instant::now();
        timing::record(self.timing.is_some() || self.stats.is_some());
        self.sync_tried(); // before the page draws its Things to try
        // a held trial result goes once the reader has watched (`TrialBox::watch`)
        let now = ctx.input(|i| i.time);
        let page = self.page();
        let (motion, running) = (page.has_motion(), page.running());
        if let Some(wait) = page.trial_box().and_then(|b| b.watch(motion, running, now)) {
            ctx.request_repaint_after(Duration::from_secs_f64(wait));
        }
        let page = self.page();
        page.frame(dt);
        let frame_ms = step_began.elapsed().as_secs_f64() * 1e3;
        let stepping_ms = timing::take_stepping();
        if page.running() {
            // at most 60 frames a second while it runs (#950 B6): a 120 Hz display would otherwise give a page
            // half the time a frame, for motion no smoother to read; a timing run asks for every frame (below)
            let left = FRAME_S - update_began.elapsed().as_secs_f64() - FRAME_MARGIN_S;
            ctx.request_repaint_after(Duration::from_secs_f64(left.max(0.0)));
        }
        egui::Panel::top("run bar").show(ui, |ui| self.run_bar(ui));
        if self.strip_showing() {
            egui::Panel::top("first visit").show(ui, |ui| self.first_visit(ui));
        }
        if self.recap.is_some() {
            egui::Panel::top("group recap").show(ui, |ui| self.group_recap(ui));
        }
        if self.path_end.is_some() {
            egui::Panel::top("path end").show(ui, |ui| self.path_end(ui));
        }
        if self.ending {
            egui::Panel::top("course end").show(ui, |ui| self.course_end(ui));
        }
        if self.list_showing(&ctx) {
            egui::Panel::left("course")
                .resizable(false)
                .exact_size(230.0)
                .show(ui, |ui| self.course_list(ui));
        }
        let theme = self.themes[self.theme].clone();
        let mut draw_ms = 0.0;
        let attr = self.current().attr.clone();
        let page_rect = egui::CentralPanel::default()
            .show(ui, |ui| {
                let draw_began = Instant::now();
                // each page under its own id: its plots' memories (bounds, whether they fit the data) are its own, not
                // shared with another page's plot of the same name (#910: Torsional's pinned "strip" froze the next's)
                ui.push_id(&attr, |ui| self.page().ui(ui, &theme));
                draw_ms = draw_began.elapsed().as_secs_f64() * 1e3;
            })
            .response
            .rect;
        let force = theme
            .role("force")
            .and_then(look::color)
            .unwrap_or(ctx.global_style().visuals.error_fg_color);
        self.ink.ui(&ctx, page_rect, force);
        if let Some(text) = plots::take_note() {
            let now = ctx.input(|i| i.time);
            self.note = Some((text, now + SAVED_SECONDS)); // a plot's file saved, from its right-click menu
            ctx.request_repaint();
        }
        if let Some(key) = self.page().take_solved() {
            let attr = self.current().attr.clone();
            self.practice.mark_solved(&attr, &key); // a challenge met on the page counts, as in the Practice window
        }
        self.keys_window(&ctx);
        let actions = self.practice.ui(&ctx, &theme);
        self.act(actions);
        self.take_chain();
        self.take_rotor();
        if let Some(attr) = self.page().take_link() {
            self.show(attr);
        }
        let strip = self.strip;
        self.sync_tried();
        self.keep();
        if self.strip != strip {
            ctx.request_repaint(); // the strip comes or goes on the next frame
        }
        if self.timing.is_some() || self.stats.is_some() {
            let f = timing::Frame {
                page: self.order[self.current].attr.clone(),
                frame_ms,
                stepping_ms,
                draw_ms,
                update_ms: update_began.elapsed().as_secs_f64() * 1e3,
                last_cpu_ms: frame.info().cpu_usage.map(|s| f64::from(s) * 1e3),
                clock: self.page().sim_clock(),
            };
            if let Some(stats) = &mut self.stats {
                stats.frame(&f);
                Self::stats_overlay(&ctx, stats.text());
            }
            if let Some(t) = &mut self.timing {
                t.log.frame(f);
                ctx.request_repaint(); // every frame, as the display allows, while the scenarios run
            }
        }
        present::ask_discard(&ctx); // once everything's drawn (`present::discard_after`)
        if let Some(startup) = &mut self.startup {
            if startup.frame() {
                self.startup = None;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint(); // the frame that shows the first one painted
            }
        }
    }

    /// Closing: the window's place kept with the rest, so it opens there next time (#950 B7, U-5).
    fn on_exit(&mut self) {
        self.save_settings();
    }
}

/// Page `i` of `order`, made the first time it's asked for.
fn built<'a>(pages: &'a mut [Option<Box<dyn Page>>], order: &[PageInfo], i: usize) -> &'a mut dyn Page {
    pages[i].get_or_insert_with(|| page::make(&order[i])).as_mut()
}
