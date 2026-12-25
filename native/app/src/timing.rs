//! Frame timings, the egui app's side of `scripts/mac_timings.py`: a frame log, and the scenarios that drive the
//! pages while it records (`scripts/egui_timings.py` runs them and writes the report).
//!
//! - `FrameLog` writes a row a frame to a CSV, in the Python's columns (`gui/frame_stats.py`, split as #689
//!   batch 1 item 3 split it), so `scripts/frame_report.py` reads both and the two reports read alike: the
//!   interval since the last frame; the work, split into stepping the model (what a page wraps in `stepping`),
//!   measuring and checking the run (the rest of `Page::frame`) and the draw (`Page::ui`: its views and the
//!   shapes egui lays out); the paint; the page's simulated time and the speed it was asked for
//!   (`Page::sim_clock`). A page that wraps nothing has its whole frame as its step and no measure. The paint is what eframe reports of a frame's CPU time
//!   (`IntegrationInfo::cpu_usage`: the app's update, egui's tessellation and the OpenGL calls, not the wait on
//!   the swap) less the app's own update: it's known a frame late, so it's written on the next frame's row.
//! - `Scenarios` runs a list (`scripts/egui_timing_scenarios.json`): each shows its page, picks its Thing to try and
//!   its tab, sets its speed, and starts the run; after `SETTLE_S` the counted stretch is marked in the log by
//!   rows of kind `input` (the Python's marks, `mac_timings: start <label>` and `end`), and the run stopped after
//!   it. When the last is done, the window closes.
//!
//! The app runs them with `--timings <scenarios.json> --frames <frames.csv>` (`main.rs`).
//!
//! Working on it: a scenario names its trial and tab as the page does; `tests/timing.rs` checks each one exists,
//! so a renamed trial fails there and not on the Mac.

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;

/// The second a scenario's run is given to settle before its frames are counted (the Python's `SETTLE_S`).
pub const SETTLE_S: f64 = 1.0;

/// The mark that starts and ends a scenario's counted frames (the Python's `MARK`).
pub const MARK: &str = "mac_timings: ";

/// A scenario: its label (the Python's, where it times the same), the page (its attribute), its Thing to try
/// and tab (each the start of its name, as the page gives it), its speed (× real time, where it sets one), and
/// its own length where shorter than the run's.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Scenario {
    pub label: String,
    pub page: String,
    #[serde(default)]
    pub trial: Option<String>,
    #[serde(default)]
    pub tab: Option<String>,
    #[serde(default)]
    pub speed: Option<f64>,
    #[serde(default)]
    pub seconds: Option<f64>,
}

/// The scenarios in a JSON list.
pub fn read_scenarios(path: &Path) -> Result<Vec<Scenario>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The first of `names` starting with `start`, by its place.
pub fn find(names: &[String], start: &str) -> Option<usize> {
    names.iter().position(|n| n.starts_with(start))
}

thread_local! {
    /// The ms spent in `stepping` this frame, while a frame log records.
    static STEPPING: Cell<Option<f64>> = const { Cell::new(None) };
    static RECORDING: Cell<bool> = const { Cell::new(false) };
}

/// `step` run, its time counted as the frame's stepping while a frame log records (the Python's
/// `frame_stats.part("step")`); free otherwise.
pub fn stepping<R>(step: impl FnOnce() -> R) -> R {
    if !RECORDING.get() {
        return step();
    }
    let began = Instant::now();
    let r = step();
    let ms = began.elapsed().as_secs_f64() * 1e3;
    STEPPING.set(Some(STEPPING.get().unwrap_or(0.0) + ms));
    r
}

/// Start counting a frame's stepping (`on`: a log records), or stop.
pub fn record(on: bool) {
    RECORDING.set(on);
    STEPPING.set(None);
}

/// The frame's stepping so far (ms), if the page stepped through `stepping`, and a fresh count.
pub fn take_stepping() -> Option<f64> {
    STEPPING.replace(None)
}

/// The place of `speed` in a page's speeds, if it's one of them.
pub fn speed_index(speeds: &[f64], speed: f64) -> Option<usize> {
    speeds
        .iter()
        .position(|&s| (s - speed).abs() <= 1e-9 * speed.abs().max(1.0))
}

/// What one frame took, in ms, and where the page's clock stood.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// The page's attribute.
    pub page: String,
    /// `Page::frame`'s time, and of it the stepping (`stepping`), if the page counts it.
    pub frame_ms: f64,
    pub stepping_ms: Option<f64>,
    pub draw_ms: f64,
    /// The app's whole update: the step, the draw and the shell around them.
    pub update_ms: f64,
    /// eframe's CPU time for the frame before (`cpu_usage`), in ms.
    pub last_cpu_ms: Option<f64>,
    pub clock: Option<(f64, f64)>,
}

/// The frame log: a CSV row a frame, and a row for each mark.
pub struct FrameLog {
    out: BufWriter<File>,
    began: Instant,
    last: Option<Instant>,
    /// The last frame's update (ms), which its CPU time, known a frame later, is less.
    last_update_ms: Option<f64>,
}

const HEADER: &str = "wall_s,kind,page,interval_ms,work_ms,paint_ms,sim_t,speed,step_ms,measure_ms,draw_ms,detail";

impl FrameLog {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let mut out = BufWriter::new(File::create(path)?);
        writeln!(out, "{HEADER}")?;
        Ok(Self {
            out,
            began: Instant::now(),
            last: None,
            last_update_ms: None,
        })
    }

    fn wall(&self) -> f64 {
        self.began.elapsed().as_secs_f64()
    }

    /// A frame's row: its interval from the last, its work and the paint of the frame before.
    pub fn frame(&mut self, f: Frame) {
        let now = Instant::now();
        let interval = self
            .last
            .map(|l| format!("{:.3}", (now - l).as_secs_f64() * 1e3))
            .unwrap_or_default();
        self.last = Some(now);
        let paint = match (f.last_cpu_ms, self.last_update_ms) {
            (Some(cpu), Some(update)) => format!("{:.3}", (cpu - update).max(0.0)),
            _ => String::new(),
        };
        self.last_update_ms = Some(f.update_ms);
        let (sim_t, speed) = f
            .clock
            .map(|(t, s)| (format!("{t:.6}"), format!("{s}")))
            .unwrap_or_default();
        let (step, measure) = match f.stepping_ms {
            Some(s) => (s, format!("{:.3}", (f.frame_ms - s).max(0.0))),
            None => (f.frame_ms, String::new()),
        };
        let wall = self.wall();
        let _ = writeln!(
            self.out,
            "{wall:.6},frame,{},{interval},{:.3},{paint},{sim_t},{speed},{step:.3},{measure},{:.3},",
            f.page, f.update_ms, f.draw_ms
        );
    }

    /// A row of kind `kind` (`input`, `info`) saying `detail`.
    pub fn note(&mut self, kind: &str, detail: &str) {
        let wall = self.wall();
        let detail = detail.replace('"', "'");
        let _ = writeln!(self.out, "{wall:.6},{kind},,,,,,,,,,\"{detail}\"");
    }

    pub fn flush(&mut self) {
        let _ = self.out.flush();
    }
}

/// Where a scenario run is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    /// Scenario `i` is to be set up.
    SetUp(usize),
    /// Settling until `until` (s on the log's clock).
    Settle(usize, f64),
    /// Counting until `until`.
    Count(usize, f64),
    Done,
}

/// What the runner asks of the shell this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Ask {
    /// Nothing: frames go on.
    Nothing,
    /// Set up this scenario: show its page, pick its trial and tab, set its speed, start its run.
    SetUp(Scenario),
    /// Stop the page's run (the scenario's end).
    Stop,
    /// Every scenario has run: close the window.
    Close,
}

/// The scenarios run one after another, each settled, then counted.
pub struct Scenarios {
    list: Vec<Scenario>,
    seconds: f64,
    settle: f64,
    stage: Stage,
    pub log: FrameLog,
}

impl Scenarios {
    /// `list` run for `seconds` each (or a scenario's own, where shorter), settling `settle` s first, logged to
    /// `log`.
    pub fn new(list: Vec<Scenario>, seconds: f64, settle: f64, log: FrameLog) -> Self {
        Self {
            list,
            seconds,
            settle,
            stage: Stage::SetUp(0),
            log,
        }
    }

    pub fn done(&self) -> bool {
        self.stage == Stage::Done
    }

    /// The next thing to do, at the start of a frame.
    pub fn ask(&mut self) -> Ask {
        let now = self.log.wall();
        match self.stage {
            Stage::SetUp(i) if i >= self.list.len() => {
                self.stage = Stage::Done;
                self.log.flush();
                Ask::Close
            }
            Stage::SetUp(i) => {
                self.stage = Stage::Settle(i, now + self.settle);
                Ask::SetUp(self.list[i].clone())
            }
            Stage::Settle(i, until) if now >= until => {
                let s = &self.list[i];
                let counted = s.seconds.map_or(self.seconds, |own| own.min(self.seconds));
                let label = s.label.clone();
                self.log.note("input", &format!("{MARK}start {label}"));
                self.stage = Stage::Count(i, now + counted);
                Ask::Nothing
            }
            Stage::Count(i, until) if now >= until => {
                let label = self.list[i].label.clone();
                self.log.note("input", &format!("{MARK}end {label}"));
                self.log.flush();
                self.stage = Stage::SetUp(i + 1);
                Ask::Stop
            }
            Stage::Done => Ask::Close,
            _ => Ask::Nothing,
        }
    }
}

/// The app's start-up, timed (`--startup <file>`, the Python's `VIB_TUTORIAL_STARTUP_FILE`): once its first frame
/// has been painted (the frame after the first update), the seconds since the process began (`window`) and, if
/// `VIB_TUTORIAL_LAUNCHED_AT` gave the launch's time (Unix seconds), since the launch (`launch`) are written to the
/// file as JSON, and the window closes. The release build's smoke test, and `egui_timings.py --startup`.
pub struct Startup {
    path: std::path::PathBuf,
    began: Instant,
    launched_at: Option<f64>,
    frames: u32,
}

impl Startup {
    pub fn new(path: std::path::PathBuf, began: Instant, launched_at: Option<f64>) -> Self {
        Self {
            path,
            began,
            launched_at,
            frames: 0,
        }
    }

    /// A frame done: whether the first has been painted, its times written.
    pub fn frame(&mut self) -> bool {
        self.frames += 1;
        if self.frames < 2 {
            return false;
        }
        let window = self.began.elapsed().as_secs_f64();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let launch = self.launched_at.map(|at| now - at);
        let mut json = format!("{{\"window\": {window:.4}");
        if let Some(launch) = launch {
            json += &format!(", \"launch\": {launch:.4}");
        }
        json += "}\n";
        if let Err(why) = std::fs::write(&self.path, json) {
            eprintln!("{}: {why}", self.path.display());
        }
        true
    }
}
