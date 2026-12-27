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
//!   its tab, sets its speed, and starts the run; after `SETTLE_S` (the first, `FIRST_SETTLE` times as long) the counted stretch is marked in the log by
//!   rows of kind `input` (the Python's marks, `mac_timings: start <label>` and `end`), and the run stopped after
//!   it. When the last is done, the window closes.
//!
//! - `Overlay` keeps the last `OVERLAY_FRAMES` frames and summarizes them in the window's corner, as the Python's
//!   `frame_stats.Overlay`: shown with `VIB_FRAME_STATS` set (not `0`), and while the scenarios run, so a run can
//!   be watched as it goes.
//!
//! The app runs them with `--timings <scenarios.json> --frames <frames.csv>` (`main.rs`).
//!
//! Working on it: a scenario names its trial and tab as the page does; `tests/timing.rs` checks each one exists,
//! so a renamed trial fails there and not on the Mac.

use std::cell::Cell;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;

/// The second a scenario's run is given to settle before its frames are counted (the Python's `SETTLE_S`).
pub const SETTLE_S: f64 = 1.0;
/// The first scenario settles this many times as long: its window is the app's own start too (the first page
/// built, the fonts, a window going full screen), whose stalls lose a capped frame's time and read as the page's
/// (#922: Simulation, first in the list, ran at 0.93× full screen and at 1× in a window).
pub const FIRST_SETTLE: f64 = 3.0;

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
                let settle = if i == 0 {
                    FIRST_SETTLE * self.settle
                } else {
                    self.settle
                };
                self.stage = Stage::Settle(i, now + settle);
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

/// The frames the overlay summarizes (~2 s at 60 fps, as the Python's `WINDOW`).
pub const OVERLAY_FRAMES: usize = 120;
/// s between the overlay's rewrites, so its numbers can be read.
const OVERLAY_EVERY: f64 = 0.5;
/// A frame is late if its interval is over this many times the window's median (the display's refresh, near
/// enough, as it keeps up).
const LATE: f64 = 1.5;

/// True if `VIB_FRAME_STATS` asks for the overlay: set, and not `0`.
pub fn overlay_asked(value: Option<String>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

struct Timed {
    at: Instant,
    /// ms: since the frame before (None: the first).
    interval: Option<f64>,
    work: f64,
    step: Option<f64>,
    draw: f64,
    /// ms: the frame before's paint (eframe's CPU time less its update), known a frame late.
    paint: Option<f64>,
    clock: Option<(f64, f64)>,
}

/// The frame-rate overlay (`Overlay::frame` each frame, `Overlay::text` to show).
pub struct Overlay {
    frames: VecDeque<Timed>,
    page: String,
    last_update_ms: Option<f64>,
    text: String,
    written: Option<Instant>,
}

impl Default for Overlay {
    fn default() -> Self {
        Self::new()
    }
}

fn median_p95(mut v: Vec<f64>) -> Option<(f64, f64)> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((q * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)];
    Some((at(0.5), at(0.95)))
}

impl Overlay {
    pub fn new() -> Self {
        Self {
            frames: VecDeque::new(),
            page: String::new(),
            last_update_ms: None,
            text: "frame stats: waiting for frames".into(),
            written: None,
        }
    }

    /// One frame: what it took, on which page (a new page starts the window afresh).
    pub fn frame(&mut self, f: &Frame) {
        let now = Instant::now();
        if f.page != self.page {
            self.frames.clear();
            self.page = f.page.clone();
        }
        let interval = self.frames.back().map(|l| (now - l.at).as_secs_f64() * 1e3);
        let paint = match (f.last_cpu_ms, self.last_update_ms) {
            (Some(cpu), Some(update)) => Some((cpu - update).max(0.0)),
            _ => None,
        };
        self.last_update_ms = Some(f.update_ms);
        self.frames.push_back(Timed {
            at: now,
            interval,
            work: f.update_ms,
            step: f.stepping_ms.or(Some(f.frame_ms)),
            draw: f.draw_ms,
            paint,
            clock: f.clock,
        });
        while self.frames.len() > OVERLAY_FRAMES {
            self.frames.pop_front();
        }
        if self.written.is_none_or(|w| (now - w).as_secs_f64() >= OVERLAY_EVERY) {
            self.text = self.summary();
            self.written = Some(now);
        }
    }

    /// The summary as last written.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The summary of the frames kept, worked out now.
    pub fn summary(&self) -> String {
        let intervals: Vec<f64> = self.frames.iter().filter_map(|f| f.interval).collect();
        let Some((interval_med, interval_p95)) = median_p95(intervals.clone()) else {
            return "frame stats: waiting for frames".into();
        };
        let fps = 1e3 * intervals.len() as f64 / intervals.iter().sum::<f64>();
        let late = intervals.iter().filter(|i| **i > LATE * interval_med).count() as f64 / intervals.len() as f64;
        let row =
            |name: &str, v: Vec<f64>| median_p95(v).map(|(m, p)| format!("{name:<6} med {m:6.1}   p95 {p:6.1} ms"));
        let mut lines = vec![
            format!("{}  ·  {} frames", self.page, self.frames.len()),
            format!("fps        {fps:6.1}   interval p95 {interval_p95:6.1} ms"),
        ];
        lines.extend(row("work", self.frames.iter().map(|f| f.work).collect()));
        lines.extend(row("  step", self.frames.iter().filter_map(|f| f.step).collect()));
        lines.extend(row("  draw", self.frames.iter().map(|f| f.draw).collect()));
        lines.extend(row("paint", self.frames.iter().filter_map(|f| f.paint).collect()));
        lines.push(format!("late       {:5.0} % of frames", 100.0 * late));
        let clocks: Vec<(Instant, f64)> = self
            .frames
            .iter()
            .filter_map(|f| f.clock.map(|c| (f.at, c.0)))
            .collect();
        if let (Some(a), Some(b)) = (clocks.first(), clocks.last()) {
            let wall = (b.0 - a.0).as_secs_f64();
            if wall > 0.0 {
                lines.push(format!("sim speed  {:6.2}x real time", (b.1 - a.1) / wall));
            }
        }
        lines.join("\n")
    }
}
