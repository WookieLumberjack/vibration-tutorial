//! The egui app, natively: `cargo run --release -p vib-app` (in `native/`). The notes open from the folder
//! `VIB_NOTES` names, or `notes/` beside the executable: `cargo run -p vib-notes -- <folder>` writes
//! them. The app serves them to the browser on the loopback address (`notes_server`), so their goals' links come
//! back to it.
//!
//! `--timings <scenarios.json> --frames <frames.csv>` runs the timing scenarios and logs every frame (`timing`;
//! `scripts/egui_timings.py` passes these), with `--seconds <s>` of frames counted each (8), `--settle <s>` before
//! (1), `--size <W>x<H>` (1440x900, as the Python's) and `--theme <name>` (Light).
//!
//! The theme, the pages seen and the problems solved are kept between runs (`settings`); the timing runs keep
//! nothing.
//!
//! `--no-notes-server` opens the notes as files for this run, without the server (as `"serve_notes": false` in the
//! settings does for every run).
//!
//! `--startup <file.json>` times the start-up and closes once the first frame is painted (`timing::Startup`): the
//! release build's smoke test.

// No console window behind the app on Windows, in a release build (a debug build keeps it, for its messages).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::time::Instant;

use vib_app::settings::Settings;
use vib_app::timing::{self, FrameLog, Scenarios};
use vib_app::{look, shell::Shell};

/// What the command line asks: the timing run or the start-up timed, if either.
struct Timing {
    startup: Option<PathBuf>,
    scenarios: PathBuf,
    frames: PathBuf,
    seconds: f64,
    settle: f64,
    size: [f32; 2],
    theme: String,
}

/// Whether the command line turns the notes server off for this run.
const NO_NOTES_SERVER: &str = "--no-notes-server";

fn timing_args() -> Result<Option<Timing>, String> {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != NO_NOTES_SERVER).collect();
    if args.is_empty() {
        return Ok(None);
    }
    let mut t = Timing {
        startup: None,
        scenarios: PathBuf::new(),
        frames: PathBuf::from("frames.csv"),
        seconds: 8.0,
        settle: timing::SETTLE_S,
        size: [1440.0, 900.0],
        theme: "Light".into(),
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        let number = |v: &str| v.parse::<f64>().map_err(|e| format!("{flag} {v}: {e}"));
        match flag.as_str() {
            "--timings" => t.scenarios = PathBuf::from(value),
            "--startup" => t.startup = Some(PathBuf::from(value)),
            "--frames" => t.frames = PathBuf::from(value),
            "--seconds" => t.seconds = number(value)?,
            "--settle" => t.settle = number(value)?,
            "--theme" => t.theme = value.clone(),
            "--size" => {
                let (w, h) = value.split_once('x').ok_or(format!("--size {value}: not WxH"))?;
                t.size = [number(w)? as f32, number(h)? as f32];
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if t.scenarios.as_os_str().is_empty() && t.startup.is_none() {
        return Err("--timings <scenarios.json> or --startup <file.json> is needed".into());
    }
    Ok(Some(t))
}

fn notes_folder() -> Option<PathBuf> {
    let folder = std::env::var_os("VIB_NOTES").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        Some(exe.parent()?.join("notes"))
    })?;
    folder.is_dir().then(|| dunce::canonicalize(&folder).unwrap_or(folder))
}

/// The smallest the window goes (#950 B7, U-5): the course list, a page's side pane and room for its plots.
const MIN_SIZE: [f32; 2] = [960.0, 600.0];
/// eframe's file beside the settings, holding only the window's place (`persist_window`).
const WINDOW_FILE: &str = "window.ron";

fn main() -> eframe::Result {
    let began = Instant::now();
    vib_app::crash::install(); // a panic leaves a report, and on Windows says so (#950 A3-10)
    let timing = match timing_args() {
        Ok(t) => t,
        Err(why) => {
            eprintln!("vib-tutorial-egui: {why}");
            std::process::exit(2);
        }
    };
    let startup = timing.as_ref().and_then(|t| t.startup.clone()).map(|path| {
        let launched_at = std::env::var("VIB_TUTORIAL_LAUNCHED_AT")
            .ok()
            .and_then(|v| v.parse().ok());
        timing::Startup::new(path, began, launched_at)
    });
    let run = match &timing {
        Some(t) if !t.scenarios.as_os_str().is_empty() => {
            let list = timing::read_scenarios(&t.scenarios).unwrap_or_else(|why| {
                eprintln!("vib-tutorial-egui: {why}");
                std::process::exit(2);
            });
            let log = FrameLog::create(&t.frames).unwrap_or_else(|why| {
                eprintln!("vib-tutorial-egui: {}: {why}", t.frames.display());
                std::process::exit(2);
            });
            Some((Scenarios::new(list, t.seconds, t.settle, log), t.theme.clone()))
        }
        _ => None,
    };
    // the reader's settings, read before the window opens so it opens where it closed (the timing runs keep none)
    let settings = (run.is_none() && startup.is_none()).then(Settings::user);
    // the notes served on the loopback address unless the settings or the command line turn it off
    let serve =
        settings.as_ref().is_some_and(|s| s.saved().serve_notes.0) && !std::env::args().any(|a| a == NO_NOTES_SERVER);
    // The window's place is eframe's to keep (`window.ron` beside the settings, #1073 DST-2): it stores the
    // corner in the platform's pixels with the scale it was saved at, and on the next run moves the window back
    // onto a monitor if the one it was on has gone (a window kept where no monitor is stays invisible on Windows).
    // It restores the size in points at the zoom the window opens at, so the window opens at the kept Size, or a
    // 1500 px window at 150 % would come back 1000 px (#950 U3-1). A file from before keeps its size (at 100 %),
    // not its corner.
    let place_file = settings
        .as_ref()
        .and_then(|s| s.path())
        .map(|p| p.with_file_name(WINDOW_FILE));
    let zoom = settings
        .as_ref()
        .and_then(|s| s.saved().size)
        .filter(|p| (vib_app::shell::MIN_PERCENT..=vib_app::shell::MAX_PERCENT).contains(p))
        .map_or(1.0, |p| p as f32 / 100.0);
    let before = settings
        .as_ref()
        .filter(|_| place_file.as_ref().is_some_and(|f| !f.exists()))
        .and_then(|s| s.saved().window)
        .filter(|p| p.width >= MIN_SIZE[0] && p.height >= MIN_SIZE[1] && p.width <= 16_384.0 && p.height <= 16_384.0);
    let size = timing
        .as_ref()
        .map(|t| t.size)
        .or(before.map(|p| [p.width, p.height]))
        .unwrap_or([1280.0, 800.0]);
    let viewport = eframe::egui::ViewportBuilder::default()
        .with_title(format!("Vibration tutorial {}", env!("CARGO_PKG_VERSION")))
        .with_inner_size([size[0] / zoom, size[1] / zoom])
        .with_min_inner_size([MIN_SIZE[0] / zoom, MIN_SIZE[1] / zoom])
        .with_icon(std::sync::Arc::new(vib_app::icon::icon()));
    let mut options = eframe::NativeOptions {
        viewport,
        persist_window: place_file.is_some(),
        // the timing runs keep nothing: a file never written (nothing is set in it, so eframe never saves it)
        persistence_path: Some(
            place_file
                .clone()
                .unwrap_or_else(|| std::env::temp_dir().join(WINDOW_FILE)),
        ),
        ..Default::default()
    };
    let egui_ctx = eframe::egui::Context::default();
    egui_ctx.options_mut(|o| o.zoom_factor = zoom);
    // macOS full screen (its own Space) kept every other refresh at wgpu's 2 frames queued: 30 fps on a 60 Hz display
    // with 2 ms of work a frame (a Mac run, #950 P3-1); at 3 it holds 60, windowed or full, and keeps vsync
    if cfg!(target_os = "macos") {
        options.wgpu_options.surface.desired_maximum_frame_latency = Some(3);
    }
    surface_from_env(&mut options.wgpu_options.surface);
    let result = eframe::run_native_ext(
        "Vibration tutorial",
        options,
        Some(egui_ctx),
        Box::new(move |cc| {
            look::install_fonts(&cc.egui_ctx);
            let open: vib_app::shell::Opener = Box::new(vib_app::notes_link::open);
            let mut shell = Shell::new(notes_folder(), open);
            if let Some(settings) = settings {
                shell = shell.with_settings(settings); // the timing runs keep nothing
                if serve {
                    let ctx = cc.egui_ctx.clone();
                    shell.serve_notes(move || ctx.request_repaint()); // a goal's Try it in the notes comes back here
                }
            }
            if let Some((scenarios, theme)) = run {
                shell.set_theme(&theme);
                shell.time(scenarios);
            }
            if let Some(startup) = startup {
                shell.time_startup(startup);
            }
            Ok(Box::new(shell))
        }),
    );
    if let Err(why) = &result {
        vib_app::crash::tell(&format!("The window couldn't open: {why}"));
    }
    result
}

/// How frames are presented, for trying the frame pacing on a platform (#950 P3-1: wgpu on macOS ran at 30 fps in full
/// screen): `VIB_PRESENT` = `vsync` (the default, wgpu's AutoVsync), `fifo`, `novsync` or `immediate`, and
/// `VIB_FRAME_LATENCY` = the frames the display may queue (3 on macOS, else wgpu's 2). Unset, the defaults.
fn surface_from_env(surface: &mut eframe::egui_wgpu::SurfaceConfig) {
    use eframe::wgpu::PresentMode;
    if let Ok(mode) = std::env::var("VIB_PRESENT") {
        surface.present_mode = match mode.as_str() {
            "fifo" => PresentMode::Fifo,
            "novsync" => PresentMode::AutoNoVsync,
            "immediate" => PresentMode::Immediate,
            _ => PresentMode::AutoVsync,
        };
    }
    if let Some(n) = std::env::var("VIB_FRAME_LATENCY").ok().and_then(|n| n.parse().ok()) {
        surface.desired_maximum_frame_latency = Some(n);
    }
    if std::env::var_os("VIB_PRESENT").is_some() || std::env::var_os("VIB_FRAME_LATENCY").is_some() {
        eprintln!(
            "vib-tutorial-egui: presenting {:?}, frame latency {:?}",
            surface.present_mode, surface.desired_maximum_frame_latency
        );
    }
}
