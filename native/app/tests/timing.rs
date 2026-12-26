//! The timing scenarios (`timing`, `scripts/egui_timing_scenarios.json`): each names a page, a Thing to try and a
//! tab the page has, and a speed it offers, and its page keeps a clock that runs once it's set up; and the shell
//! runs a list through, marking each scenario's counted frames in the log, then closes.

use std::path::{Path, PathBuf};

use egui_kittest::Harness;
use vib_app::data;
use vib_app::look;
use vib_app::page;
use vib_app::shell::Shell;
use vib_app::timing::{self, FrameLog, MARK, Scenarios, Startup};

fn scenarios_file() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/egui_timing_scenarios.json")
}

#[test]
fn every_scenario_sets_up_and_runs() {
    let list = timing::read_scenarios(&scenarios_file()).unwrap();
    assert!(!list.is_empty());
    let course: Vec<_> = data::course().into_iter().flat_map(|g| g.pages).collect();
    for s in &list {
        let info = course
            .iter()
            .find(|p| p.attr == s.page)
            .unwrap_or_else(|| panic!("{}: no page {}", s.label, s.page));
        let mut p = page::make(info);
        if let Some(trial) = &s.trial {
            let i = timing::find(&p.trial_names(), trial)
                .unwrap_or_else(|| panic!("{}: no trial {trial:?} on {}", s.label, s.page));
            p.load_trial(i);
        }
        if let Some(tab) = &s.tab {
            let i = timing::find(&p.tab_names(), tab)
                .unwrap_or_else(|| panic!("{}: no tab {tab:?} on {}", s.label, s.page));
            p.set_tab(i);
        }
        if let Some(speed) = s.speed {
            assert!(p.set_speed(speed), "{}: {} has no speed {speed}×", s.label, s.page);
        }
        assert!(p.has_motion(), "{}: {} has no motion to time", s.label, s.page);
        p.set_running(true);
        let (before, asked) = p
            .sim_clock()
            .unwrap_or_else(|| panic!("{}: {} keeps no clock", s.label, s.page));
        if let Some(speed) = s.speed {
            assert_eq!(asked, speed, "{}", s.label);
        }
        for _ in 0..3 {
            p.frame(0.02);
        }
        let (after, _) = p.sim_clock().unwrap();
        assert!(after > before, "{}: the clock stood at {before} s", s.label);
    }
}

#[test]
fn the_shell_runs_the_scenarios_through_and_closes() {
    let dir = std::env::temp_dir().join(format!("vib-timing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let frames = dir.join("frames.csv");
    let list: Vec<_> = timing::read_scenarios(&scenarios_file())
        .unwrap()
        .into_iter()
        .filter(|s| s.page == "sdof_page" || s.page == "random_page")
        .take(2)
        .collect();
    assert_eq!(list.len(), 2);
    let labels: Vec<String> = list.iter().map(|s| s.label.clone()).collect();
    let log = FrameLog::create(&frames).unwrap();
    let scenarios = Scenarios::new(list, 0.05, 0.0, log);
    let mut h = Harness::builder().with_size([1440.0, 900.0]).build_eframe(move |cc| {
        look::install_fonts(&cc.egui_ctx);
        let mut shell = Shell::new(None, Box::new(|_| {}));
        shell.time(scenarios);
        shell
    });
    for _ in 0..400 {
        h.step();
        if h.state().timed() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(h.state().timed(), "the scenarios didn't finish");
    // each page with the room the Python's window gives it, and the frame rate shown as it runs (#910)
    assert!(
        !h.state().list_shown(),
        "a timing run opens with the pages panel folded"
    );
    let stats = h.state().frame_stats().expect("a timing run shows the frame stats");
    assert!(stats.contains("fps") && stats.contains("work"), "{stats}");
    let log = std::fs::read_to_string(&frames).unwrap();
    let mut lines = log.lines();
    assert_eq!(
        lines.next(),
        Some("wall_s,kind,page,interval_ms,work_ms,paint_ms,sim_t,speed,step_ms,measure_ms,draw_ms,detail")
    );
    let rows: Vec<&str> = lines.collect();
    for label in &labels {
        let start = rows
            .iter()
            .position(|r| r.contains(&format!("{MARK}start {label}")))
            .unwrap_or_else(|| panic!("no start for {label}"));
        let end = rows
            .iter()
            .position(|r| r.contains(&format!("{MARK}end {label}")))
            .unwrap_or_else(|| panic!("no end for {label}"));
        let counted: Vec<&&str> = rows[start..end].iter().filter(|r| r.contains(",frame,")).collect();
        assert!(!counted.is_empty(), "{label}: no frames counted");
        // A live page's frames carry its clock and speed.
        let cells: Vec<&str> = counted[0].split(',').collect();
        assert!(cells[6].parse::<f64>().is_ok(), "{label}: no sim_t in {}", counted[0]);
        assert!(cells[7].parse::<f64>().is_ok(), "{label}: no speed in {}", counted[0]);
        // Both pages count their stepping, so the frame splits into step, measure and draw.
        for (i, name) in [(8, "step"), (9, "measure"), (10, "draw")] {
            assert!(cells[i].parse::<f64>().is_ok(), "{label}: no {name} in {}", counted[0]);
        }
    }
    assert!(!log.contains("failed "), "a scenario failed to set up:\n{log}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_start_up_is_written_once_the_first_frame_is_painted() {
    let dir = std::env::temp_dir().join(format!("vib-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("startup.json");
    let mut startup = Startup::new(path.clone(), std::time::Instant::now(), Some(0.0));
    assert!(!startup.frame(), "the first update isn't painted yet");
    assert!(!path.exists());
    assert!(startup.frame());
    let written: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(written["window"].as_f64().unwrap() >= 0.0);
    assert!(
        written["launch"].as_f64().unwrap() > 1e9,
        "since the Unix epoch, as launched at 0"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_frame_stats_overlay_is_asked_for_as_the_pythons_is() {
    assert!(!timing::overlay_asked(None));
    assert!(!timing::overlay_asked(Some(String::new())));
    assert!(!timing::overlay_asked(Some("0".into())));
    assert!(timing::overlay_asked(Some("1".into())));
    assert!(timing::overlay_asked(Some("frames.csv".into())));
    // not asked for, the app shows none
    assert!(Shell::new(None, Box::new(|_| {})).frame_stats().is_none());
}

#[test]
fn the_overlay_summarizes_the_last_frames_of_the_page_showing() {
    let mut o = timing::Overlay::new();
    assert!(o.summary().contains("waiting"));
    for k in 0..10 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        o.frame(&timing::Frame {
            page: "sdof_page".into(),
            frame_ms: 1.0,
            stepping_ms: Some(0.5),
            draw_ms: 2.0,
            update_ms: 3.0,
            last_cpu_ms: Some(4.0),
            clock: Some((0.01 * k as f64, 1.0)),
        });
    }
    let s = o.summary();
    assert!(s.starts_with("sdof_page  ·  10 frames"), "{s}");
    for part in [
        "fps",
        "work   med    3.0",
        "  step med    0.5",
        "  draw med    2.0",
        "paint  med    1.0",
        "late",
        "sim speed",
    ] {
        assert!(s.contains(part), "no {part:?} in\n{s}");
    }
    // another page starts the window afresh
    o.frame(&timing::Frame {
        page: "random_page".into(),
        ..Default::default()
    });
    assert!(o.summary().contains("waiting"));
}
