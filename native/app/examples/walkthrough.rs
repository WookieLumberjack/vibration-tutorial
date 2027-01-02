//! A walkthrough of the whole course, page by page in its order, as a reader on their own meets it (#950 A11):
//! pictures to look at and the facts a machine can check, for a person's checklist.
//!
//! ```text
//! cargo run -p vib-app --example walkthrough -- <folder> [attr ...]
//! ```
//!
//! For each page (or those named), a fresh shell in a headless harness, drawn through wgpu:
//!
//! - `NN_<attr>_open.png`: its first show, the course list and the first-visit strip as a new reader sees them, at
//!   1440 × 900 (1280 × 800 when built with `WALK_1280` set), and `NN_<attr>_open1280.png` at 1280 × 800;
//! - `NN_<attr>_tK.png`: each Thing to try picked, run on `RUN_S` of simulated time, paused;
//! - `NN_<attr>_tab<name>.png`: each tab, after the last trial;
//! - `NN_<attr>_practice.png`: its first practice problem asked;
//!
//! and a line each in `<folder>/report.md`: whether it opened at rest, its trials and tabs, the texts it showed that
//! read as a fault (NaN, inf, a formatting placeholder), and whether Defaults put it back at rest with no trial
//! picked. `WALK_OPEN_ONLY=1` takes the opening shots only. A panic in a page is caught and reported, and the walk goes on.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT;
use vib_app::look;
use vib_app::shell::Shell;

const BIG: [f32; 2] = match option_env!("WALK_1280") {
    Some(_) => [1280.0, 800.0],
    None => [1440.0, 900.0],
};
const SMALL: [f32; 2] = [1280.0, 800.0];
const RUN_S: f64 = 4.0;
const SETTLE: usize = 6;

fn harness(size: [f32; 2]) -> Harness<'static, Shell> {
    let mut h = Harness::builder().with_size(size).wgpu().build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    h
}

fn save(h: &mut Harness<'static, Shell>, out: &Path, name: &str) -> Result<(), String> {
    h.run_steps(SETTLE);
    let image = h.render()?;
    image
        .save(out.join(format!("{name}.png")))
        .map_err(|e| format!("{name}: {e}"))
}

/// Every text a screen reader would read.
fn texts(h: &Harness<'static, Shell>) -> Vec<String> {
    let mut out = Vec::new();
    for node in h.root().children_recursive() {
        let n = node.accesskit_node();
        if n.role() == egui::accesskit::Role::TextRun {
            continue;
        }
        for text in [n.label(), n.value()].into_iter().flatten() {
            if !text.trim().is_empty() {
                out.push(text.to_string());
            }
        }
    }
    out
}

/// The texts that read as a fault.
fn faults(texts: &[String]) -> Vec<String> {
    let bad = |t: &str| {
        let words: Vec<&str> = t
            .split(|c: char| !c.is_alphanumeric() && c != '{' && c != '}')
            .collect();
        words
            .iter()
            .any(|w| *w == "NaN" || *w == "nan" || *w == "inf" || *w == "NaN%")
            || t.contains("{}")
            || t.contains("{:")
    };
    let mut out: Vec<String> = texts.iter().filter(|t| bad(t)).cloned().collect();
    out.sort();
    out.dedup();
    out
}

fn walk(n: usize, attr: &str, out: &Path, report: &mut String) -> Result<(), String> {
    let stem = format!("{n:02}_{attr}");
    // its first show, as a new reader sees it
    let mut h = harness(BIG);
    h.state_mut().show(attr);
    save(&mut h, out, &format!("{stem}_open"))?;
    let open_texts = texts(&h);
    let page = h.state_mut().page_mut();
    let (motion, running, started) = (page.has_motion(), page.running(), page.started());
    let trials = page.trial_names();
    let tabs = page.tab_names();
    let _ = writeln!(
        report,
        "\n## {n:02} {attr}\n\n- opens: motion {motion}, running {running}, started {started}\n- trials ({}): {}\n- tabs ({}): {}",
        trials.len(),
        trials.join(" | "),
        tabs.len(),
        tabs.join(" | ")
    );
    let mut bad = faults(&open_texts);
    let mut small = harness(SMALL);
    small.state_mut().hide_first_visits();
    small.state_mut().show(attr);
    save(&mut small, out, &format!("{stem}_open1280"))?;
    drop(small);

    if std::env::var_os("WALK_OPEN_ONLY").is_some() {
        return Ok(()); // the opening shots only
    }
    h.state_mut().hide_first_visits();
    for (k, name) in trials.iter().enumerate() {
        let page = h.state_mut().page_mut();
        page.load_trial(k);
        if let Some(b) = page.trial_box() {
            b.picked = Some(k);
        }
        if page.has_motion() && !page.running() {
            page.set_running(true);
        }
        page.step(RUN_S);
        if page.running() {
            page.set_running(false);
        }
        save(&mut h, out, &format!("{stem}_t{k}"))?;
        for f in faults(&texts(&h)) {
            bad.push(format!("after \"{name}\": {f}"));
        }
    }
    for (t, name) in tabs.iter().enumerate() {
        h.state_mut().page_mut().set_tab(t);
        let short: String = name.chars().filter(|c| c.is_alphanumeric()).take(12).collect();
        save(&mut h, out, &format!("{stem}_tab{t}{short}"))?;
        for f in faults(&texts(&h)) {
            bad.push(format!("on tab \"{name}\": {f}"));
        }
    }
    let page = h.state_mut().page_mut();
    page.defaults();
    let back = (page.running(), page.started(), page.trial_box().and_then(|b| b.picked));
    let _ = writeln!(
        report,
        "- Defaults: running {}, started {}, trial picked {:?}",
        back.0, back.1, back.2
    );
    if let Some((problems, _)) = vib_app::practice::problems(attr) {
        let _ = writeln!(report, "- problems: {}", problems.len());
        if let Some(p) = problems.first() {
            let key = p.key.clone();
            let shell = h.state_mut();
            shell.practice().open = true;
            shell.practice().show_problem(attr, &key, Some(1));
            save(&mut h, out, &format!("{stem}_practice"))?;
        }
    } else {
        let _ = writeln!(report, "- problems: none");
    }
    bad.sort();
    bad.dedup();
    if bad.is_empty() {
        let _ = writeln!(report, "- faults: none");
    } else {
        let _ = writeln!(report, "- faults:");
        for b in bad {
            let _ = writeln!(report, "  - {b}");
        }
    }
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next().map(PathBuf::from) else {
        eprintln!("usage: walkthrough <folder> [attr ...]");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&out).expect("the folder made");
    let only: Vec<String> = args.collect();
    let order: Vec<String> = vib_app::data::course()
        .iter()
        .flat_map(|g| g.pages.iter().map(|p| p.attr.clone()))
        .collect();
    let mut report = String::from("# Walkthrough\n");
    for (i, attr) in order.iter().enumerate() {
        if !only.is_empty() && !only.contains(attr) {
            continue;
        }
        eprintln!("{:02} {attr}", i + 1);
        let mut part = String::new();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk(i + 1, attr, &out, &mut part))) {
            Ok(Ok(())) => {}
            Ok(Err(why)) => {
                let _ = writeln!(part, "- ERROR: {why}");
            }
            Err(_) => {
                let _ = writeln!(part, "- PANIC (printed above)");
            }
        }
        report.push_str(&part);
        std::fs::write(out.join("report.md"), &report).expect("the report written");
    }
}
