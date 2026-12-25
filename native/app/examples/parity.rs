//! The parity check's egui side (`scripts/parity.py` runs it): a ported page put in a state the Python page is put
//! in too, then a screenshot of it and the texts it shows.
//!
//! `cargo run --release -p vib-app --example parity -- <page> <trial> <seconds> <tab> <theme> <png> <texts>`:
//! page `<page>` (its attribute), the course list folded, in theme `<theme>`; trial `<trial>` loaded as the Python
//! page's `load_trial` loads it (-1: none, as it opened), run on by `<seconds>` s of simulated time as the Python
//! page's `step` runs it (`Page::step`), then paused; tab `<tab>` showing. `<page>` "placeholder": a page not ported
//! (every page is), the shell's own texts.
//!
//! - `<texts>`, JSON: every text a screen reader reads (AccessKit's labels and values, from a headless run through
//!   egui_kittest) and the painted ones (`shown`: plots' axes and series, the body's labels).
//! - `<png>`: the window at 1280×800 (it opens one, so it needs a display: `xvfb-run` on a headless machine),
//!   written as a binary PPM, which the script converts.

use std::path::PathBuf;

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT;
use vib_app::look;
use vib_app::shell::Shell;

const SIZE: [f32; 2] = [1280.0, 800.0];
const PLACEHOLDER: &str = "placeholder"; // `<page>` for a page not ported: the shell's own texts

struct State {
    page: String,
    trial: i64,
    seconds: f64,
    tab: usize,
    theme: String,
}

impl State {
    /// The shell put in this state.
    fn apply(&self, shell: &mut Shell) {
        shell.set_list(false);
        shell.set_theme(&self.theme);
        if self.page == PLACEHOLDER {
            // every page is ported: the last page's place given a placeholder, for the shell's own texts
            let info = vib_app::data::course().last().unwrap().pages.last().unwrap().clone();
            let attr = info.attr.clone();
            shell.set_page(&attr, Box::new(vib_app::page::Unported { info }));
            shell.show(&attr);
            return;
        }
        shell.show(&self.page);
        let page = shell.page_mut();
        if self.trial >= 0 {
            page.load_trial(self.trial as usize);
        }
        page.step(self.seconds);
        page.set_running(false);
        page.set_tab(self.tab);
    }
}

fn quiet() -> vib_app::shell::Opener {
    Box::new(|_| {})
}

/// The texts the page shows: AccessKit's, then the painted ones, from a headless run.
fn texts(state: &State) -> Vec<String> {
    let mut h = Harness::builder().with_size(SIZE).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, quiet())
    });
    h.run_steps(2);
    state.apply(h.state_mut());
    h.run_steps(3);
    vib_app::shown::start();
    h.run_steps(1);
    let painted = vib_app::shown::take();
    let mut out = Vec::new();
    for node in h.root().children_recursive() {
        let n = node.accesskit_node();
        if n.role() == egui::accesskit::Role::TextRun {
            continue; // a wrapped label's line: the label has the whole text
        }
        for text in [n.label(), n.value()].into_iter().flatten() {
            if !text.trim().is_empty() {
                out.push(text.to_string());
            }
        }
    }
    out.extend(painted);
    out
}

/// The window, shown in the state, screenshot on its ninth frame.
struct Shot {
    shell: Shell,
    state: State,
    out: PathBuf,
    frame: usize,
}

impl eframe::App for Shot {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if self.frame == 2 {
            self.state.apply(&mut self.shell);
        }
        eframe::App::ui(&mut self.shell, ui, frame);
        let ctx = ui.ctx().clone();
        if self.frame == 8 {
            let (out, done) = (self.out.clone(), ctx.clone());
            let write = egui::ScreenshotCallback::new(move |image| {
                let mut ppm = format!("P6\n{} {}\n255\n", image.resolution()[0], image.resolution()[1]).into_bytes();
                for p in image.pixels() {
                    ppm.extend([p.r(), p.g(), p.b()]);
                }
                std::fs::write(&out, ppm).expect("the screenshot written");
                done.send_viewport_cmd(egui::ViewportCommand::Close);
                done.request_repaint();
            });
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(write));
        }
        self.frame += 1;
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 7, "page trial seconds tab theme png texts");
    let state = || State {
        page: args[0].clone(),
        trial: args[1].parse().expect("a trial's index, or -1"),
        seconds: args[2].parse().expect("seconds"),
        tab: args[3].parse().expect("a tab's index"),
        theme: args[4].clone(),
    };
    let found = texts(&state());
    std::fs::write(&args[6], serde_json::to_string_pretty(&found).unwrap()).expect("the texts written");
    let out = PathBuf::from(&args[5]);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Vibration tutorial (parity)")
            .with_inner_size(SIZE),
        ..Default::default()
    };
    let state = state();
    eframe::run_native(
        "Vibration tutorial (parity)",
        options,
        Box::new(move |cc| {
            look::install_fonts(&cc.egui_ctx);
            Ok(Box::new(Shot {
                shell: Shell::new(None, quiet()),
                state,
                out,
                frame: 0,
            }))
        }),
    )
}
