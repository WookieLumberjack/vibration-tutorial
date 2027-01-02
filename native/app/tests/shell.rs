//! The shell, run headless and read through AccessKit as a screen reader reads it (egui_kittest): the course's
//! pages in order, moving through them by button and key, the run bar driving a page's motion, the themes, the
//! notes, and every control named.

use std::cell::RefCell;
use std::rc::Rc;

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::data::{self, ThemeData};
use vib_app::look;
use vib_app::page::Page;
use vib_app::shell::{Opener, Shell};

fn harness(notes: Option<std::path::PathBuf>, opener: Opener) -> Harness<'static, Shell> {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(move |cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(notes, opener)
    });
    h.state_mut().set_list(true); // the list shown, as a reader who opened it (a 1280 px window starts it folded)
    h.run();
    h
}

fn quiet() -> Opener {
    Box::new(|_| {})
}

fn place(h: &Harness<'_, Shell>) -> String {
    let n = data::course().iter().map(|g| g.pages.len()).sum::<usize>();
    let i = h
        .state()
        .order()
        .iter()
        .position(|p| p.attr == h.state().current().attr)
        .unwrap();
    format!("{} / {n}", i + 1)
}

#[test]
fn the_pages_are_the_courses_in_order() {
    let mut h = harness(None, quiet());
    let groups = data::course();
    let attrs: Vec<&str> = groups
        .iter()
        .flat_map(|g| g.pages.iter().map(|p| p.attr.as_str()))
        .collect();
    let shown: Vec<&str> = h.state().order().iter().map(|p| p.attr.as_str()).collect();
    assert_eq!(shown, attrs);
    assert_eq!(attrs[0], "sdof_page");
    for g in &groups {
        h.get_by_label(&g.name);
    }
    // The first group is open on its first page.
    for p in &groups[0].pages {
        assert!(
            !h.get_all_by_label(&p.title).collect::<Vec<_>>().is_empty(),
            "{}",
            p.title
        );
    }
    h.get_by_label(&place(&h));
    // Every page up to the Environments group's second is ported; its third isn't yet.
    h.get_by_label("Mass m:");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Kind:");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("What shakes");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Switch the wave on");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("System:");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Coupling k₂:");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("State-space mode 2");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Spun about");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Number of masses");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The FRF matrix: each force to each response");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The six modes");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The two subsystems and their coupling");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The substructures and their interfaces");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The mass as scheme A steps it");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The continuum and its mesh");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The frame on its grid");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The body on its spring and damper, an accelerometer on it");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The chain, shaken as it runs");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The top in 3D");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The drive train, turning: drag a disk up or down to twist it");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The rotor, whirling");
    h.get_by_label("Amplitude against Speed");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Damping ratio ζ against Speed");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("Journal A in its bearing");
    h.get_by_label("Up against Sideways");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("r against z");
    h.get_by_label("The whirl shape along the shaft");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The machine, turning: press the casing to knock it");
    h.get_by_label("Accelerometer against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The chain under test");
    h.get_by_label("Coherence against Frequency");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The chain under test");
    h.get_by_label("Singular value against Frequency");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The bearing end on");
    h.get_by_label("1X amplitude against Speed");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The model, to handle as it runs");
    h.get_by_label("MAC: test against model shapes");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The chain under its operating force, its sensors marked");
    h.get_by_label("Mode (largest 1) against Mass");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The bladed disk, running under its engine-order force");
    h.get_by_label("Response / tuned against Blade");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The shaking table, the building and the row of oscillators on it");
    h.get_by_label(FORCES_NAME_SHOCK);
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The car driving over the road");
    h.get_by_label("Height against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label("The bracket and its payload, shaken as it runs");
    h.get_by_label("Root stress against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label(vib_app::acoustics_page::PANEL_NAME);
    h.get_by_label("Velocity against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label(vib_app::duffing_page::BODY_NAME);
    h.get_by_label("Displacement x against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label(vib_app::fluid_drawn::NAME);
    h.get_by_label("Displacement x against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label(vib_app::self_drawn::NAME);
    h.get_by_label("Block's x against Time");
    h.get_by_label("Next").click();
    h.run();
    h.get_by_label(vib_app::control_page::CHAIN_NAME);
    h.get_by_label("Push u against Time (s)");
    assert!(
        h.query_by_label_contains("isn't in this build").is_none(),
        "every page ported"
    );
}

#[test]
fn the_buttons_and_keys_move_through_the_course() {
    let mut h = harness(None, quiet());
    let groups = data::course();
    assert!(h.get_by_label("Previous").accesskit_node().is_disabled());
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state().current().attr, groups[0].pages[1].attr);
    h.get_by_label(&place(&h));
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageDown);
    h.run();
    assert_eq!(h.state().current().attr, groups[0].pages[2].attr);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageUp);
    h.run();
    assert_eq!(h.state().current().attr, groups[0].pages[1].attr);
    // The next group opens on its first page, and coming back finds the page this one last showed.
    h.key_press_modifiers(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::PageDown);
    h.run();
    assert_eq!(h.state().current().attr, groups[1].pages[0].attr);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Num1);
    h.run();
    assert_eq!(h.state().current().attr, groups[0].pages[1].attr);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Num3);
    h.run();
    assert_eq!(h.state().current().attr, groups[2].pages[0].attr);
    // A page picked in the list.
    let last = &groups[2].pages[groups[2].pages.len() - 1];
    h.get_by_label(&last.title).click();
    h.run();
    assert_eq!(h.state().current().attr, last.attr);
    h.get_by_label(&place(&h));
}

/// A page with motion, its state shared with the test.
#[derive(Default)]
struct Motion {
    running: bool,
    t: f64,
    resets: usize,
}

struct Moving(Rc<RefCell<Motion>>);

impl Page for Moving {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.0.borrow().running
    }

    fn set_running(&mut self, on: bool) {
        self.0.borrow_mut().running = on;
    }

    fn started(&self) -> bool {
        self.0.borrow().t > 0.0
    }

    fn reset(&mut self) {
        let mut m = self.0.borrow_mut();
        *m = Motion {
            resets: m.resets + 1,
            ..Motion::default()
        };
    }

    fn frame(&mut self, dt: f64) {
        let mut m = self.0.borrow_mut();
        if m.running {
            m.t += dt;
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _theme: &ThemeData) {
        ui.label(format!("t = {:.3} s", self.0.borrow().t));
    }
}

#[test]
fn a_window_too_narrow_for_the_list_and_the_page_starts_it_folded() {
    // #1073 UX-1: at the 1280 px the app opens at, the list left the page 1050 px, and a dozen pages clipped their
    // drawings; it shows from 1280 + its 230 px up, and the reader's own Pages wins over the width after
    for (width, shown) in [(1280.0, false), (1509.0, false), (1510.0, true), (1920.0, true)] {
        let mut h = Harness::builder().with_size([width, 800.0]).build_eframe(|cc| {
            look::install_fonts(&cc.egui_ctx);
            Shell::new(None, Box::new(|_| {}))
        });
        h.run();
        assert_eq!(h.state().list_shown(), shown, "{width} px");
        assert_eq!(vib_app::shell::list_fits(width), shown);
        if !shown {
            h.get_by_label("Pages").click();
            h.run_steps(3);
            assert!(h.state().list_shown(), "{width} px: shown by hand, it stays");
        }
    }
}

#[test]
fn pages_folds_the_course_list_away_and_back() {
    let mut h = harness(None, quiet());
    let groups = data::course();
    let named = |h: &Harness<'_, Shell>, text: &str| h.query_all_by_label(text).count();
    let first = format!("{}: {}", groups[0].name, groups[0].pages[0].title);
    assert_eq!(named(&h, &groups[1].name), 1, "the list shows at first");
    assert_eq!(named(&h, &first), 0);
    h.get_by_label("Pages").click();
    h.run();
    assert_eq!(named(&h, &groups[1].name), 0, "the list folded away");
    h.get_by_label(&first);
    // The keys still move through the course, and the run bar follows.
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageDown);
    h.run();
    h.get_by_label(&format!("{}: {}", groups[0].name, groups[0].pages[1].title));
    h.get_by_label("Pages").click();
    h.run();
    assert_eq!(named(&h, &groups[1].name), 1, "the list back");
    assert_eq!(h.state().current().attr, groups[0].pages[1].attr);
}

const FORCES_NAME_SHOCK: &str = vib_app::shock_page::FORCES_NAME;

/// A placeholder, as a page not ported would be (every page is now): the last page's place given one.
#[test]
fn a_plots_right_click_menu_copies_its_csv_and_holds_its_curves() {
    // #950 A4: the Python's plot_export menu, on Single oscillator's strip, running
    let mut h = harness(None, quiet());
    h.key_press(egui::Key::Space);
    h.run_steps(20);
    let plot = "Displacement x against Time";
    h.get_by_label(plot).click_secondary();
    h.run_steps(2);
    for item in [
        "Save data as CSV",
        "Save image as PNG",
        "Hold these curves",
        "Clear held curves",
    ] {
        h.get_by_label(item);
    }
    h.get_by_label("Copy data as CSV").click();
    let mut copied = None;
    for _ in 0..4 {
        h.step();
        for c in &h.output().platform_output.commands {
            if let egui::OutputCommand::CopyText(text) = c {
                copied = Some(text.clone());
            }
        }
    }
    let copied = copied.expect("the CSV copied");
    let mut lines = copied.lines();
    let header = lines.next().unwrap();
    assert!(header.starts_with("Time (s),\"Displacement x (m), "), "{header}");
    assert!(lines.count() > 5, "a row a sample");
    assert!(!vib_app::plots::any_held());
    h.get_by_label(plot).click_secondary();
    h.run_steps(2);
    h.get_by_label("Hold these curves").click();
    h.run_steps(3);
    assert!(vib_app::plots::any_held(), "the strip's curves held");
    assert!(h.query_by_label("Copy data as CSV").is_none(), "the menu closed");
}

#[test]
fn f5_folds_the_panes_level_by_level_and_show_panes_brings_them_back() {
    // #950 A3: the controls, then the tabs too, then back; the course list folded while presenting
    let mut h = harness(None, quiet());
    let groups = data::course();
    let shown = |h: &Harness<'_, Shell>, text: &str| h.query_all_by_label(text).count() > 0;
    let (control, tab, group) = ("Mass m:", "Frequency response", groups[1].name.as_str());
    for name in [control, tab, group] {
        assert!(shown(&h, name), "{name} at first");
    }
    assert!(!shown(&h, "Show panes"));
    h.key_press(egui::Key::F5);
    h.run();
    assert!(
        !shown(&h, control) && shown(&h, tab) && !shown(&h, group),
        "no controls"
    );
    assert!(shown(&h, "Show panes"));
    h.key_press(egui::Key::F5);
    h.run();
    assert!(!shown(&h, control) && !shown(&h, tab), "center only");
    // moving on keeps presenting: the next page's panes fold too
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageDown);
    h.run();
    assert!(shown(&h, "Show panes"));
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageUp);
    h.run();
    h.get_by_label("Show panes").click();
    h.run();
    assert!(
        shown(&h, control) && shown(&h, tab) && shown(&h, group),
        "every pane back"
    );
    assert!(!shown(&h, "Show panes"));
    // and F5 from the last level comes back round
    for _ in 0..3 {
        h.key_press(egui::Key::F5);
        h.run();
    }
    assert!(shown(&h, control) && !shown(&h, "Show panes"));
}

#[test]
fn size_and_the_zoom_keys_scale_the_whole_app() {
    let mut h = harness(None, quiet());
    assert_eq!(h.ctx.zoom_factor(), 1.0);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Equals);
    h.run();
    assert!((h.ctx.zoom_factor() - 1.1).abs() < 1e-6, "{}", h.ctx.zoom_factor());
    assert!((h.state().size() - 1.1).abs() < 1e-6, "the Size box follows the keys");
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Num0);
    h.run();
    assert_eq!(h.state().size(), 1.0);
}

fn unported(h: &mut Harness<'static, Shell>) -> String {
    let info = data::course().last().unwrap().pages.last().unwrap().clone();
    let attr = info.attr.clone();
    h.state_mut()
        .set_page(&attr, Box::new(vib_app::page::Unported { info }));
    attr
}

#[test]
fn defaults_puts_the_page_back_and_a_placeholder_has_none() {
    // The page's values coming back is `tests/sdof_page.rs`'s; here, that Ctrl+R and the button reach it.
    let mut h = harness(None, quiet());
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    h.get_by_label("Pause");
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::R);
    h.run();
    h.get_by_label("Start");
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    h.get_by_label("Defaults").click();
    h.run();
    h.get_by_label("Start");
    let placeholder = unported(&mut h);
    h.state_mut().show(&placeholder);
    h.run();
    assert!(h.get_by_label("Defaults").accesskit_node().is_disabled());
}

#[test]
fn the_run_bar_drives_a_pages_motion_and_a_placeholder_has_none() {
    let mut h = harness(None, quiet());
    let placeholder = unported(&mut h);
    h.state_mut().show(&placeholder); // no motion
    h.run();
    assert!(h.get_by_label("Start").accesskit_node().is_disabled());
    assert!(h.get_by_label("Reset").accesskit_node().is_disabled());
    let motion = Rc::new(RefCell::new(Motion::default()));
    h.state_mut().set_page("sdof_page", Box::new(Moving(motion.clone())));
    h.state_mut().show("sdof_page");
    h.run();
    assert!(!h.get_by_label("Start").accesskit_node().is_disabled());
    assert_eq!(motion.borrow().t, 0.0, "a page waits for Start");
    h.get_by_label("Start").click();
    h.run_steps(5);
    assert!(motion.borrow().running && motion.borrow().t > 0.0);
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    assert!(!motion.borrow().running);
    h.get_by_label("Resume"); // paused after it started
    let t = motion.borrow().t;
    h.run_steps(3);
    assert_eq!(motion.borrow().t, t, "paused, it stays");
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    assert!(motion.borrow().running);
    h.get_by_label("Pause").click();
    h.run();
    h.get_by_label("Reset").click();
    h.run();
    assert_eq!((motion.borrow().resets, motion.borrow().t), (1, 0.0));
    // Another page doesn't stop it, and the page is the same one coming back.
    h.get_by_label("Start").click();
    h.run_steps(2);
    h.get_by_label("Next").click();
    h.run();
    assert!(motion.borrow().running);
    h.get_by_label("Previous").click();
    h.run_steps(2);
    h.get_by_label("Pause");
}

#[test]
fn a_theme_picked_is_put_on_the_app() {
    let mut h = harness(None, quiet());
    assert!(!h.ctx.global_style().visuals.dark_mode);
    let themes = data::themes();
    let nord = themes.iter().find(|t| t.name == "Nord").expect("Nord");
    h.get_by_label("Theme").click();
    h.run();
    h.get_by_label("Nord").click();
    h.run();
    assert_eq!(h.state().theme().name, "Nord");
    let v = h.ctx.global_style().visuals.clone();
    assert!(v.dark_mode);
    assert_eq!(Some(v.panel_fill), nord.role("window").and_then(look::color));
    assert_eq!(nord.role("mass.0"), Some("#81a1c1"));
    assert_eq!(nord.role("energy.kinetic"), Some("#6fb7e6"));
    assert_eq!(themes[0].role("window"), None, "Light keeps the platform's");
}

#[test]
fn notes_open_the_pages_exported_html() {
    let h = harness(None, quiet());
    assert!(h.get_by_label("Notes").accesskit_node().is_disabled(), "none exported");
    drop(h);
    let folder = std::env::temp_dir().join(format!("vib-app-notes-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("sdof_page.html"), "<p>notes</p>").unwrap();
    let opened = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = opened.clone();
    let mut h = harness(
        Some(folder.clone()),
        Box::new(move |url| sink.borrow_mut().push(url.to_owned())),
    );
    h.get_by_label("Notes").click();
    h.run();
    h.key_press(egui::Key::F1);
    h.run();
    // the URL as `notes_link` spells it (`file:///C:/…` on Windows, its unit tests)
    let page = vib_app::notes_link::file_url(&folder.join("sdof_page.html"), "").unwrap();
    let want = vib_app::notes_link::with_theme(&page, "Light");
    assert_eq!(*opened.borrow(), vec![want.clone(), want]);
    // A page whose notes aren't there: nothing opens.
    h.get_by_label("Next").click();
    h.run();
    assert!(h.get_by_label("Notes").accesskit_node().is_disabled());
    std::fs::remove_dir_all(&folder).unwrap();
}

/// A GET of `path` from the served notes at `base` (`http://127.0.0.1:<port>/<token>/`): the status line and the body.
fn fetch(base: &str, path: &str) -> (String, String) {
    use std::io::{Read, Write};
    let rest = base.strip_prefix("http://").unwrap();
    let (host, prefix) = rest.split_once('/').unwrap();
    let mut stream = std::net::TcpStream::connect(host).unwrap();
    write!(stream, "GET /{prefix}{path} HTTP/1.1\r\nHost: {host}\r\n\r\n").unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    (head.lines().next().unwrap().to_owned(), body.to_owned())
}

#[test]
fn the_served_notes_open_over_http_and_their_goals_come_back_to_the_app() {
    let folder = std::env::temp_dir().join(format!("vib-app-served-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("sdof_page.html"), "<p>notes</p>").unwrap();
    let opened = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = opened.clone();
    let mut h = harness(
        Some(folder.clone()),
        Box::new(move |url| sink.borrow_mut().push(url.to_owned())),
    );
    assert!(h.state_mut().serve_notes(|| {}));
    let base = h.state().notes_base().unwrap().to_owned();
    assert!(base.starts_with("http://127.0.0.1:") && base.ends_with('/'), "{base}");
    h.key_press(egui::Key::F1);
    h.run();
    assert_eq!(*opened.borrow(), vec![format!("{base}sdof_page.html?theme=light")]);
    assert_eq!(
        fetch(&base, "sdof_page.html?theme=light"),
        ("HTTP/1.1 200 OK".into(), "<p>notes</p>".into())
    );
    assert!(fetch(&base, "../shell.rs").0.contains("404"));
    let wrong_token = format!("{}x/", base.trim_end_matches('/'));
    assert!(fetch(&wrong_token, "sdof_page.html").0.contains("404"));

    // A goal's Try it: its page shown, its trial set up and tried.
    let info = data::course().iter().flat_map(|g| g.pages.clone()).nth(1).unwrap();
    let goal = info.goals.first().expect("a page has goals").clone();
    let asked = format!("go?page={}&trial={}", info.attr, goal.trial);
    assert_eq!(fetch(&base, &asked).0, "HTTP/1.1 204 No Content");
    h.run_steps(3); // a trial may set the page going
    assert_eq!(h.state().current().attr, info.attr);
    assert!(h.state().trial_tried(&info.attr, goal.trial - 1));

    // Its Practice it: the problem in the Practice window, on the page it's about.
    h.state_mut().show("sdof_page");
    h.run_steps(3);
    assert_eq!(
        fetch(&base, &format!("go?page={}&problem={}", info.attr, goal.problem)).0,
        "HTTP/1.1 204 No Content"
    );
    h.run_steps(3);
    assert_eq!(h.state().current().attr, info.attr);
    assert_eq!(
        h.state_mut().practice().at(),
        Some((info.attr.as_str(), goal.problem.as_str()))
    );
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn the_keys_window_names_the_apps_version_and_its_disclaimer() {
    let mut h = harness(None, quiet());
    h.get_by_label("Keys").click();
    h.run();
    h.get_by_label(&format!("Vibration tutorial {}", vib_app::shell::VERSION));
    h.get_by_label(vib_app::shell::DISCLAIMER);
    assert_eq!(vib_app::shell::VERSION, env!("CARGO_PKG_VERSION"));
}

#[test]
fn every_control_is_named_and_the_keys_are_listed() {
    let mut h = harness(None, quiet());
    h.check_accessibility();
    h.get_by_label("Keys").click();
    h.run();
    for k in data::keys(cfg!(target_os = "macos")) {
        h.get_by_label(&k.what);
    }
    h.get_by_label("Theme").click();
    h.run();
    h.check_accessibility();
}

#[test]
fn every_pages_text_has_its_glyphs() {
    // kittest fails on a glyph no font has: each page's title and what it's about, drawn in turn.
    let mut h = harness(None, quiet());
    let n = h.state().order().len();
    for _ in 1..n {
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::PageDown);
        h.run();
        let (title, attr) = (h.state().current().title.clone(), h.state().current().attr.clone());
        // a placeholder heads itself with its title; a ported page names itself in the run bar's "<group>: <title>"
        let least = if vib_app::page::PAGES.iter().any(|p| p.attr == attr) {
            1
        } else {
            2
        };
        assert!(
            h.get_all_by_label(&title).count() >= least,
            "{title}: in the list and as the heading (a group may share the name)"
        );
    }
    h.get_by_label(&format!("{n} / {n}"));
    assert!(h.get_by_label("Next").accesskit_node().is_disabled());
}

#[test]
fn hold_curves_keeps_them_and_clear_held_or_defaults_takes_them_off() {
    let mut h = harness(None, quiet());
    assert!(
        h.get_by_label("Clear held").accesskit_node().is_disabled(),
        "nothing held yet"
    );
    h.get_by_label("Hold curves").click();
    h.run();
    assert!(vib_app::plots::any_held());
    assert!(!h.get_by_label("Clear held").accesskit_node().is_disabled());
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::H);
    h.run();
    assert!(!vib_app::plots::any_held(), "Shift+H clears them");
    h.key_press(egui::Key::H);
    h.run();
    assert!(vib_app::plots::any_held(), "H holds them");
    h.get_by_label("Defaults").click();
    h.run();
    assert!(!vib_app::plots::any_held(), "Defaults takes them off, as the Python's");
}

#[test]
fn alt_page_down_steps_the_pages_things_to_try() {
    let mut h = harness(None, quiet());
    h.key_press_modifiers(egui::Modifiers::ALT, egui::Key::PageDown);
    h.run_steps(2);
    let picked = h.get_by_label("Trial").accesskit_node().value();
    assert!(
        picked.is_some_and(|v| v.starts_with("Ringing down")),
        "the first, from the prompt"
    );
}

#[test]
fn a_title_reads_one_ampersand_not_qts_two() {
    let titles: Vec<String> = data::course()
        .iter()
        .flat_map(|g| g.pages.iter().map(|p| p.title.clone()))
        .collect();
    assert!(titles.iter().any(|t| t == "Signals & spectra"), "{titles:?}");
    assert!(titles.iter().all(|t| !t.contains("&&")), "{titles:?}");
}

#[test]
fn a_page_s_plots_keep_their_own_ranges() {
    // Torsional pins its "strip" to its torque every frame; the Single oscillator's "strip" must still fit its own
    // displacement afterward, not keep Torsional's range in meters (#910)
    let mut h = harness(None, quiet());
    h.state_mut().show("torsional_page");
    let page = h.state_mut().page_mut();
    let gears = page
        .trial_names()
        .iter()
        .position(|n| n.starts_with("The gears"))
        .unwrap();
    page.load_trial(gears);
    h.run_steps(90);
    h.state_mut().show("sdof_page");
    let page = h.state_mut().page_mut();
    let sweep = page
        .trial_names()
        .iter()
        .position(|n| n.starts_with("Building the frequency"))
        .unwrap();
    page.load_trial(sweep);
    h.run_steps(240);
    vib_app::shown::start();
    h.run_steps(1);
    let painted = vib_app::shown::take();
    assert!(
        painted.iter().any(|t| t == "axis: Displacement x (mm)"),
        "the strip fits a swing of millimeters: {painted:?}"
    );
}

#[test]
fn a_running_page_asks_for_its_next_frame_a_sixtieth_of_a_second_on() {
    // #950 B6: at most 60 frames a second while a page runs, not every frame a 120 Hz display gives; no page's own
    // repaint asks for more
    let mut h = harness(None, quiet());
    let mut uncapped = Vec::new();
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        h.run_steps(3);
        if !h.state_mut().page_mut().has_motion() {
            continue;
        }
        h.state_mut().page_mut().set_running(true);
        h.run_steps(3); // past the frames where Start's change lays the run bar out again
        // of the next 10 frames, at most 2 asked at once (a legend's first room, a plot's first fit), not each one
        let mut at_once = Vec::new();
        for _ in 0..10 {
            h.step();
            let delay = h.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            assert!(
                delay <= std::time::Duration::from_secs_f64(1.0 / 60.0),
                "{}: {delay:?}",
                info.attr
            );
            // the shell's own zero is a frame over its budget (a slow page in this unoptimized build): not a page
            // asking for every frame
            let causes: Vec<String> = h.ctx.repaint_causes().iter().map(|c| c.to_string()).collect();
            if delay.is_zero() && causes.iter().any(|c| !c.contains("shell.rs")) {
                at_once.push(causes.join(", "));
            }
        }
        if at_once.len() > 2 {
            uncapped.push((info.attr.clone(), at_once));
        }
        h.state_mut().page_mut().set_running(false);
    }
    assert!(uncapped.is_empty(), "{uncapped:?}");
}

#[test]
fn a_goals_try_it_asks_its_prediction_as_picking_the_trial_does() {
    // #950 C3-1: Try it ran the trial past its question. A page whose first goal's trial predicts, on its first show.
    let mut h = harness(None, quiet());
    let order = h.state().order().to_vec();
    let (attr, i) = order
        .iter()
        .find_map(|p| {
            let i = p.goals.first()?.trial - 1;
            h.state_mut().show(&p.attr);
            let asks = h.state_mut().page_mut().trial_box()?.asks[i].is_some();
            asks.then(|| (p.attr.clone(), i))
        })
        .expect("a first goal's trial predicts");
    h.state_mut().show(&attr);
    h.run();
    assert!(h.state().strip_showing());

    // After play: asked first, not run.
    h.state_mut().page_mut().trial_box().unwrap().played = true;
    h.run();
    h.get_by_label("Try it").click();
    h.run_steps(3);
    let b = h.state_mut().page_mut().trial_box().unwrap();
    assert_eq!(b.asking, Some(i), "the prediction is asked");
    assert!(!b.tried.contains(&i), "not run before it's answered");

    // Before play: run, and asked once the reader has played, as picking it there is.
    let b = h.state_mut().page_mut().trial_box().unwrap();
    b.unpick();
    b.played = false;
    b.tried.clear();
    let mut box_ = vib_app::trials::TrialBox::new(b.names.clone(), b.notes.clone(), b.asks.clone());
    let picked = box_.pick(i);
    h.state_mut().page_mut().pick_trial(i);
    let b = h.state_mut().page_mut().trial_box().unwrap();
    assert_eq!(picked, Some(vib_app::trials::Run::Trial(i)));
    assert!(b.tried.contains(&i) && b.early.contains(&i) && b.asking.is_none());
}

#[test]
fn the_paths_go_through_the_courses_pages_in_its_order() {
    // #950 C3-7: links.PATHS exported, for B8's path picker
    let order: Vec<String> = data::course()
        .into_iter()
        .flat_map(|g| g.pages)
        .map(|p| p.attr)
        .collect();
    let paths = data::paths();
    assert!(paths.len() >= 4 && paths[0].name == "Essentials");
    for path in &paths {
        let at: Vec<usize> = path
            .pages
            .iter()
            .map(|p| {
                order
                    .iter()
                    .position(|o| o == p)
                    .unwrap_or_else(|| panic!("{}: no page {p}", path.name))
            })
            .collect();
        assert!(
            at.windows(2).all(|w| w[0] < w[1]),
            "{}: in the course's order",
            path.name
        );
        assert!(!path.about.is_empty());
    }
}

#[test]
fn now_predict_invites_a_trial_not_yet_run() {
    // #1073 WLK-3: a predicting trial run before play has shown its answer, so "Now predict" invites another.
    let ask = serde_json::json!({"prompt": "What happens?", "choices": ["a", "b"], "answer": 0, "why": ["", "no"], "order": [0, 1]});
    let asks = vec![
        vib_app::trials::Ask::from_json(&ask),
        None,
        vib_app::trials::Ask::from_json(&ask),
    ];
    let names = vec!["one".to_string(), "two".into(), "three".into()];
    let mut b = vib_app::trials::TrialBox::new(names, vec![String::new(); 3], asks);
    assert_eq!(b.invited(), None, "nothing before play");
    let _ = b.pick(0); // before play: run, its answer shown
    b.played = true;
    assert_eq!(b.invited(), Some(2), "the one not yet run");
    assert!(b.asks(0), "though picked again, the early one still asks");
    let _ = b.pick(2);
    assert_eq!(b.invited(), None, "asking: nothing else invited");
    let _ = b.answer(0);
    assert_eq!(b.invited(), None, "every predicting trial run");
}
