//! P, the pluck key (`Shell::pluck_key`): down pulls the page's body out and holds it, up lets go and sets it
//! running; on a page with nothing to pluck, a note says what moves it. And the note a page at rest ends the run
//! bar on (`Shell::run_bar_note`).

use eframe::egui;
use egui_kittest::Harness;
use vib_app::look;
use vib_app::page::{self, Page};
use vib_app::shell::Shell;

fn harness() -> Harness<'static, Shell> {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    h
}

fn key(h: &mut Harness<'_, Shell>, pressed: bool) {
    h.event(egui::Event::Key {
        key: egui::Key::P,
        physical_key: None,
        pressed,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    });
    h.step();
}

fn note(h: &Harness<'_, Shell>) -> Option<String> {
    let now = h.ctx.input(|i| i.time);
    h.state().run_bar_note(now)
}

#[test]
fn holding_p_pulls_the_body_out_and_letting_go_plucks_it() {
    let mut h = harness();
    assert_eq!(note(&h).as_deref(), Some("At rest: Space starts it, P plucks it."));
    key(&mut h, true);
    assert!(h.state().plucking(), "held");
    assert!(!h.state_mut().page_mut().running(), "held still, not running yet");
    assert_eq!(note(&h), None, "no 'at rest' while it's held");
    key(&mut h, false);
    assert!(!h.state().plucking());
    assert!(h.state_mut().page_mut().running(), "let go: it swings");
    assert_eq!(note(&h), None, "running");
}

#[test]
fn leaving_a_page_with_p_down_lets_it_go() {
    let mut h = harness();
    key(&mut h, true);
    let next = h.state().order()[1].attr.clone();
    h.state_mut().show(&next);
    assert!(!h.state().plucking(), "let go of the page left");
    key(&mut h, false); // P coming up later does nothing more
    assert!(!h.state().plucking());
}

#[test]
fn p_on_a_page_with_nothing_to_pluck_says_what_moves_it() {
    let mut h = harness();
    let without = h
        .state()
        .order()
        .iter()
        .find(|p| {
            let made = page::make(p);
            made.has_motion() && !made.can_pluck()
        })
        .cloned();
    if let Some(info) = without {
        h.state_mut().show(&info.attr);
        h.step();
        assert_eq!(note(&h).as_deref(), Some("At rest: Space starts it."));
        key(&mut h, true);
        assert!(!h.state().plucking());
        let said = page::make(&info).no_pluck();
        assert_eq!(note(&h), Some(said), "{}", info.attr);
        let now = h.ctx.input(|i| i.time);
        assert_eq!(
            h.state().run_bar_note(now + 5.0).as_deref(),
            Some("At rest: Space starts it."),
            "the note goes after a few seconds"
        );
        key(&mut h, false);
    }
    let still = h.state().order().iter().find(|p| !page::make(p).has_motion()).cloned();
    if let Some(info) = still {
        h.state_mut().show(&info.attr);
        h.step();
        assert_eq!(note(&h), None, "{}: nothing to set going", info.attr);
        key(&mut h, true);
        assert_eq!(note(&h).as_deref(), Some("Nothing moves on this page."));
        key(&mut h, false);
    }
}

#[test]
fn every_page_that_plucks_swings_when_let_go() {
    let h = harness();
    let mut plucked = 0;
    for info in h.state().order() {
        let mut made: Box<dyn Page> = page::make(info);
        if !made.can_pluck() {
            continue;
        }
        plucked += 1;
        assert!(made.has_motion(), "{}: a pluck needs motion", info.attr);
        made.pluck_hold();
        // held still, or (a rotor, pushed by a hand's force) running so the push shows
        assert_eq!(
            made.running(),
            PUSHED.contains(&info.attr.as_str()),
            "{}: while P is down",
            info.attr
        );
        made.step(0.2);
        made.pluck_release();
        assert!(made.running(), "{}: let go, it runs", info.attr);
        made.step(0.2);
    }
    assert_eq!(plucked, 18, "the pages P plucks");
}

/// The pages whose hand is a force, not a place: P pushes while it's down, the run going so the push shows.
const PUSHED: [&str; 3] = ["rotor_page", "stability_page", "bearings_page"];

#[test]
fn every_page_p_doesnt_pluck_says_what_does_move_it() {
    let h = harness();
    let default = "Nothing to pluck on this page: Space starts it.";
    for info in h.state().order() {
        let made = page::make(info);
        if made.has_motion() && !made.can_pluck() {
            assert_ne!(made.no_pluck(), default, "{}: its own words", info.attr);
            assert!(made.no_pluck().contains("Space"), "{}: what Space does", info.attr);
        }
    }
}
