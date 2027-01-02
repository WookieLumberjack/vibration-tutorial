//! What a narrow window keeps readable (#950 A11, found at 1280 × 800 with the course list shown): a time plot and
//! its free-body diagram stack rather than squeeze the plot (`drawn::beside`), and the run bar's note keeps to one
//! line.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::look;
use vib_app::shell::Shell;

/// The widths `drawn::beside` gives the plot and the diagram in a pane `width` px wide, whether the diagram sat
/// under the plot, and the height the two took, the plot as tall as it's told.
fn beside_in(width: f32) -> (f32, f32, bool, f32) {
    let height = 400.0;
    let mut got = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut h = Harness::builder().with_size([width, 600.0]).build_ui(|ui| {
        let mut plot = egui::Rect::NOTHING;
        let mut forces = egui::Rect::NOTHING;
        vib_app::drawn::beside(
            ui,
            height,
            0.6,
            |ui, h| {
                plot = ui
                    .allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::hover())
                    .0
            },
            |ui| {
                forces = ui
                    .allocate_exact_size(egui::vec2(ui.available_width(), 100.0), egui::Sense::hover())
                    .0
            },
        );
        got = (
            plot.width(),
            forces.width(),
            plot.bottom(),
            forces.top(),
            forces.bottom().max(plot.bottom()) - plot.top(),
        );
    });
    h.run();
    drop(h);
    (got.0, got.1, got.3 >= got.2 - 0.5, got.4)
}

#[test]
fn a_plot_and_its_forces_sit_side_by_side_where_they_fit_and_stack_where_they_dont() {
    let (plot, forces, under, _) = beside_in(900.0);
    assert!(
        !under && plot >= 300.0 && forces >= 200.0,
        "wide: {plot} + {forces}, under {under}"
    );
    let (plot, forces, under, tall) = beside_in(320.0);
    assert!(
        under && plot >= 290.0 && forces >= 290.0,
        "narrow: {plot} over {forces}, under {under}"
    );
    // stacked, the two share the height: the plot told its part, not all of it (Active control ran 149 px past
    // the window's bottom at 1280 × 800)
    assert!(tall <= 400.5, "stacked, the two took {tall} px of 400");
}

#[test]
fn the_run_bars_note_keeps_to_one_line_at_1280_px() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    let bar = h.get_by_label("Pages").rect();
    let note = h.get_by_label_contains("At rest").rect();
    assert!(
        (note.center().y - bar.center().y).abs() < 4.0,
        "the note at y {} beside the bar's buttons at y {}",
        note.center().y,
        bar.center().y
    );
}

#[test]
fn every_page_and_tab_fits_1280_by_800_with_the_course_list_open() {
    // #950 B7 (U-3): the window as it opens, with the course list opened, every page and tab: no named control
    // reaches past the window's right edge, where it can't be seen or reached
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    assert!(
        !h.state().list_shown(),
        "a 1280 px window opens with the list folded (#1073 UX-1)"
    );
    h.state_mut().set_list(true); // and the reader can open it: every control still within reach
    h.run_steps(3);
    let mut over = Vec::new();
    let mut seen = 0;
    let mut unnamed = Vec::new();
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        let tabs = h.state_mut().page_mut().tab_names().len().max(1);
        for tab in 0..tabs {
            h.state_mut().page_mut().set_tab(tab);
            h.run_steps(3);
            // and every plot or drawing (an image to a screen reader) named (U-4)
            for node in h.query_all(egui_kittest::kittest::by().role(egui::accesskit::Role::Image)) {
                let label = node.accesskit_node().label().unwrap_or_default();
                if label.trim().is_empty() {
                    unnamed.push(format!("{} tab {tab}", info.attr));
                }
            }
            for node in h.query_all(egui_kittest::kittest::by().predicate(|n| n.label().is_some())) {
                let n = node.accesskit_node();
                let Some(r) = n.bounding_box() else { continue };
                seen += 1;
                if r.x1 - r.x0 > 0.0 && r.x1 > 1280.5 {
                    over.push(format!(
                        "{} tab {tab}: {:?} at {:.0}",
                        info.attr,
                        n.label().unwrap_or_default(),
                        r.x1
                    ));
                }
            }
        }
    }
    assert!(seen > 5000, "only {seen} named controls seen");
    unnamed.dedup();
    assert!(unnamed.is_empty(), "plots or drawings with no name: {unnamed:?}");
    assert!(over.is_empty(), "{} past the edge:\n{}", over.len(), over.join("\n"));
}

/// The narrowest a page's center may be at the smallest window, inside its frame's margins: no page's canvas or table
/// squeezed to a strip (the Frame builder's was 180 px before the side panes gave way, `present::CENTER_MIN`).
const NARROWEST_CENTER: f32 = 240.0;

/// Every named control on every page and tab in a window `size` big, with the course list open or not: the ones
/// past its bottom or right edge that scrolling into view (`ScrollIntoView`, as a screen reader or Tab would) can't
/// bring inside it, which no reader can reach; and a center squeezed under `present::CENTER_MIN`, whose controls
/// hide under the side panes.
fn unreachable_at(size: [f32; 2], list: bool) -> (Vec<String>, usize) {
    let mut h = Harness::builder().with_size(size).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    h.state_mut().set_list(list);
    h.run_steps(2);
    let (w, ht) = (f64::from(size[0]) + 0.5, f64::from(size[1]) + 0.5);
    let past = |r: &egui::accesskit::Rect| r.x1 - r.x0 > 0.0 && r.y1 - r.y0 > 0.0 && (r.x1 > w || r.y1 > ht);
    let mut stuck = Vec::new();
    let mut seen = 0;
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        let tabs = h.state_mut().page_mut().tab_names().len().max(1);
        for tab in 0..tabs {
            h.state_mut().page_mut().set_tab(tab);
            h.run_steps(3);
            vib_app::shown::start();
            h.run_steps(1);
            let narrowest = vib_app::shown::take()
                .iter()
                .filter_map(|t| t.strip_prefix("center width: ")?.parse::<f32>().ok())
                .fold(f32::INFINITY, f32::min);
            // the side panes give way down to their own least, which leaves some pages' centers under CENTER_MIN
            if narrowest < NARROWEST_CENTER {
                stuck.push(format!("{} tab {tab}: the center {narrowest:.0} px wide", info.attr));
            }
            let mut tried = std::collections::HashSet::new();
            // a scroll at a time, at the lowest control still out of the window: one that comes in brings the rest
            // of its scroll area with it, one that doesn't is out of reach
            for _ in 0..60 {
                let mut out = Vec::new();
                for node in h.query_all(egui_kittest::kittest::by().predicate(|n| n.label().is_some())) {
                    let n = node.accesskit_node();
                    let Some(r) = n.bounding_box() else { continue };
                    seen += 1;
                    if past(&r) && !tried.contains(&n.id()) {
                        out.push((n.id(), r.y1.max(r.x1), n.label().unwrap_or_default()));
                    }
                }
                let Some((id, _, label)) = out.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
                    break;
                };
                tried.insert(id);
                if let Some(node) = h
                    .query_all(egui_kittest::kittest::by().predicate(move |n| n.id() == id))
                    .next()
                {
                    node.scroll_to_me();
                }
                h.run_steps(8); // a scroll animates
                let place = |h: &Harness<'_, Shell>| {
                    h.query_all(egui_kittest::kittest::by().predicate(move |n| n.id() == id))
                        .next()
                        .and_then(|n| n.accesskit_node().bounding_box())
                };
                // in a scroll area inside another (a table's in a scrolled pane) only the inner one answers it, as
                // egui's do: the wheel over the pane, as a reader with a mouse would, brings the outer one round
                if let Some(r) = place(&h).filter(|r| past(r)) {
                    let at = egui::pos2(
                        ((r.x0 + r.x1) / 2.0).clamp(1.0, w - 2.0) as f32,
                        (ht / 2.0) as f32, // over the pane, clear of the scroll area inside it
                    );
                    h.hover_at(at);
                    for _ in 0..8 {
                        h.event(egui::Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: egui::vec2(0.0, -1000.0),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                            source: egui::MouseWheelSource::Wheel,
                        });
                        h.run_steps(6); // the wheel's smoothed over frames
                    }
                }
                // brought in, or (one wider or taller than its pane: a plot, a table) its start brought in, the rest
                // scrolled to from there
                let reached = |r: &egui::accesskit::Rect| !past(r) || (r.x0 < w - 8.0 && r.y0 < ht - 8.0);
                if let Some(r) = place(&h).filter(|r| !reached(r)) {
                    stuck.push(format!(
                        "{} tab {tab}: {label:?} at x {:.0}–{:.0}, y {:.0}–{:.0}",
                        info.attr, r.x0, r.x1, r.y0, r.y1
                    ));
                }
            }
        }
    }
    (stuck, seen)
}

#[test]
fn every_control_can_be_reached_in_the_smallest_window() {
    // #950 U3-7: at the 960 × 600 minimum (main.rs' MIN_SIZE), the course list folded, every page and tab: a control
    // past the bottom or the right edge scrolls into view, as one in a pane's scroll area does
    let (stuck, seen) = unreachable_at([960.0, 600.0], false);
    assert!(seen > 5000, "only {seen} named controls seen");
    assert!(stuck.is_empty(), "{} out of reach:\n{}", stuck.len(), stuck.join("\n"));
}

#[test]
fn the_top_bar_keeps_to_one_line_on_every_page_at_1280_px() {
    // the longest titles (Simulation & modal analysis, Variability & localization) pushed Practice to a second
    // row, which took its height from every page's center
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.state_mut().set_list(false); // the course list hidden: the page's title shows in the bar
    h.run();
    let mut wrapped = Vec::new();
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        h.run();
        let bar = h.get_by_label("Pages").rect().center().y;
        let practice = h.get_by_label("Practice").rect().center().y;
        if (practice - bar).abs() > 4.0 {
            wrapped.push(info.attr.clone());
        }
    }
    assert!(wrapped.is_empty(), "the top bar wraps on {wrapped:?}");
}

/// A prediction asked below the left pane's fold is scrolled into view (#1073 WLK-11): on Signals, with a trial
/// note showing, the question's choices and *Just run it* sat under the window's bottom at 1280 × 800.
#[test]
fn a_prediction_asked_under_the_fold_is_scrolled_into_view() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    h.state_mut().hide_first_visits();
    h.state_mut().show("signals_page");
    h.run_steps(3);
    let page = h.state_mut().page_mut();
    let trials = page.trial_box().expect("a trial box");
    trials.played = true;
    let asked = (0..trials.names.len())
        .rev()
        .find(|&i| trials.predicts(i))
        .expect("a prediction");
    // a long note shown first, as the reader who has read the trials has one
    trials.show_note(0);
    assert!(trials.pick(asked).is_none(), "asked first");
    h.run_steps(6);
    let just = h.get_by_label("Just run it");
    let r = just.rect();
    assert!(
        r.max.y <= 800.0 && r.min.y >= 0.0,
        "Just run it at {r:?}, the window 800 px tall"
    );
}
