//! What the pages paint fits where it's painted (#1073 UX-1): at the 1280 × 800 the app opens at, every page's
//! every tab, no painted text runs past the left or right of the rectangle it's clipped to, where its end (a unit,
//! a label's last letters) is cut off, or lies wholly past it. The AccessKit checks (`narrow.rs`, `fill.rs`) see
//! the controls only; the drawings' labels, the free-body diagrams' sizes and the plots' axes are painted, and only
//! their shapes tell. Cut at the top or bottom isn't counted: the scrolling panes clip there on purpose.

use eframe::egui;
use egui::epaint::Shape;
use egui::vec2;
use egui_kittest::Harness;
use vib_app::look;
use vib_app::shell::Shell;

/// Past the clip by more than this (px): a cut that shows.
const SLACK: f32 = 1.5;

/// The pages whose matrices scroll sideways by design (the builders' Assembly: a 15-DOF K is wider than any pane):
/// their cells (a number, a DOF's name: a word with no space) are let run past; their sentences wrap to what shows.
const SIDEWAYS: [&str; 2] = ["frame_page", "rotor_builder_page"];

/// The texts in `shapes` cut at their clip rect's left or right: each text, and it as "text (by n px)".
fn cut(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, String)> {
    fn walk(shape: &Shape, clip: egui::Rect, out: &mut Vec<(String, String)>) {
        match shape {
            Shape::Vec(v) => v.iter().for_each(|s| walk(s, clip, out)),
            Shape::Text(t) => {
                let r = t.visual_bounding_rect();
                let text = t.galley.text().trim();
                // level with the clip (what's above or below it scrolls there on purpose); wholly past its left or
                // right counts too, as lost (Random vibration's masses were drawn far off the chain's drawing)
                if text.is_empty() || r.max.y <= clip.min.y || r.min.y >= clip.max.y {
                    return;
                }
                let over = (clip.min.x - r.min.x).max(r.max.x - clip.max.x);
                if over > SLACK {
                    out.push((text.to_string(), format!("{text:?} (by {over:.0} px)")));
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for s in shapes {
        walk(&s.shape, s.clip_rect, &mut out);
    }
    out
}

/// Texts in `shapes` painted over each other (in one clip rect, overlapping by more than a few px both ways), as
/// "a / b".
fn overprinted(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
    fn walk(shape: &Shape, clip: egui::Rect, out: &mut Vec<(egui::Rect, egui::Rect, String)>) {
        match shape {
            Shape::Vec(v) => v.iter().for_each(|s| walk(s, clip, out)),
            // turned text (a plot's y title) is left out: its rows' boxes are the unturned ones
            Shape::Text(t) if !t.galley.text().trim().is_empty() && t.angle == 0.0 => {
                // row by row: a wrapped label's box spans its lines, over the text beside its first
                for row in t.galley.rows.iter().filter(|r| !r.row.glyphs.is_empty()) {
                    let text: String = row.row.glyphs.iter().map(|g| g.chr).collect();
                    // the letters' band, not the line's: stacked lines' spacing overlaps by design
                    let r = row.rect_without_leading_space().translate(t.pos.to_vec2());
                    let r = r.shrink2(vec2(0.0, 0.2 * r.height()));
                    out.push((clip, r, text.trim().to_string()));
                }
            }
            _ => {}
        }
    }
    let mut texts = Vec::new();
    for s in shapes {
        walk(&s.shape, s.clip_rect, &mut texts);
    }
    let mut out = Vec::new();
    for (i, (ca, ra, a)) in texts.iter().enumerate() {
        for (cb, rb, b) in &texts[i + 1..] {
            let both = ra.intersect(*rb);
            if ca == cb && both.width() > 3.0 && both.height() > 3.0 && ra.intersects(*ca) {
                out.push(format!("{a:?} / {b:?}"));
            }
        }
    }
    out
}

#[test]
fn every_pages_painted_text_fits_at_1280_by_800() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    h.state_mut().hide_first_visits();
    let mut found = Vec::new();
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        // a few seconds' frames, as a reader sees it opened: a drawing's auto-scale settles over them (Random
        // vibration's grew for rest while its masses moved, and drew them far off)
        h.run_steps(40);
        let sideways = SIDEWAYS.contains(&info.attr.as_str());
        let check = |h: &mut Harness<'_, Shell>, when: &str, found: &mut Vec<String>| {
            for o in overprinted(&h.output().shapes) {
                found.push(format!("{} {when}: over {o}", info.attr));
            }
            for (text, c) in cut(&h.output().shapes) {
                if !(sideways && !text.contains(' ') && text.chars().count() <= 14) {
                    found.push(format!("{} {when}: {c}", info.attr));
                }
            }
        };
        check(&mut h, "opened", &mut found);
        // and again with its first trial run a few seconds, where the sizes are what they are running (Isolation's
        // free-body sizes, at rest blank, overprinted once they were written, WLK-12)
        if !h.state_mut().page_mut().trial_names().is_empty() {
            let page = h.state_mut().page_mut();
            page.load_trial(0);
            if page.has_motion() && !page.running() {
                page.set_running(true);
            }
            page.step(3.0);
            h.run_steps(4);
            check(&mut h, "trial 0", &mut found);
            let page = h.state_mut().page_mut();
            if page.running() {
                page.set_running(false);
            }
            page.defaults();
            h.run_steps(2);
        }
        let tabs = h.state_mut().page_mut().tab_names().len().max(1);
        for t in 0..tabs {
            if t > 0 {
                h.state_mut().page_mut().set_tab(t);
                h.run_steps(4);
            }
            check(&mut h, &format!("tab {t}"), &mut found);
        }
    }
    assert!(
        found.is_empty(),
        "{} cut or overprinted:\n{}",
        found.len(),
        found.join("\n")
    );
}

/// Random vibration opened first, on its own chain: it opens settled, its masses already moving while its trace (the
/// drawing's peak) is empty, and the drawing's gain, grown for rest, drew them far past the drawing's edge (#1073).
/// Walked after other pages, it follows their chain at rest, so the walk above can't see it.
#[test]
fn random_vibration_opened_draws_its_masses_on_the_drawing() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    h.state_mut().hide_first_visits();
    h.state_mut().show("random_page");
    h.run_steps(40);
    let lost: Vec<_> = cut(&h.output().shapes).into_iter().map(|(_, c)| c).collect();
    assert!(lost.is_empty(), "cut or off the drawing: {lost:?}");
}
