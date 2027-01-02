//! Presenting (#950 A3): F5 steps every page through three levels and back, as the Python app's `present` does:
//!
//! - 0, *all panes*: as usual;
//! - 1, *no controls*: the left pane (the parameters, the Things to try) folded away, so the body and the plots take
//!   its room;
//! - 2, *center only*: the right pane (the tabs) folded too, the body and its plots the whole width.
//!
//! A page with only a left pane and its center (CMS, Modal coupling) loses the left one at level 1 and keeps its
//! center. While presenting, the course list folds away too, and the run bar offers *Show panes*. The level lasts
//! for the session only (#689 decision 7): the app always opens with every pane.
//!
//! A page lays out its side panes with `left` and `right` in place of egui's `Panel::left` and `Panel::right`: they
//! read the level the shell set this frame (`set_level`, kept in egui's memory, so a page needs no argument for
//! it) and skip the pane it folds.
//!
//! A page's center goes through `center`, which measures the height it leaves empty: its last plots take what's left
//! (`rest`), so a tall window has none to spare. A right pane's tab does the same through `filled` and `grows`, which
//! measure what it leaves rather than guess it. A right pane may be dragged to `RIGHT_SHARE` of a wide window.
//!
//! Working on it: `tests/shell.rs` checks F5's levels, *Show panes*, and that every page folds its panes;
//! `tests/fill.rs` that every page's center fills a tall window and fits 1280 × 800.

use eframe::egui::{self, Id, InnerResponse, Ui};

/// Each level's name, for the *Show panes* button's tooltip.
pub const LEVELS: [&str; 3] = ["all panes", "no controls", "center only"];

/// The *Show panes* button's tooltip, the Python app's (`main_window.PRESENT_TIP`).
pub const TIP: &str =
    "Presenting: the pages' side panes are folded away (F5 steps through the levels). Click to show them all again.";

fn key() -> Id {
    Id::unique("present level")
}

/// The level showing (0 when not presenting).
pub fn level(ctx: &egui::Context) -> usize {
    ctx.data(|d| d.get_temp(key())).unwrap_or(0)
}

/// Present at `level` (0 to stop).
pub fn set_level(ctx: &egui::Context, level: usize) {
    ctx.data_mut(|d| d.insert_temp(key(), level % LEVELS.len()));
}

/// The level F5 steps to from `level`.
pub fn next(level: usize) -> usize {
    (level + 1) % LEVELS.len()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Left,
    Right,
}

/// The share of the window a right pane may be dragged to, where that's wider than the page's own limit (#950, after
/// B7: on a wide screen a page's 640–720 px held the tabs narrow); at 1280 px the page's limit is the wider.
pub const RIGHT_SHARE: f32 = 0.45;

/// The least width a page's center keeps in a window narrower than 1280 px (down to the 960 px minimum): the side
/// panes give way to it, down to their own least (#950 U3-7). The left pane leaves `CENTER_MIN` and a right pane's usual least beside it.
pub const CENTER_MIN: f32 = 320.0;
const RIGHT_LEAST: f32 = 320.0;
/// The window width the pages are laid out for (`tests/narrow.rs` checks every page at it): from it up the panes
/// keep the widths the pages give them.
pub const LAID_OUT_FOR: f32 = 1280.0;

/// A page's side pane: egui's `Panel`, folded away at the levels that fold its side.
pub struct Pane {
    panel: egui::Panel,
    side: Side,
    range: Option<egui::Rangef>,
}

/// The page's left pane (its controls), folded from level 1.
pub fn left(id: &str) -> Pane {
    Pane {
        panel: egui::Panel::left(id.to_owned()),
        side: Side::Left,
        range: None,
    }
}

/// The page's right pane (its tabs), folded at level 2.
pub fn right(id: &str) -> Pane {
    Pane {
        panel: egui::Panel::right(id.to_owned()),
        side: Side::Right,
        range: None,
    }
}

impl Pane {
    pub fn resizable(mut self, resizable: bool) -> Self {
        self.panel = self.panel.resizable(resizable);
        self
    }

    pub fn default_size(mut self, size: f32) -> Self {
        self.panel = self.panel.default_size(size);
        self
    }

    /// The widths it may be dragged to; a right pane's widest is at least `RIGHT_SHARE` of the window.
    pub fn size_range(mut self, range: impl Into<egui::Rangef>) -> Self {
        let range = range.into();
        self.panel = self.panel.size_range(range);
        self.range = Some(range);
        self
    }

    /// The widest a pane on `side` may be dragged to in a window `window` px wide, its page's limit `max`.
    fn widest_at(side: Side, max: f32, window: f32) -> f32 {
        match side {
            Side::Left => max,
            Side::Right => max.max(RIGHT_SHARE * window),
        }
    }

    /// Whether the pane shows at `level`.
    fn shown_at(&self, level: usize) -> bool {
        match self.side {
            Side::Left => level == 0,
            Side::Right => level < 2,
        }
    }

    /// The pane, unless the level folds it away (None).
    pub fn show<R>(self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> Option<InnerResponse<R>> {
        if !self.shown_at(level(ui.ctx())) {
            ui.skip_ahead_auto_ids(1); // the widgets after it keep their ids, folded or not
            return None;
        }
        let mut panel = self.panel;
        if let Some(range) = self.range {
            let widest = Self::widest_at(self.side, range.max, ui.ctx().content_rect().width());
            // in a window narrower than the 1280 px the layouts are made for, no wider than leaves the center its
            // least (the left pane shows first)
            let leaves = if ui.ctx().content_rect().width() >= LAID_OUT_FOR {
                f32::INFINITY
            } else {
                match self.side {
                    Side::Left => ui.available_width() - CENTER_MIN - RIGHT_LEAST,
                    Side::Right => ui.available_width() - CENTER_MIN,
                }
            };
            panel = panel.size_range(range.min..=widest.min(leaves).max(range.min));
        }
        Some(panel.show(ui, add_contents))
    }
}

/// The room a readout's two lines take under a page's plots.
pub const READOUT_PX: f32 = 40.0;

/// The height left for the plots that end a page's center, with `below` px kept for what follows them (a readout's
/// lines) and the spacing before it, never under `min` (#950, after B7: the last plots take a tall window's height).
pub fn rest(ui: &Ui, below: f32, min: f32) -> f32 {
    (ui.available_height() - below - ui.spacing().item_spacing.y).max(min)
}

/// A page's center: egui's `CentralPanel`, its contents measured (`measured`), in a scroll area: in a short window
/// (down to the 960 × 600 minimum) the plots keep their least height (`rest`'s `min`) and what's under them scrolls
/// into view rather than being cut off, and a table wider than the center scrolls across (#950 U3-7). Its contents get the visible height to fill, so a tall window
/// shows no scroll bar.
pub fn center<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
    egui::CentralPanel::default().show(ui, |ui| {
        crate::shown::record("center width", &format!("{:.0}", ui.available_width()));
        egui::ScrollArea::both()
            .id_salt("center")
            .auto_shrink([false, false])
            .show(ui, |ui| measured(ui, add_contents))
            .inner
    })
}

/// `add_contents`, the height it left empty under it recorded for the tests (`shown`, as "center gap"): a page's
/// plots take the height that's left, so a tall window has none to spare (#950, after B7).
pub fn measured<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let bottom = ui.max_rect().bottom();
    let r = add_contents(ui);
    // the cursor, where the next widget would go: a panel's own rect is all of it, used or not
    let end = ui.cursor().top() - ui.spacing().item_spacing.y;
    crate::shown::record("center gap", &format!("{:.0}", bottom - end));
    r
}

thread_local! {
    /// While a right pane's tab is laid out (`filled`): each growing plot's share of the height, and how many asked.
    static FILL: std::cell::Cell<Option<(f32, usize)>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Why this pass should be laid out again (`discard_after`), asked of egui at the frame's end (`ask_discard`).
    static DISCARD: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Lay this pass out again before it's painted (egui's second pass, `request_discard`), asked once the frame is
/// drawn (`ask_discard`), not now: egui hides what's drawn after the request for the rest of the pass, so a plot drawn
/// after it keeps its axes as none wide and the second pass paints it collapsed (a Mac run, 2026-12-30: the center's
/// plots jumped 2 or 3 times a second on Pendulums' Energy tab).
pub fn discard_after(reason: &'static str) {
    DISCARD.set(Some(reason));
}

/// Ask egui for the second pass `discard_after` wanted, if any: at the end of the shell's frame.
pub fn ask_discard(ctx: &egui::Context) {
    if let Some(reason) = DISCARD.take() {
        ctx.request_discard(reason);
    }
}

/// The room a right pane's tab may leave under its plots before they grow into it (px): more than a line of text.
const GROW_SLACK: f32 = 24.0;

/// A right pane's tab `tab`, laid out by `add_contents` in its scroll area, so that its plots that grow (`grows`)
/// take the height the tab would leave empty under them (#950 U3-10, as `center` does for the center). What's left
/// is measured each frame and shared among them the next, kept per tab in egui's memory: a tab whose contents
/// outgrow the pane keeps its plots' least heights, and scrolls. The gap is recorded for the tests (`shown`, as
/// "right gap").
pub fn filled<R>(ui: &mut Ui, tab: usize, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let id = ui.make_persistent_id(("fill", tab));
    let (extra, asked) = ui.data(|d| d.get_temp::<(f32, usize)>(id)).unwrap_or((0.0, 0));
    let bottom = ui.max_rect().bottom();
    FILL.set(Some((extra / asked.max(1) as f32, 0)));
    let r = add_contents(ui);
    let now = FILL.take().map_or(0, |(_, n)| n);
    let end = ui.cursor().top() - ui.spacing().item_spacing.y;
    let gap = bottom - end;
    crate::shown::record("right gap", &format!("{gap:.0}"));
    // stacked, n plots that each took extra / n leave the gap less extra; side by side, less one share: either way
    // this settles, at once or halving what's left each frame
    let next = if now == 0 { 0.0 } else { (extra + gap).max(0.0) };
    // shrunk at once when the tab overflows, grown back only past a line's room: text under the plots that wraps to
    // one line more, then one less, as its numbers change would otherwise move them every few frames
    let moved = (next - extra).abs() > 0.5 && (gap < -0.5 || gap > GROW_SLACK || now == 0);
    if moved || now != asked {
        ui.data_mut(|d| d.insert_temp(id, (next, now)));
        // laid out again before it's painted (egui's second pass), so the change never shows and costs no frame
        discard_after("a right pane's plots grow into what's left");
    }
    r
}

/// The height of a plot in a right pane's tab that takes what the tab leaves empty: `least`, and its share of the
/// height left under the tab last frame (`filled`). Outside `filled`, `least`.
pub fn grows(least: f32) -> f32 {
    match FILL.get() {
        Some((share, n)) => {
            FILL.set(Some((share, n + 1)));
            least + share
        }
        None => least,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f5_steps_through_the_levels_and_back() {
        assert_eq!([next(0), next(1), next(2)], [1, 2, 0]);
        let (l, r) = (left("l"), right("r"));
        assert_eq!([0, 1, 2].map(|n| l.shown_at(n)), [true, false, false]);
        assert_eq!([0, 1, 2].map(|n| r.shown_at(n)), [true, true, false]);
    }

    #[test]
    fn a_right_pane_may_take_a_share_of_a_wide_window() {
        assert_eq!(Pane::widest_at(Side::Right, 640.0, 1280.0), 640.0); // the page's own limit
        assert_eq!(Pane::widest_at(Side::Right, 640.0, 2560.0), RIGHT_SHARE * 2560.0);
        assert_eq!(Pane::widest_at(Side::Left, 380.0, 2560.0), 380.0);
    }
}
