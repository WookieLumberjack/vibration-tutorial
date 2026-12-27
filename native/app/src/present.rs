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
//! Working on it: `tests/shell.rs` checks F5's levels, *Show panes*, and that every page folds its panes.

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

/// A page's side pane: egui's `Panel`, folded away at the levels that fold its side.
pub struct Pane {
    panel: egui::Panel,
    side: Side,
}

/// The page's left pane (its controls), folded from level 1.
pub fn left(id: &str) -> Pane {
    Pane {
        panel: egui::Panel::left(id.to_owned()),
        side: Side::Left,
    }
}

/// The page's right pane (its tabs), folded at level 2.
pub fn right(id: &str) -> Pane {
    Pane {
        panel: egui::Panel::right(id.to_owned()),
        side: Side::Right,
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

    pub fn size_range(mut self, range: impl Into<egui::Rangef>) -> Self {
        self.panel = self.panel.size_range(range);
        self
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
        Some(self.panel.show(ui, add_contents))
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
}
