//! A page's Things to try, as `lesson.TrialBox(ask_after_play=True)` runs them: a combo of setups to go back to, the
//! picked one's note under it. Predictions come after play: until the reader has handled the system a pick runs at
//! once; then a trial not yet tried (or tried before play) asks its question first, its choices in the order the
//! Python shows them, and *Just run it* always beside them; a line invites the next such question. A `Placement`
//! is answered by a line the reader drags on the page's plot (the page draws it; `placing` is its value), then
//! *That's my guess*. The trials themselves come from `native/data/<page>.json`.
//!
//! A note's result is held back (#950 B8, C-8): `<then>` in a note splits what the trial sets up from what it
//! shows, and the second part waits until the reader has watched: the run paused, `RESULT_AFTER_S` of it run (or as
//! long since the pick on a page with nothing to run), or *What happens* clicked. A trial whose prediction was just
//! asked shows it whole, the answer given. The shell tells the box how the page is running each frame (`watch`).

use std::collections::BTreeSet;

use eframe::egui;
use serde_json::Value;
use vib_models::text::number;

use crate::rich;

#[derive(Clone, Debug)]
pub enum Ask {
    Choices {
        prompt: String,
        choices: Vec<String>,
        answer: usize,
        why: Vec<String>,
        order: Vec<usize>,
    },
    Placement {
        prompt: String,
        answer: f64,
        span: (f64, f64),
        low: String,
        high: String,
        tolerance: f64,
        scale: f64,
        unit: String,
        log: bool, // on a log axis: the line starts at the span's geometric middle
    },
}

impl Ask {
    pub fn from_json(v: &Value) -> Option<Self> {
        if v.is_null() {
            return None;
        }
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        let f = |k: &str| v[k].as_f64().unwrap_or_default();
        if v.get("placement").is_some() {
            let span = &v["span"];
            return Some(Ask::Placement {
                prompt: s("prompt"),
                answer: f("answer"),
                span: (span[0].as_f64()?, span[1].as_f64()?),
                low: s("low"),
                high: s("high"),
                tolerance: f("tolerance"),
                scale: f("scale"),
                unit: s("unit"),
                log: v["log"].as_bool().unwrap_or(false),
            });
        }
        let strings = |k: &str| {
            v[k].as_array()
                .map(|a| a.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect())
                .unwrap_or_default()
        };
        Some(Ask::Choices {
            prompt: s("prompt"),
            choices: strings("choices"),
            answer: v["answer"].as_u64()? as usize,
            why: strings("why"),
            order: v["order"]
                .as_array()?
                .iter()
                .filter_map(|i| i.as_u64().map(|i| i as usize))
                .collect(),
        })
    }

    pub fn prompt(&self) -> &str {
        match self {
            Ask::Choices { prompt, .. } | Ask::Placement { prompt, .. } => prompt,
        }
    }
}

/// What the box asks the page to do this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Run {
    Trial(usize),
    StartPlacing(f64, (f64, f64)), // the line's start and the span
    StopPlacing,
}

/// A page's controls' tips from its export (`data["tips"]`), by control.
/// Play on a page with no clock to count it by (FRF matrix, Modal coupling, CMS; #1073 WLK-4): what the reader can
/// change, as the page's key gives it, moved from where a trial, a setup or Defaults last put it. The key is taken
/// at the end of the frame after the load, once the page has fitted what it loaded.
#[derive(Debug)]
pub struct Moved<K> {
    loaded: Option<K>,
}

impl<K> Default for Moved<K> {
    fn default() -> Self {
        Self { loaded: None }
    }
}

impl<K: PartialEq> Moved<K> {
    /// A trial, a setup or Defaults has just put the page where it is: the next `played` takes its key.
    pub fn loaded(&mut self) {
        self.loaded = None;
    }

    /// At the end of a frame: whether the reader has moved the page from its last load (the first call after one
    /// only notes where it is).
    pub fn played(&mut self, now: K) -> bool {
        match &self.loaded {
            None => {
                self.loaded = Some(now);
                false
            }
            Some(k) => *k != now,
        }
    }
}

pub fn tips(data: &Value) -> std::collections::HashMap<String, String> {
    data["tips"]
        .as_object()
        .map(|o| {
            o.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// `<then>` in a trial's note: what comes before it is shown at the pick, what comes after once the reader has
/// watched.
pub const THEN: &str = "<then>";

/// The seconds a trial's run goes (or a page with nothing to run is looked at) before its result shows.
pub const RESULT_AFTER_S: f64 = 8.0;

/// A trial's note split at `THEN`: what it sets up, and what it shows (empty without one).
pub fn split(note: &str) -> (&str, &str) {
    match note.split_once(THEN) {
        Some((setup, result)) => (setup.trim_end(), result.trim_start()),
        None => (note, ""),
    }
}

pub struct TrialBox {
    pub names: Vec<String>,
    pub notes: Vec<String>,
    pub asks: Vec<Option<Ask>>,
    pub played: bool,
    pub tried: BTreeSet<usize>,
    pub early: BTreeSet<usize>, // run before play without their question: asked once the reader has played
    pub asking: Option<usize>,
    pub placing: Option<f64>, // a Placement's line, while it's asked
    pub guessed: Option<f64>, // the guess, left on the plot after the trial runs
    pub picked: Option<usize>,
    note: String,
    verdict: String,
    held: String,       // the picked trial's result, until the reader has watched (`watch`)
    since: Option<f64>, // when its watching started (the run going, or the pick on a page with no run)
    was_running: bool,  // whether the page ran last frame
    // what was last brought into view (the trial picked, asked, answered): a change scrolls the pane to it once
    in_view: (Option<usize>, Option<usize>, bool),
}

impl TrialBox {
    pub fn new(names: Vec<String>, notes: Vec<String>, asks: Vec<Option<Ask>>) -> Self {
        Self {
            names,
            notes,
            asks,
            played: false,
            tried: BTreeSet::new(),
            early: BTreeSet::new(),
            asking: None,
            placing: None,
            guessed: None,
            picked: None,
            note: String::new(),
            verdict: String::new(),
            held: String::new(),
            since: None,
            was_running: false,
            in_view: (None, None, false),
        }
    }

    /// Trial `i`'s note shown: whole when `whole` (its prediction just asked), else what it sets up, its result held.
    fn show(&mut self, i: usize, whole: bool) {
        let (setup, result) = split(&self.notes[i]);
        if whole || result.is_empty() {
            self.note = format!("{setup} {result}").trim().to_string();
            self.held.clear();
        } else {
            self.note = setup.to_string();
            self.held = result.to_string();
        }
        self.since = None;
    }

    /// The note showing under the combo.
    pub fn note(&self) -> &str {
        &self.note
    }

    /// The held result, if any (shown under *What happens* once it's let go).
    pub fn held(&self) -> &str {
        &self.held
    }

    /// Let the held result go: shown after what the trial sets up.
    pub fn reveal(&mut self) {
        if !self.held.is_empty() {
            self.note = format!("{} {}", self.note, std::mem::take(&mut self.held));
        }
    }

    /// The page as it is this frame, `now` s on the app's clock: whether it has a run, and whether it's running. A
    /// held result goes once the run is paused after going, or has gone `RESULT_AFTER_S` (with no run, that long
    /// since the pick). The seconds until it goes, while it's waiting on the clock (for the shell to wake then).
    pub fn watch(&mut self, motion: bool, running: bool, now: f64) -> Option<f64> {
        let paused = self.was_running && !running;
        self.was_running = running;
        if self.held.is_empty() {
            return None;
        }
        if paused {
            self.reveal();
            return None;
        }
        if !motion || running {
            let since = *self.since.get_or_insert(now);
            if now - since >= RESULT_AFTER_S {
                self.reveal();
                return None;
            }
            return Some(RESULT_AFTER_S - (now - since));
        }
        self.since = None; // not running: the clock waits for the run
        None
    }

    /// The box over a page's exported trials (`data["trials"]`, each one's prediction under "predict"), with the names
    /// and notes the page parsed from them, in their order.
    pub fn exported(trials: &[Value], names: Vec<String>, notes: Vec<String>) -> Self {
        Self::new(
            names,
            notes,
            trials.iter().map(|t| Ask::from_json(&t["predict"])).collect(),
        )
    }

    /// Whether trial i has a prediction to ask (once the reader has played).
    pub fn predicts(&self, i: usize) -> bool {
        self.asks.get(i).is_some_and(Option::is_some)
    }

    /// The trial "Now predict" invites: the first with a prediction not yet run at all. One run early, before play,
    /// has shown its result, so it isn't invited, though picking it again still asks (#1073 WLK-3).
    pub fn invited(&self) -> Option<usize> {
        if !self.played || self.asking.is_some() {
            return None;
        }
        (0..self.names.len()).find(|&i| self.predicts(i) && !self.tried.contains(&i))
    }

    /// Whether picking trial i asks its prediction first.
    pub fn asks(&self, i: usize) -> bool {
        self.asks[i].is_some() && self.played && (!self.tried.contains(&i) || self.early.contains(&i))
    }

    /// Trial i picked: asked first, or run (what the page must do).
    pub fn pick(&mut self, i: usize) -> Option<Run> {
        self.picked = Some(i);
        self.guessed = None;
        self.verdict.clear();
        if !self.asks(i) {
            return Some(self.run(i, false));
        }
        self.asking = Some(i);
        self.note.clear();
        if let Some(Ask::Placement { span, log, .. }) = &self.asks[i] {
            let start = if *log {
                (span.0 * span.1).sqrt()
            } else {
                (span.0 + span.1) / 2.0
            };
            self.placing = Some(start);
            return Some(Run::StartPlacing(start, *span));
        }
        None
    }

    /// Trial `i`'s note shown, as a page's `load_trial` shows it, nothing asked.
    pub fn show_note(&mut self, i: usize) {
        self.asking = None;
        self.show(i, false);
    }

    fn run(&mut self, i: usize, asked: bool) -> Run {
        if self.asks[i].is_some() {
            if !asked && !self.played {
                self.early.insert(i);
            } else {
                self.early.remove(&i);
            }
        }
        self.tried.insert(i);
        self.asking = None;
        self.show(i, asked && !self.verdict.is_empty());
        Run::Trial(i)
    }

    /// The prediction being asked answered by choice `choice`: the verdict, then the trial.
    pub fn answer(&mut self, choice: usize) -> Option<Run> {
        let i = self.asking?;
        let Some(Ask::Choices {
            choices, answer, why, ..
        }) = &self.asks[i]
        else {
            return None;
        };
        self.verdict = if choice == *answer {
            "<b>✓ Right.</b> Here it is:".into()
        } else if !why.is_empty() {
            format!(
                "<b>✗ Not quite:</b> it's <i>{}</i>. {} Here it is:",
                choices[*answer], why[choice]
            )
        } else {
            format!("<b>✗ Not quite:</b> it's <i>{}</i>. See why:", choices[*answer])
        };
        Some(self.run(i, true))
    }

    /// The Placement being asked answered by its line where it is.
    pub fn place(&mut self) -> Vec<Run> {
        let (Some(i), Some(guess)) = (self.asking, self.placing) else {
            return vec![];
        };
        let Some(Ask::Placement {
            answer,
            low,
            high,
            tolerance,
            scale,
            unit,
            ..
        }) = &self.asks[i]
        else {
            return vec![];
        };
        let shown = |v: f64| format!("{} {unit}", number(v * scale, 3)).trim().to_string();
        let said = format!("You placed it at {}; it's {}.", shown(guess), shown(*answer));
        self.verdict = if (guess - answer).abs() <= tolerance * answer.abs() {
            format!("<b>✓ Close:</b> {said} Here it is:")
        } else {
            format!(
                "<b>✗ Not quite:</b> {said} {} Here it is:",
                if guess < *answer { low } else { high }
            )
        };
        self.placing = None;
        self.guessed = Some(guess);
        vec![Run::StopPlacing, self.run(i, true)]
    }

    pub fn skip(&mut self) -> Vec<Run> {
        let Some(i) = self.asking else { return vec![] };
        let mut out = vec![];
        if self.placing.take().is_some() {
            out.push(Run::StopPlacing);
        }
        out.push(self.run(i, true));
        out
    }

    /// The next (`by` = 1) or previous (−1) trial, as if picked (◂ ▸, Alt+PgDown/PgUp): from the prompt, the
    /// first. It stops at the ends.
    pub fn step(&mut self, by: i32) -> Option<Run> {
        let last = self.names.len() as i32 - 1;
        let to = match self.picked {
            None if by < 0 => return None,
            None => 0,
            Some(now) => (now as i32 + by).clamp(0, last),
        };
        if self.picked == Some(to as usize) {
            return None;
        }
        self.pick(to as usize)
    }

    /// Back as it opened (Defaults, a new setup from elsewhere).
    /// Back at the prompt, as Defaults leaves it: nothing picked, asked or noted. What the reader has played
    /// and tried is kept.
    pub fn unpick(&mut self) {
        self.clear();
        self.picked = None;
    }

    pub fn clear(&mut self) {
        self.note.clear();
        self.held.clear();
        self.since = None;
        self.verdict.clear();
        self.asking = None;
        self.placing = None;
        self.guessed = None;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, tip: &str) -> Vec<Run> {
        let mut out = Vec::new();
        crate::controls::heading(ui, "Things to try");
        let shown = self.picked.map_or("Pick one…".to_string(), |i| self.names[i].clone());
        let mut chosen = None;
        let mut step = 0;
        let row = ui.horizontal(|ui| {
            // the combo takes what the two buttons leave: a row any wider would widen its panel every frame
            let font = egui::TextStyle::Button.resolve(ui.style());
            let glyph =
                |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.into(), font.clone(), egui::Color32::WHITE).size().x);
            let s = ui.spacing();
            let button = |w: f32| (w + 2.0 * s.button_padding.x).max(s.interact_size.y);
            let buttons = button(glyph("◂")) + button(glyph("▸")) + 2.0 * s.item_spacing.x + 1.0;
            let combo = egui::ComboBox::from_id_salt("trials")
                .selected_text(shown)
                .width((ui.available_width() - buttons).max(60.0))
                // a long name cut with "…", not widening the box: its pane kept the width, Defaults too (#950 A11)
                .truncate()
                .show_ui(ui, |ui| {
                    for (i, name) in self.names.iter().enumerate() {
                        let mark = if self.tried.contains(&i) { "✓ " } else { "" };
                        if ui
                            .selectable_label(self.picked == Some(i), format!("{mark}{}. {name}", i + 1))
                            .clicked()
                        {
                            chosen = Some(i);
                        }
                    }
                })
                .response;
            // named for a screen reader without a label in view, as the Python's combo
            combo.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Trial"));
            rich::tip(combo, tip);
            let (back, on) = (
                self.picked.is_some_and(|i| i > 0),
                self.picked.is_none_or(|i| i + 1 < self.names.len()),
            );
            let b = ui
                .add_enabled(back, egui::Button::new("◂"))
                .on_hover_text("The Thing to try before this one (Alt+PgUp).");
            accessible(&b, "Previous thing to try");
            if b.clicked() {
                step = -1;
            }
            let n = ui
                .add_enabled(on, egui::Button::new("▸"))
                .on_hover_text("The next Thing to try: they build on each other in this order (Alt+PgDown).");
            accessible(&n, "Next thing to try");
            if n.clicked() {
                step = 1;
            }
        });
        let _ = row;
        if let Some(i) = chosen {
            out.extend(self.pick(i));
        }
        if step != 0 {
            out.extend(self.step(step));
        }
        if let Some(next) = self.invited() {
            rich::label(
                ui,
                &format!(
                    "<b>Now predict:</b> <i>{}</i> asks what you'll see before it runs.",
                    self.names[next]
                ),
                true,
            );
        }
        let top = ui.cursor().top();
        if let Some(i) = self.asking {
            let ask = self.asks[i].clone().expect("asked");
            rich::label(ui, ask.prompt(), false);
            match &ask {
                Ask::Choices { choices, order, .. } => {
                    for &k in order {
                        if ui.button(rich::plain(&choices[k])).clicked() {
                            out.extend(self.answer(k));
                        }
                    }
                }
                Ask::Placement { .. } => {
                    ui.label(egui::RichText::new("Drag the line on the plot to your guess.").weak());
                    if ui
                        .button("That's my guess")
                        .on_hover_text("Run the trial with the line where you've put it.")
                        .clicked()
                    {
                        out.extend(self.place());
                    }
                }
            }
            if ui.button("Just run it").clicked() {
                out.extend(self.skip());
            }
        }
        if !self.verdict.is_empty() {
            rich::label(ui, &self.verdict, false);
        }
        if !self.note.is_empty() {
            rich::label(ui, &self.note, false);
        }
        if !self.held.is_empty() {
            let r = ui.small_button("What happens").on_hover_text(
                "Show what the trial shows; it shows by itself once you've watched it run, or paused it",
            );
            if r.clicked() {
                self.reveal();
            }
        }
        // a question asked, or a note shown, below the pane's fold is scrolled into view, once (#1073 WLK-11: on
        // Signals a prediction's choices sat off-screen with nothing to say so); as little as brings it in, its top
        // first where it's taller than the pane
        let now = (self.picked, self.asking, !self.verdict.is_empty());
        if now != self.in_view {
            self.in_view = now;
            if now.0.is_some() || now.1.is_some() {
                let shown = egui::Rect::from_min_max(
                    egui::pos2(ui.min_rect().left(), top),
                    egui::pos2(ui.min_rect().right(), ui.cursor().top()),
                );
                let pane = ui.clip_rect().height();
                let align = (shown.height() > pane).then_some(egui::Align::TOP);
                ui.scroll_to_rect(shown, align);
            }
        }
        out
    }
}

/// A button's name for a screen reader, where its text (◂, ▸) says nothing.
fn accessible(r: &egui::Response, name: &str) {
    let (name, enabled) = (name.to_string(), r.enabled());
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, &name));
}
