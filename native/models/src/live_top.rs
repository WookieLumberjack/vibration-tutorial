//! The top live: `view_models/live_top.py`, which this mirrors (its docstring has the rules). The Gyroscope's top,
//! spinning as it runs in its cup (`gyroscope::TopSimulator`) or on a table (`sliding_top::SlidingSimulator`),
//! each thing the reader does a physical event with its energy booked:
//!
//! - `start(motion, table)`: let go as `motion` says, in the cup or on `table`; the clock and the books start again.
//! - `set_top(top, table)`: a box changed the top as it turns, L (and on a table G's momentum) kept, the energy's
//!   jump booked; a change the motion can't carry (the shape, the tip) returns false: the page lets it go again.
//! - `push(torque)`: the hand's torque over `PUSH_TIME`; `spin(torque)`: the hand on the rim while held.
//! - `advance`: step on, the samples thinned to `RECORD_DT` into `record`.
//!
//! `energy_view` shows the balance closing through every push and change.

use crate::gyroscope::{MAX_STEPS_PER_ADVANCE, Motion, Top, TopSamples, TopSimulator};
use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::sliding_top::{RoundTop, SlideSamples, SlidingSimulator};
use crate::stepping::Stepper;

pub const PUSH_TIME: f64 = 0.05; // s a push's torque is held for
pub const RECORD_DT: f64 = 1e-3; // s between the samples kept
pub const CAPACITY: usize = 200_000;
pub const N_COLUMNS: usize = 22;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "ex", "ey", "ez", "mx", "my", "mz", "Lx", "Ly", "Lz", "gx", "gy", "gz", "px", "py", "jellett", "normal", "fx",
    "fy", "energy", "hand", "friction", "changes",
];
pub const AXIS: usize = 0; // the first of each group's three columns
pub const MARK: usize = 3;
pub const MOMENTUM: usize = 6;
pub const CENTRE: usize = 9;
pub const CONTACT: usize = 12; // two
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// Whether the cup's top can change from `a` to `b` as it turns: the same kind of plate.
pub fn same_shape(a: &Top, b: &Top) -> bool {
    a.shape == b.shape
}

/// The simulator: in the cup, or on a table.
#[derive(Clone, Debug)]
pub enum Sim {
    Cup(TopSimulator),
    Table(SlidingSimulator),
}

pub struct LiveTop {
    pub motion: Motion,
    pub table: Option<RoundTop>,
    pub sim: Sim,
    pub record: Record<N_COLUMNS>,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub changes: f64,
    bin: f64, // the last kept sample's RECORD_DT bin
}

impl LiveTop {
    pub fn new(motion: Option<Motion>, table: Option<RoundTop>, capacity: usize) -> Self {
        let motion = motion.unwrap_or(Motion::new(Top::default(), 0.0, 0.3, 0.0));
        let mut live = Self {
            motion,
            table,
            sim: Sim::Cup(TopSimulator::new(motion)),
            record: Record::new(capacity),
            edits: Vec::new(),
            changed_at: 0.0,
            changes: 0.0,
            bin: 0.0,
        };
        live.start(motion, table);
        live
    }

    pub fn on_table(&self) -> bool {
        matches!(self.sim, Sim::Table(_))
    }

    /// s of the time last asked for that the step budget left out.
    pub fn dropped(&self) -> f64 {
        match &self.sim {
            Sim::Cup(s) => s.dropped(),
            Sim::Table(s) => s.dropped(),
        }
    }

    /// Why a top on the table stopped (it hops, its rim touches), or "".
    pub fn stopped(&self) -> &'static str {
        match &self.sim {
            Sim::Table(s) => s.event.map_or("", |e| e.name()),
            Sim::Cup(_) => "",
        }
    }

    /// The first sample after `t0` (not at it): `live_run.after`'s.
    pub fn after(&self, t0: f64) -> usize {
        self.record.t.partition_point(|t| *t <= t0)
    }

    /// The first sample after the last change (`changed_at`): `LiveRun.since_change`'s.
    pub fn since_change(&self) -> usize {
        self.after(self.changed_at)
    }

    /// The latest sample's row.
    pub fn last(&self) -> &[f64; N_COLUMNS] {
        self.record.rows.back().expect("a sample from the start")
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark(&mut self) {
        let t = self.t();
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    /// A change now (or something new from `at`, if later): measured from, and marked.
    fn mark_change(&mut self, at: Option<f64>) {
        self.changed_at = at.unwrap_or(self.t()).max(self.changed_at);
        self.mark();
    }

    /// Let it go from the start: the record and the books start again.
    pub fn start(&mut self, motion: Motion, table: Option<RoundTop>) {
        (self.motion, self.table) = (motion, table);
        self.sim = match table {
            None => Sim::Cup(TopSimulator::new(motion)),
            Some(t) => Sim::Table(SlidingSimulator::new(t, motion.spin, motion.tilt)),
        };
        self.record.t.clear();
        self.record.rows.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.changes = 0.0;
        self.bin = 0.0;
        let now = self.now();
        self.keep(now);
    }

    /// A live change: true if the motion carries on, false if it must be let go again.
    pub fn set_top(&mut self, top: Top, table: Option<RoundTop>) -> bool {
        match &mut self.sim {
            Sim::Table(sim) => {
                let Some(t) = table else { return false };
                if (t.offset, t.radius, t.rim) != (sim.top.offset, sim.top.radius, sim.top.rim) {
                    return false;
                }
                if t == sim.top {
                    return true;
                }
                self.changes += sim.set_top(t).expect("its shape kept");
                self.table = Some(t);
            }
            Sim::Cup(sim) => {
                if table.is_some() || !same_shape(&top, &sim.motion.top) {
                    return false;
                }
                if top == sim.motion.top {
                    return true;
                }
                self.changes += sim.set_top(top);
            }
        }
        self.motion.top = top;
        self.mark_change(None);
        let now = self.now();
        self.keep(now);
        true
    }

    /// The hand's torque (N·m, in space) over PUSH_TIME from now.
    pub fn push(&mut self, torque: [f64; 3]) {
        if torque.iter().all(|v| *v == 0.0) {
            return;
        }
        match &mut self.sim {
            Sim::Cup(s) => s.push(torque, PUSH_TIME),
            Sim::Table(s) => s.push(torque, PUSH_TIME),
        }
        let at = self.t() + PUSH_TIME;
        self.mark_change(Some(at)); // what it does after the push is the new stretch
    }

    fn axial(&self) -> f64 {
        match &self.sim {
            Sim::Cup(s) => s.axial,
            Sim::Table(s) => s.axial(),
        }
    }

    /// The hand on the rim: a torque about the axis (N·m, + with the spin) while held; 0 lets go.
    pub fn spin(&mut self, torque: f64) {
        if (torque != 0.0) != (self.axial() != 0.0) {
            self.mark_change(None);
        }
        match &mut self.sim {
            Sim::Cup(s) => s.axial = torque,
            Sim::Table(s) => s.set_axial(torque),
        }
    }

    /// Whether the hand is on it: spinning it, or a push still going.
    pub fn held(&self) -> bool {
        let push_left = match &self.sim {
            Sim::Cup(s) => s.push_left,
            Sim::Table(s) => s.push_left,
        };
        self.axial() != 0.0 || push_left > 0.0
    }

    /// Step on by about `duration` s: the number of samples recorded.
    pub fn advance_most(&mut self, duration: f64) -> usize {
        if duration <= 0.0 {
            return 0;
        }
        let rows = match &mut self.sim {
            Sim::Cup(s) => {
                let samples = s.advance(duration);
                if samples.is_empty() {
                    return 0;
                }
                let keep = thin(&samples.t, &mut self.bin);
                let rows = cup_rows(&samples, &self.motion.top, self.changes);
                keep.into_iter().map(|k| (samples.t[k], rows[k])).collect::<Vec<_>>()
            }
            Sim::Table(s) => {
                let samples = s.advance(duration);
                (0..samples.len())
                    .map(|k| (samples.t(k), table_row(&samples, k, self.changes)))
                    .collect()
            }
        };
        let n = rows.len();
        for (t, row) in rows {
            self.record.push(t, row);
        }
        n
    }

    /// The state now, as one sample's (t, row).
    fn now(&self) -> (f64, [f64; N_COLUMNS]) {
        match &self.sim {
            Sim::Table(s) => {
                let samples = s.sample();
                (samples.t(0), table_row(&samples, 0, self.changes))
            }
            Sim::Cup(s) => {
                let [w, x, y, z] = s.q;
                let samples = TopSamples {
                    t: vec![s.t],
                    axis: vec![s.axis()],
                    mark: vec![[
                        1.0 - 2.0 * (y * y + z * z),
                        2.0 * (x * y + w * z),
                        2.0 * (x * z - w * y),
                    ]],
                    energy: vec![s.energy()],
                    momentum: vec![s.l],
                    work: vec![s.work],
                };
                (s.t, cup_rows(&samples, &self.motion.top, self.changes)[0])
            }
        }
    }

    /// A sample now (a start, a change), recorded whatever the thinning: at the same instant it replaces the last.
    fn keep(&mut self, (t, row): (f64, [f64; N_COLUMNS])) {
        if let (Some(last_t), Some(last)) = (self.record.t.back(), self.record.rows.back_mut())
            && *last_t >= t
        {
            *last = row;
            return;
        }
        self.record.push(t, row);
    }

    /// The books over the record: the energy against what it was let go with, the hand's work, the changes' and
    /// friction's.
    pub fn energy_view(&self) -> Option<EnergyView> {
        let first = self.record.rows.front()?;
        let c = col;
        let rows = &self.record.rows;
        let stored: Vec<f64> = rows.iter().map(|r| r[c("energy")]).collect();
        let start = stored[0];
        let put_in: Vec<f64> = rows.iter().map(|r| start + r[c("hand")] - first[c("hand")]).collect();
        let taken_out: Vec<f64> = rows.iter().map(|r| r[c("friction")] - first[c("friction")]).collect();
        let changes: Vec<f64> = rows.iter().map(|r| r[c("changes")] - first[c("changes")]).collect();
        let last = |v: &[f64]| v[v.len() - 1];
        let shown = vec![
            EnergyRow::new("Let go with", start, "muted"),
            EnergyRow::new("Put in by your hand", last(&put_in) - start, "force"),
            EnergyRow::new("Changing the top", last(&changes), "energy.added"),
            EnergyRow::new("Taken out by friction", -last(&taken_out), "energy.dissipated"),
            EnergyRow::new("Stored now", last(&stored), "energy.stored"),
        ];
        let story = "what it was let go with, plus your hand's work and the changes' own terms, less friction's";
        let t: Vec<f64> = self.record.t.iter().copied().collect();
        Some(balance(t, stored, put_in, taken_out, changes, shown, story))
    }
}

impl Stepper for LiveTop {
    fn t(&self) -> f64 {
        match &self.sim {
            Sim::Cup(s) => s.t,
            Sim::Table(s) => s.t,
        }
    }

    fn advance(&mut self, duration: f64) -> usize {
        self.advance_most(duration)
    }
}

/// The cup's samples RECORD_DT apart (the first in each new bin), and the last, so the record ends where the top is.
fn thin(t: &[f64], bin: &mut f64) -> Vec<usize> {
    let bins: Vec<f64> = t.iter().map(|v| (v / RECORD_DT).floor()).collect();
    let mut keep: Vec<usize> = (0..t.len())
        .filter(|&k| bins[k] > if k == 0 { *bin } else { bins[k - 1] })
        .collect();
    if keep.last() != Some(&(t.len() - 1)) {
        keep.push(t.len() - 1);
    }
    *bin = bins[bins.len() - 1];
    keep
}

/// The cup's samples as rows: G at the height up the axis, no contact, J, N and friction NaN (a table's).
fn cup_rows(s: &TopSamples, top: &Top, changes: f64) -> Vec<[f64; N_COLUMNS]> {
    (0..s.len())
        .map(|k| {
            let (e, m, l) = (s.axis[k], s.mark[k], s.momentum[k]);
            [
                e[0],
                e[1],
                e[2],
                m[0],
                m[1],
                m[2],
                l[0],
                l[1],
                l[2],
                top.height * e[0],
                top.height * e[1],
                top.height * e[2],
                0.0,
                0.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                s.energy[k],
                s.work[k],
                0.0,
                changes,
            ]
        })
        .collect()
}

/// A table's sample `k` as a row.
fn table_row(s: &SlideSamples, k: usize, changes: f64) -> [f64; N_COLUMNS] {
    let (e, m, l, g, p, f) = (
        s.axis(k),
        s.mark(k),
        s.momentum(k),
        s.centre(k),
        s.contact(k),
        s.friction(k),
    );
    [
        e[0],
        e[1],
        e[2],
        m[0],
        m[1],
        m[2],
        l[0],
        l[1],
        l[2],
        g[0],
        g[1],
        g[2],
        p[0],
        p[1],
        s.jellett(k),
        s.normal(k),
        f[0],
        f[1],
        s.energy(k),
        s.hand(k),
        s.work(k),
        changes,
    ]
}

/// The most steps an advance takes (`gyroscope::MAX_STEPS_PER_ADVANCE`), for a page's budget.
pub const MAX_STEPS: usize = MAX_STEPS_PER_ADVANCE;
