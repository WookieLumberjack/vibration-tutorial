//! The disc on the block live: `view_models/live_disc_block.py`, which this mirrors (its docstring has the rules).
//! Deriving the equations' first body, stepped exactly as it runs (`disc_block::Steps`, stick–slip under the block
//! included) and changed as it runs, each change a physical event with its energy booked:
//!
//! - `set_system`: a spring changed keeps x, s and their speeds, booking ½Δk₁x² + ½Δk₂s²; the kinetic energy's
//!   three pieces (the block's M at ẋ, the disc's m at ẋ + ṡ, its spin I/r² at ṡ) change by
//!   `chain::change_pieces`, the momenta 𝐌q̇ kept through a capture.
//! - `hold(x, s)` then `let_go`: a hand holds the block and the disc still (its work `released`).
//! - `advance`: step on (nothing while held), the samples into `record`.
//!
//! `energy_view` shows the balance closing through every change.

use crate::chain::change_pieces;
use crate::disc_block::{DiscBlock, Steps, accelerations, contact};
use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::stepping::Stepper;

pub const N_COLUMNS: usize = 17;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x",
    "s",
    "v",
    "w",
    "floor",
    "stuck",
    "block_ke",
    "disc_ke",
    "spin_ke",
    "wall_pe",
    "axle_pe",
    "dissipated",
    "heat",
    "released",
    "spring_work",
    "capture_loss",
    "carried_off",
];
pub const CAPACITY: usize = 200_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// The ledger's books.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Books {
    pub released: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
}

pub struct LiveDiscBlock {
    pub system: DiscBlock,
    pub record: Record<N_COLUMNS>,
    pub held: Option<(f64, f64)>,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub books: Books,
    pub steps: Steps,
}

impl LiveDiscBlock {
    pub fn new(system: DiscBlock, capacity: usize) -> Self {
        Self {
            system,
            record: Record::new(capacity),
            held: None,
            changed_at: 0.0,
            edits: Vec::new(),
            books: Books::default(),
            steps: Steps::new(system, None, 0.0),
        }
    }

    pub fn t(&self) -> f64 {
        self.steps.t
    }

    /// [x, s, ẋ, ṡ].
    pub fn z(&self) -> [f64; 4] {
        self.steps.z
    }

    pub fn x(&self) -> f64 {
        self.steps.z[0]
    }

    pub fn s(&self) -> f64 {
        self.steps.z[1]
    }

    /// Whether the floor holds the block still now (held by a hand counts as not).
    pub fn stuck(&self) -> bool {
        self.held.is_none() && self.steps.stuck
    }

    /// The floor's friction on the block now (N, +x).
    pub fn floor_force(&self) -> f64 {
        if self.held.is_some() { 0.0 } else { self.steps.force() }
    }

    /// θ = s/r (rad): how far the disc has turned (with no spin, a block, it doesn't).
    pub fn angle(&self) -> f64 {
        if self.system.spin() > 0.0 {
            self.s() / self.system.radius
        } else {
            0.0
        }
    }

    /// (ẍ, s̈) now (0 while held).
    pub fn accelerations(&self) -> (f64, f64) {
        if self.held.is_some() {
            return (0.0, 0.0);
        }
        accelerations(&self.system, &self.steps.z, self.steps.force(), self.steps.stuck)
    }

    /// The block's force on the disc along its top now (N, +x): what rolling takes.
    pub fn contact(&self) -> f64 {
        contact(&self.system, self.accelerations().1)
    }

    pub fn stored(&self) -> f64 {
        self.system.stored(&self.steps.z)
    }

    /// The stepper rebuilt for the system now from z, the clock and the losses carried on.
    fn restart(&mut self, z: [f64; 4]) {
        let (t, dissipated, heat) = (self.steps.t, self.steps.dissipated, self.steps.heat);
        self.steps = Steps::new(self.system, Some(z), t);
        self.steps.dissipated = dissipated;
        self.steps.heat = heat;
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark_change(&mut self) {
        let t = self.t();
        self.changed_at = self.changed_at.max(t);
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    /// A live change (see the module).
    pub fn set_system(&mut self, system: DiscBlock) {
        if system == self.system {
            return;
        }
        let old = self.system;
        let [x, s, v, w] = self.steps.z;
        let pieces = [vec![1.0, 0.0], vec![1.0, 1.0], vec![0.0, 1.0]];
        let change = change_pieces(
            &[old.block, old.disc, old.spin()],
            &[system.block, system.disc, system.spin()],
            &[v, w],
            &pieces,
        );
        self.books.carried_off += change.carried_off;
        self.books.capture_loss += change.capture_loss;
        self.books.spring_work += 0.5 * ((system.k1 - old.k1) * x * x + (system.k2 - old.k2) * s * s);
        self.system = system;
        let rates = if self.held.is_some() {
            [0.0, 0.0]
        } else {
            [change.rates[0], change.rates[1]]
        };
        self.restart([x, s, rates[0], rates[1]]);
        self.mark_change();
    }

    /// A hand holds the block at x and the disc at s on it, still.
    pub fn hold(&mut self, x: f64, s: f64) {
        let before = self.stored();
        self.held = Some((x, s));
        self.restart([x, s, 0.0, 0.0]);
        self.books.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        if self.held.is_none() {
            return;
        }
        self.held = None;
        let z = self.steps.z;
        self.restart(z); // the floor's grip worked out from the place it's let go
        self.changed_at = self.t();
    }

    /// Back to t = 0 at rest, the record and books cleared; the system as it is.
    pub fn reset(&mut self) {
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.held = None;
        self.books = Books::default();
        self.steps = Steps::new(self.system, None, 0.0);
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let out = self.steps.advance(duration);
        let p = self.system;
        let b = self.books;
        for i in 0..out.t.len() {
            let [x, s, v, w] = out.z[i];
            let e = p.energies(x, s, v, w);
            let stuck = if p.sliding() > 0.0 && v == 0.0 { 1.0 } else { 0.0 };
            let row = [
                x,
                s,
                v,
                w,
                out.force[i],
                stuck,
                e[0],
                e[1],
                e[2],
                e[3],
                e[4],
                out.lost[i],
                out.heat[i],
                b.released,
                b.spring_work,
                b.capture_loss,
                b.carried_off,
            ];
            self.record.push(out.t[i], row);
        }
        out.t.len()
    }
}

impl Stepper for LiveDiscBlock {
    fn t(&self) -> f64 {
        self.steps.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveDiscBlock::advance(self, duration)
    }
}

/// The energy balance over the record and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let end = rows.last()?;
    let column = |name: &str| rows.iter().map(|r| r[col(name)]).collect::<Vec<f64>>();
    let stored: Vec<f64> = rows
        .iter()
        .map(|r| {
            ["block_ke", "disc_ke", "spin_ke", "wall_pe", "axle_pe"]
                .iter()
                .map(|c| r[col(c)])
                .sum()
        })
        .collect();
    let taken_out: Vec<f64> = rows.iter().map(|r| r[col("dissipated")] + r[col("heat")]).collect();
    let changes: Vec<f64> = rows
        .iter()
        .map(|r| r[col("spring_work")] - r[col("capture_loss")] - r[col("carried_off")])
        .collect();
    let last = stored[stored.len() - 1];
    let ledger = vec![
        EnergyRow::new("Put in by your hand", end[col("released")], "muted"),
        EnergyRow::new("Changing the system", changes[changes.len() - 1], "energy.added"),
        EnergyRow::new("Taken out by the dampers", -end[col("dissipated")], "energy.dissipated"),
        EnergyRow::new("Taken out by the floor's friction", -end[col("heat")], "force"),
        EnergyRow::new("Stored now", last, "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        column("released"),
        taken_out,
        changes,
        ledger,
        "what your hand put in, less what the dampers and the floor took out, with the changes' own terms",
    ))
}
