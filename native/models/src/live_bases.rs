//! The two masses live: `view_models/live_bases.py`, which this mirrors (its docstring has the rules). Coordinates
//! & bases' body, and State-space modes': stepped exactly as they run (`bases::Steps`) in coordinates s with x = Bs
//! (free, B = I; on a rail along u, B = u), and changed as they run, each change a physical event with its energy
//! booked:
//!
//! - `set_system`: a spring changed keeps x and v, booking ½xᵀΔKx; a mass changed drops or captures its piece
//!   (`chain::change_pieces` with the pieces B), keeping BᵀMv through a capture.
//! - `set_rail`: put on a rail, turned, or taken away; the rail's impulse keeps uᵀMv, its jumps the hand's work.
//! - `hold(x)` / `hold_state(x, v)` then `let_go`: a hand holds the masses (its work `released`).
//! - `advance`: step on (nothing while held), the samples into `record`.
//!
//! `energy_view` shows the balance closing through every change.

use crate::bases::{M2, Steps, TwoMass, transformed, unit};
use crate::chain::change_pieces;
use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::oscillator::peaks;
use crate::stepping::Stepper;

pub const N_COLUMNS: usize = 12;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x1",
    "x2",
    "v1",
    "v2",
    "kinetic",
    "potential",
    "dissipated",
    "released",
    "spring_work",
    "capture_loss",
    "carried_off",
    "rail_work",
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
    pub rail_work: f64,
}

fn mul(a: &M2, v: &[f64; 2]) -> [f64; 2] {
    [a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1]]
}

fn dot(a: &[f64; 2], b: &[f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// ½ vᵀMv + ½ xᵀKx.
fn stored_in(p: &TwoMass, x: &[f64; 2], v: &[f64; 2]) -> f64 {
    let (m, _, k) = p.matrices();
    0.5 * dot(v, &mul(&m, v)) + 0.5 * dot(x, &mul(&k, x))
}

pub struct LiveBases {
    pub system: TwoMass,
    pub rail: Option<[f64; 2]>, // the rail's unit direction, or None: free
    pub record: Record<N_COLUMNS>,
    pub held: Option<[f64; 2]>,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub books: Books,
    pub steps: Steps,
}

impl LiveBases {
    pub fn new(system: TwoMass, capacity: usize) -> Self {
        let mut live = Self {
            system,
            rail: None,
            record: Record::new(capacity),
            held: None,
            changed_at: 0.0,
            edits: Vec::new(),
            books: Books::default(),
            steps: Steps::new(
                vib_kernels::linalg::Mat::eye(1),
                vib_kernels::linalg::Mat::zeros(1, 1),
                vib_kernels::linalg::Mat::eye(1),
                None,
                0.0,
            ),
        };
        live.steps = live.stepper(vec![0.0; 4], 0.0, 0.0);
        live
    }

    /// B's columns: x = Bs (the identity's, free; the rail's direction on one).
    pub fn basis(&self) -> Vec<[f64; 2]> {
        match self.rail {
            None => vec![[1.0, 0.0], [0.0, 1.0]],
            Some(u) => vec![u],
        }
    }

    fn stepper(&self, z: Vec<f64>, t: f64, lost: f64) -> Steps {
        let (m, c, k) = self.system.matrices();
        let b = self.basis();
        let mut steps = Steps::new(
            transformed(&b, &m),
            transformed(&b, &c),
            transformed(&b, &k),
            Some(z),
            t,
        );
        steps.dissipated = lost;
        steps
    }

    pub fn t(&self) -> f64 {
        self.steps.t
    }

    pub fn s(&self) -> Vec<f64> {
        self.steps.z[..self.steps.n].to_vec()
    }

    pub fn s_dot(&self) -> Vec<f64> {
        self.steps.z[self.steps.n..].to_vec()
    }

    fn lift(&self, s: &[f64]) -> [f64; 2] {
        let mut x = [0.0; 2];
        for (u, si) in self.basis().iter().zip(s) {
            x[0] += u[0] * si;
            x[1] += u[1] * si;
        }
        x
    }

    pub fn x(&self) -> [f64; 2] {
        self.lift(&self.s())
    }

    pub fn v(&self) -> [f64; 2] {
        self.lift(&self.s_dot())
    }

    pub fn stored(&self) -> f64 {
        stored_in(&self.system, &self.x(), &self.v())
    }

    /// The stepper rebuilt for the system and rail now, from (s, s'), the clock and the loss carried on.
    fn restart(&mut self, s: &[f64], s_dot: &[f64]) {
        let z = s.iter().chain(s_dot).copied().collect();
        self.steps = self.stepper(z, self.t(), self.steps.dissipated);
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

    /// A live change of m, k or c (see the module).
    pub fn set_system(&mut self, system: TwoMass) {
        if system == self.system {
            return;
        }
        let old = self.system;
        let x = self.x();
        let b = self.basis();
        // each mass's speed is B ṡ: a lighter one's piece leaves at it, then a heavier one captures, keeping BᵀMv
        let pieces: Vec<Vec<f64>> = (0..2).map(|i| b.iter().map(|u| u[i]).collect()).collect();
        let change = change_pieces(&[old.m1, old.m2], &[system.m1, system.m2], &self.s_dot(), &pieces);
        self.books.carried_off += change.carried_off;
        self.books.capture_loss += change.capture_loss;
        let (_, _, k_old) = old.matrices();
        let (_, _, k_new) = system.matrices();
        let dk = [
            [k_new[0][0] - k_old[0][0], k_new[0][1] - k_old[0][1]],
            [k_new[1][0] - k_old[1][0], k_new[1][1] - k_old[1][1]],
        ];
        self.books.spring_work += 0.5 * dot(&x, &mul(&dk, &x));
        self.system = system;
        let s = self.s();
        self.restart(&s, &change.rates);
        self.mark_change();
    }

    /// Put the masses on a rail along `u`, turn the rail to `u`, or take it away (None): see the module.
    pub fn set_rail(&mut self, u: Option<[f64; 2]>) {
        let Some(u) = u else {
            if self.rail.is_none() {
                return;
            }
            let (x, v) = (self.x(), self.v());
            self.rail = None;
            self.restart(&x, &v);
            self.mark_change();
            return;
        };
        let u = unit(u);
        if let Some(r) = self.rail
            && (u[0] - r[0]).abs() <= 1e-12
            && (u[1] - r[1]).abs() <= 1e-12
        {
            return;
        }
        let before = self.stored();
        let (m, _, _) = self.system.matrices();
        let v = self.v();
        let mut s = match self.rail {
            Some(_) => self.s()[0],
            None => dot(&u, &self.x()),
        };
        if let Some(r) = self.rail
            && dot(&u, &r) < 0.0
        {
            s = -s; // the rail's direction flipped over (`unit`'s sign): the point stays on the same side
        }
        let mut s_dot = dot(&u, &mul(&m, &v)) / dot(&u, &mul(&m, &u)); // the rail's impulse keeps uᵀMv
        self.rail = Some(u);
        if self.held.is_some() {
            self.held = Some([u[0] * s, u[1] * s]);
            s_dot = 0.0;
        }
        self.restart(&[s], &[s_dot]);
        self.books.rail_work += self.stored() - before;
        self.mark_change();
    }

    /// A hand holds the masses still at x (on a rail, at its nearest place on it).
    pub fn hold(&mut self, x: [f64; 2]) {
        let before = self.stored();
        let s: Vec<f64> = match self.rail {
            None => x.to_vec(),
            Some(u) => vec![dot(&u, &x)],
        };
        self.held = Some(self.lift(&s));
        self.restart(&s, &vec![0.0; s.len()]);
        self.books.released += self.stored() - before;
    }

    /// A hand holds the masses at x moving at v, frozen there until `let_go` (free only).
    pub fn hold_state(&mut self, x: [f64; 2], v: [f64; 2]) {
        assert!(self.rail.is_none(), "a state is held whole only off the rail");
        let before = self.stored();
        self.held = Some(x);
        self.restart(&x, &v);
        self.books.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        self.held = None;
        self.changed_at = self.t();
    }

    /// Back to t = 0 at rest, the record and books cleared; the system and rail as they are.
    pub fn reset(&mut self) {
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.held = None;
        self.books = Books::default();
        let n = self.basis().len();
        self.steps = self.stepper(vec![0.0; 2 * n], 0.0, 0.0);
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let out = self.steps.advance(duration);
        let n = self.steps.n;
        let b = self.books;
        let (m, _, k) = self.system.matrices();
        for (i, z) in out.z.iter().enumerate() {
            let (x, v) = (self.lift(&z[..n]), self.lift(&z[n..]));
            let row = [
                x[0],
                x[1],
                v[0],
                v[1],
                0.5 * dot(&v, &mul(&m, &v)),
                0.5 * dot(&x, &mul(&k, &x)),
                out.lost[i],
                b.released,
                b.spring_work,
                b.capture_loss,
                b.carried_off,
                b.rail_work,
            ];
            self.record.push(out.t[i], row);
        }
        out.t.len()
    }

    /// The record's samples after the last change: (t, rows).
    pub fn since_change(&self) -> (Vec<f64>, Vec<[f64; N_COLUMNS]>) {
        let from = self.record.t.partition_point(|t| *t <= self.changed_at);
        (
            self.record.t.range(from..).copied().collect(),
            self.record.rows.range(from..).copied().collect(),
        )
    }

    /// The rail's frequency as measured since the last change, from the peaks of s, maximum to maximum (Hz), or
    /// None before two peaks (or off the rail).
    pub fn rail_hz(&self) -> Option<f64> {
        let u = self.rail?;
        let (t, y) = self.since_change();
        if t.len() < 8 {
            return None;
        }
        let s: Vec<f64> = y.iter().map(|r| r[0] * u[0] + r[1] * u[1]).collect();
        let (mut times, _) = peaks(&t, &s);
        if times.len() < 2 {
            let minus: Vec<f64> = s.iter().map(|v| -v).collect();
            times = peaks(&t, &minus).0; // plucked the other way: its first maximum is a minimum of s
        }
        if times.len() < 2 {
            return None;
        }
        Some((times.len() - 1) as f64 / (times[times.len() - 1] - times[0]))
    }
}

impl Stepper for LiveBases {
    fn t(&self) -> f64 {
        self.steps.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveBases::advance(self, duration)
    }
}

/// The energy balance over the record and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let end = rows.last()?;
    let column = |f: &dyn Fn(&[f64; N_COLUMNS]) -> f64| rows.iter().map(f).collect::<Vec<f64>>();
    let c = col;
    let stored = column(&|r| r[c("kinetic")] + r[c("potential")]);
    let put_in = column(&|r| r[c("released")] + r[c("rail_work")]);
    let taken_out = column(&|r| r[c("dissipated")]);
    let changes = column(&|r| r[c("spring_work")] - r[c("capture_loss")] - r[c("carried_off")]);
    let ledger = vec![
        EnergyRow::new("Put in by your hand", end[c("released")], "muted"),
        EnergyRow::new("Keeping one arrow", end[c("rail_work")], "force"),
        EnergyRow::new("Changing the springs", end[c("spring_work")], "energy.potential"),
        EnergyRow::new("Lost capturing mass", -end[c("capture_loss")], "energy.added"),
        EnergyRow::new("Carried off by mass", -end[c("carried_off")], "energy.added"),
        EnergyRow::new("Taken out by the dampers", -end[c("dissipated")], "energy.dissipated"),
        EnergyRow::new("Stored now", stored[stored.len() - 1], "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        put_in,
        taken_out,
        changes,
        ledger,
        "what was put in, less what was taken out, with the changes' own terms",
    ))
}
