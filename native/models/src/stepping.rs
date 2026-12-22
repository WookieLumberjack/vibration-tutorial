//! Run pacing: `core/stepping.py`'s `StepClock` and `Stepper`, which these mirror.
//!
//! `StepClock` turns the simulated time a frame asks for into whole steps of size h and carries the part of a step
//! left over to the next call; past `most` steps a call drops the rest rather than owing it, so a slow machine
//! falls behind instead of spiralling. `Stepper` is what every live model is to a page: a clock and `advance`.
//! `Budget` holds a dear model's frames to the time a frame can spend on it (Rotor stability's).

/// An advance's most steps by default; past it the rest is dropped.
pub const MAX_STEPS: usize = 20_000;

#[derive(Clone, Debug, Default)]
pub struct StepClock {
    pub owed: f64,    // s asked for and not yet stepped (under a step)
    pub dropped: f64, // s the last call dropped past `most`
}

impl StepClock {
    /// The whole steps of size `h` that `duration` and what's owed make, at most `most` (the rest dropped).
    pub fn steps(&mut self, duration: f64, h: f64, most: usize) -> usize {
        let owed = self.owed + duration;
        let want = (owed / h + 1e-9).max(0.0) as usize; // a whole number of steps asked for stays whole
        let n = want.min(most);
        self.owed = if n == want { owed - n as f64 * h } else { 0.0 };
        self.dropped = if n == want { 0.0 } else { owed - n as f64 * h };
        n
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// A simulator as a page drives it: its clock, and `advance`, which steps on by about `duration` s and says how
/// many samples it recorded.
pub trait Stepper {
    fn t(&self) -> f64;
    fn advance(&mut self, duration: f64) -> usize;
}

/// s of computing a frame may spend on its simulation: past it a page runs slower than asked (`FRAME_BUDGET`).
pub const FRAME_BUDGET: f64 = 0.012;
const EASE: f64 = 0.2; // a cheaper measured cost's weight a frame

/// A frame's computing allowance at the measured cost of a unit of work (`core/stepping.py`'s `Budget`): a dearer
/// cost counts at once, a cheaper one gradually.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub seconds: f64,
    pub cost: f64, // s of computing a unit; 0: not measured yet
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            seconds: FRAME_BUDGET,
            cost: 0.0,
        }
    }
}

impl Budget {
    /// The units the allowance buys, or `unknown` (a probe) before any cost is measured.
    pub fn allows(&self, unknown: f64) -> f64 {
        if self.cost > 0.0 {
            self.seconds / self.cost
        } else {
            unknown
        }
    }

    /// `units` of work took `seconds`.
    pub fn spent(&mut self, seconds: f64, units: f64) {
        if units <= 0.0 {
            return;
        }
        let cost = seconds / units;
        self.cost = if cost > self.cost {
            cost
        } else {
            (1.0 - EASE) * self.cost + EASE * cost
        };
    }

    /// The work changed: measure its cost afresh.
    pub fn forget(&mut self) {
        self.cost = 0.0;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_budget_probes_then_holds_a_frame_to_its_measured_cost() {
        let mut b = Budget::default();
        assert_eq!(b.allows(0.05), 0.05, "unmeasured: the frame's own ask");
        b.spent(0.024, 0.05); // 0.48 s a simulated second: twice the budget's worth
        assert!((b.allows(0.05) - FRAME_BUDGET / 0.48).abs() < 1e-12);
        b.spent(0.0048, 0.05); // cheaper: counted in gradually
        assert!((b.cost - (0.8 * 0.48 + 0.2 * 0.096)).abs() < 1e-12);
        b.spent(0.048, 0.05); // dearer: at once
        assert!((b.cost - 0.96).abs() < 1e-12);
        b.forget();
        assert_eq!(b.allows(0.05), 0.05);
    }

    use super::*;

    #[test]
    fn a_slow_frame_carries_its_part_of_a_step() {
        let mut c = StepClock::default();
        let steps: usize = (0..10).map(|_| c.steps(0.25e-3, 1e-3, MAX_STEPS)).sum();
        assert_eq!(steps, 2);
        assert!((c.owed - 0.5e-3).abs() < 1e-15);
        assert_eq!(c.steps(1.0, 1e-3, 10), 10);
        assert_eq!(c.owed, 0.0);
        assert!(c.dropped > 0.99);
    }
}
