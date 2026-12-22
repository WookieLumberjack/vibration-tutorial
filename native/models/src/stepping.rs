//! Run pacing: `core/stepping.py`'s `StepClock` and `Stepper`, which these mirror.
//!
//! `StepClock` turns the simulated time a frame asks for into whole steps of size h and carries the part of a step
//! left over to the next call; past `most` steps a call drops the rest rather than owing it, so a slow machine
//! falls behind instead of spiralling. `Stepper` is what every live model is to a page: a clock and `advance`.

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

#[cfg(test)]
mod tests {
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
