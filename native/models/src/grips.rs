//! Grips on a drawn body: how a drag on the mass, the spring or the damper sets m, k or c. `view_models/grips.py`,
//! which this mirrors: a grip changes its value by a factor for a distance dragged (e times every `per` display
//! units), within its `low`…`high`; a value that can be zero snaps there below `zero_below`. `body_size` is how big
//! the mass is drawn: its side as the cube root of the mass, within `SIZE_RANGE` of the reference's.

pub const SIZE_RANGE: (f64, f64) = (0.5, 2.0);

#[derive(Clone, Debug, PartialEq)]
pub struct Grip {
    pub name: String,
    pub low: f64,
    pub high: f64,
    pub per: f64,
    pub zero_below: f64, // a value under this is zero (0: it never is)
}

impl Grip {
    pub fn new(name: &str, low: f64, high: f64, per: f64, zero_below: f64) -> Self {
        Self {
            name: name.into(),
            low,
            high,
            per,
            zero_below,
        }
    }

    fn base(&self, start: f64) -> f64 {
        if self.zero_below > 0.0 {
            start.max(self.low)
        } else {
            start
        }
    }

    /// The value a drag of `distance` (display units, + to grow) gives, from `start` where it began.
    pub fn dragged(&self, start: f64, distance: f64) -> f64 {
        let value = (self.base(start) * (distance / self.per).exp()).clamp(self.low, self.high);
        if self.zero_below > 0.0 && value < self.zero_below {
            0.0
        } else {
            value
        }
    }

    /// How far a drag from `start` takes the value to `value` (the inverse of `dragged`, on the scale).
    pub fn distance(&self, start: f64, value: f64) -> f64 {
        self.per * (value.max(self.low) / self.base(start)).ln()
    }
}

/// The mass's side as drawn, relative to the reference mass's.
pub fn body_size(mass: f64, reference: f64) -> f64 {
    (mass / reference).cbrt().clamp(SIZE_RANGE.0, SIZE_RANGE.1)
}
