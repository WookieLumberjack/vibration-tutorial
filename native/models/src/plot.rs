//! What every view's plots are made of: `view_models/plot.py`'s `Curve`, a line's or a marker's points (an empty
//! one hides a marker).

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl Curve {
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Self {
        debug_assert_eq!(x.len(), y.len(), "a curve's x and y");
        Self { x, y }
    }

    pub fn point(x: f64, y: f64) -> Self {
        Self::new(vec![x], vec![y])
    }

    pub fn empty() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}
