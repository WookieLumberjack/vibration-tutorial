//! What the Components tab plots, for the 3D rigid body and the Gyroscope: `view_models/components.py`, which this
//! mirrors. A run's ω, L or τ as its three components in the axes picked and its size, or the inertia tensor's six
//! entries; `series` names and lays out the curves.

use crate::rotation::{M3, V3, norm};

pub const SHOWS: [&str; 4] = [
    "ω, angular velocity",
    "L, angular momentum",
    "τ, torque",
    "I, inertia tensor",
];
pub const SHOW_W: usize = 0;
pub const SHOW_L: usize = 1;
pub const SHOW_TAU: usize = 2;
pub const SHOW_I: usize = 3;
pub const UNITS: [&str; 4] = ["rad/s", "N·m·s", "N·m", "kg·m²"];
pub const SPANS: [(&str, Option<f64>); 3] = [
    ("the last 2 s", Some(2.0)),
    ("the last 10 s", Some(10.0)),
    ("the whole run", None),
];
pub const TENSOR_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// A vector's components in the axes picked, a row a sample; or the tensor in them.
#[derive(Clone, Debug, PartialEq)]
pub enum InAxes {
    Vectors(Vec<V3>),
    Tensors(Vec<M3>),
}

/// The tab's curves: (legend label, values), and the vector's size (None for the tensor).
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    pub name: String, // the left axis's: "ω"
    pub unit: String,
    pub curves: Vec<(String, Vec<f64>)>,
    pub size: Option<Vec<f64>>,
    pub size_label: String,
}

impl Series {
    /// The legend's entries, in order.
    pub fn labels(&self) -> Vec<String> {
        let mut out: Vec<String> = self.curves.iter().map(|(l, _)| l.clone()).collect();
        if self.size.is_some() {
            out.push(self.size_label.clone());
        }
        out
    }
}

/// The curves for show `show` in the axes named `names`.
pub fn series(show: usize, names: &[&str; 3], in_axes: &InAxes) -> Series {
    let symbol: String = SHOWS[show].chars().next().unwrap().to_string();
    match in_axes {
        InAxes::Tensors(t) => Series {
            name: symbol,
            unit: UNITS[show].into(),
            curves: TENSOR_PAIRS
                .iter()
                .map(|&(i, j)| {
                    (
                        format!("I {}{}", names[i], names[j]),
                        t.iter().map(|m| m[i][j]).collect(),
                    )
                })
                .collect(),
            size: None,
            size_label: String::new(),
        },
        InAxes::Vectors(v) => Series {
            curves: (0..3)
                .map(|i| (format!("{symbol} {}", names[i]), v.iter().map(|r| r[i]).collect()))
                .collect(),
            size: Some(v.iter().map(norm).collect()),
            size_label: format!("|{symbol}|"),
            name: symbol,
            unit: UNITS[show].into(),
        },
    }
}
