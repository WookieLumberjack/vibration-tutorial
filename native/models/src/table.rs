//! A table's cells as a view model gives them (`view_models/table.py`): text, a theme role's color and bold, row by
//! row; and the texts two chain pages' tables share (a damping ratio, a frequency error's color). Modal coupling's
//! views use it, and Substructuring's will.

/// One cell (`Cell`).
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub text: String,
    pub role: Option<String>, // its color, else the table's
    pub bold: bool,
    pub tip: String, // its tooltip, if any
}

impl Cell {
    pub fn new(text: String, role: Option<&str>) -> Self {
        Self {
            text,
            role: role.map(str::to_string),
            bold: false,
            tip: String::new(),
        }
    }
}

/// One row (`Row`).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub cells: Vec<Cell>,
    pub sub: String, // a subsystem's or substructure's row: "A", "B", ...
    pub mode: usize, // its mode, 0-based
}

/// A damping ratio's text (`zeta_text`).
pub fn zeta_text(zeta: Option<f64>) -> String {
    zeta.map_or("overdamped".into(), |z| format!("{z:.4}"))
}

/// A frequency error's color: good under 0.1 %, fair under 5 %, poor beyond (`error_role`).
pub fn error_role(err: f64) -> &'static str {
    if err.abs() < 1e-3 {
        "good"
    } else if err.abs() < 0.05 {
        "fair"
    } else {
        "poor"
    }
}
