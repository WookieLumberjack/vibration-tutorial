//! vib_tutorial's models in plain Rust, on faer: the start of the Rust/WASM spike (#689 items 11 and 13).
//!
//! The kernels crate (`native/kernels`) holds hot loops the Python app calls; this one holds models a front end
//! other than Qt would run whole, beginning with the spike's heavy case, Rotor stability's asymmetric shaft. It
//! needs faer for a general real matrix's complex eigenvalues (the rotating frame's), which nalgebra lacks.
//!
//! Python stays the reference: each model mirrors a Python function, and `tests/golden.rs` checks it against the
//! numbers the Python keeps in `tests/golden/*.json` (`tests/golden.py` in the repo says what they hold).
//!
//! Working on it: no Python, no I/O, nothing that doesn't build for wasm32-unknown-unknown (CI builds
//! `examples/size.rs` there and holds it to a size budget). Name each model after the Python it mirrors.

pub mod rotor;

/// A model's result: a shape mismatch, or a factorization that failed, is an error naming it.
pub type Result<T> = std::result::Result<T, String>;
