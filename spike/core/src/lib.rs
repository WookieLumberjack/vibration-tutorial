//! The spike's model core (#689 item 13): the Single oscillator, live, for both front ends to drive. Plain Rust
//! with no dependencies, so it builds natively and for WebAssembly alike.

pub mod expm;
pub mod oscillator;

pub use oscillator::{Drive, Oscillator, Params};
