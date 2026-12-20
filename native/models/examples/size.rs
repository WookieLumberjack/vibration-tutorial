//! What the models cost a WebAssembly build: CI builds this for wasm32-unknown-unknown (release) and holds the
//! `.wasm` to a size budget (`.github/workflows/lint.yml`). It calls the eigensolver, the largest part, so the
//! build keeps it.

use faer::{Mat, Scale};
use vib_models::rotor::RotatingFrame;

fn main() {
    let n = 8;
    let m = Mat::<f64>::identity(n, n);
    let k = Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0e5
        } else if i.abs_diff(j) == 1 {
            -1.0e5
        } else {
            0.0
        }
    });
    let c = Scale(20.0) * Mat::<f64>::identity(n, n);
    let j = Mat::from_fn(n, n, |i, j| match (i < n / 2, j < n / 2) {
        (false, true) if i - n / 2 == j => 1.0,
        (true, false) if j - n / 2 == i => -1.0,
        _ => 0.0,
    });
    let zero = Mat::<f64>::zeros(n, n);
    let r = RotatingFrame::new(m, c, k, zero.clone(), zero, j).expect("square");
    let onset = r.onset(std::hint::black_box(300.0), 61).expect("solved");
    let growth = r.growth_rate(std::hint::black_box(100.0)).expect("solved");
    std::hint::black_box((growth, onset));
}
