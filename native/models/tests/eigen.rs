//! The one eigensolver every model calls (`numeric::self_adjoint_eigen`, #689 item 23): no model calls faer's
//! default, whose divide and conquer from 128 rows up gets a stiff mesh's low modes wrong; and the helper gets a long
//! chain's modes to their exact values and a Hermitian matrix's to round-off, past that size.

use std::f64::consts::PI;
use std::path::PathBuf;

use faer::{Mat, c64};
use vib_models::numeric::self_adjoint_eigen;

#[test]
fn no_model_calls_faers_default_eigensolver() {
    let src: PathBuf = [env!("CARGO_MANIFEST_DIR"), "src"].iter().collect();
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&src).expect("the models' sources") {
        let path = entry.expect("a source file").path();
        let text = std::fs::read_to_string(&path).expect("a source file's text");
        for (i, line) in text.lines().enumerate() {
            if line.contains(".self_adjoint_eigen") {
                found.push(format!("{}:{}", path.file_name().unwrap().to_string_lossy(), i + 1));
            }
        }
    }
    assert!(found.is_empty(), "call numeric::self_adjoint_eigen instead: {found:?}");
}

#[test]
fn a_long_chain_lands_its_exact_modes() {
    // A fixed–fixed chain of 300 equal masses and springs (m = k = 1): λ_j = 2 − 2 cos(jπ/(n+1)) exactly.
    let n = 300;
    let a = Mat::<f64>::from_fn(n, n, |i, j| match i.abs_diff(j) {
        0 => 2.0,
        1 => -1.0,
        _ => 0.0,
    });
    let e = self_adjoint_eigen(a.as_ref()).expect("the chain's modes");
    for j in 0..n {
        let exact = 2.0 - 2.0 * ((j + 1) as f64 * PI / (n + 1) as f64).cos();
        let found = e.S()[j];
        assert!(
            (found - exact).abs() <= 1e-12 * 4.0,
            "mode {}: {found} against {exact}",
            j + 1
        );
    }
    // the lowest mode's shape is a half sine
    let u = e.U();
    let sign = u[(n / 2, 0)].signum();
    let norm = (2.0 / (n + 1) as f64).sqrt();
    for i in 0..n {
        let exact = norm * ((i + 1) as f64 * PI / (n + 1) as f64).sin();
        assert!((sign * u[(i, 0)] - exact).abs() < 1e-10, "the first shape at {i}");
    }
}

#[test]
fn a_hermitian_matrix_past_128_rows_decomposes_to_round_off() {
    let n = 160;
    let entry = |i: usize, j: usize| {
        let (p, q) = (i.min(j) as f64, i.max(j) as f64);
        let re = (1.3 * p + 0.7 * q).sin() + if i == j { 0.1 * p } else { 0.0 };
        let im = if i == j { 0.0 } else { (0.9 * p - 0.4 * q).cos() };
        if i >= j { c64::new(re, im) } else { c64::new(re, -im) }
    };
    let a = Mat::<c64>::from_fn(n, n, entry);
    let e = self_adjoint_eigen(a.as_ref()).expect("its eigenvalues");
    let (s, u) = (e.S(), e.U());
    let top = (0..n).fold(0.0f64, |m, i| m.max(s[i].re.abs()));
    for k in 0..n {
        assert!(s[k].im.abs() <= 1e-12 * top, "eigenvalue {k} is real");
        if k > 0 {
            assert!(s[k].re >= s[k - 1].re, "ascending at {k}");
        }
        let residual = (0..n)
            .map(|i| {
                let au: c64 = (0..n).map(|j| a[(i, j)] * u[(j, k)]).sum();
                (au - u[(i, k)] * s[k].re).norm()
            })
            .fold(0.0f64, f64::max);
        assert!(residual <= 1e-11 * top, "A u = λ u for mode {k}: {residual}");
    }
}
