//! The matrix exponential of a small dense matrix: scaling and squaring on Padé 13 (Higham 2005), as
//! `scipy.linalg.expm` takes it for the norms the oscillator's steps have.

/// A square matrix, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            a: vec![0.0; n * n],
        }
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.a[i * n + i] = 1.0;
        }
        m
    }

    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }

    pub fn mul(&self, b: &Mat) -> Mat {
        let n = self.n;
        let mut c = Mat::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let aik = self.a[i * n + k];
                if aik != 0.0 {
                    for j in 0..n {
                        c.a[i * n + j] += aik * b.a[k * n + j];
                    }
                }
            }
        }
        c
    }

    pub fn transpose(&self) -> Mat {
        let n = self.n;
        let mut t = Mat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                t.a[j * n + i] = self.a[i * n + j];
            }
        }
        t
    }

    /// Σ cᵢ Mᵢ, the matrices all n × n.
    fn combine(terms: &[(f64, &Mat)]) -> Mat {
        let mut out = Mat::zeros(terms[0].1.n);
        for (c, m) in terms {
            for (o, v) in out.a.iter_mut().zip(&m.a) {
                *o += c * v;
            }
        }
        out
    }

    fn norm1(&self) -> f64 {
        (0..self.n)
            .map(|j| (0..self.n).map(|i| self.at(i, j).abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }

    /// X with A X = B, by LU with partial pivoting.
    fn solve(&self, b: &Mat) -> Mat {
        let n = self.n;
        let (mut a, mut x) = (self.a.clone(), b.a.clone());
        for col in 0..n {
            let p = (col..n)
                .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
                .unwrap_or(col);
            if p != col {
                for j in 0..n {
                    a.swap(col * n + j, p * n + j);
                    x.swap(col * n + j, p * n + j);
                }
            }
            let d = a[col * n + col];
            for r in col + 1..n {
                let f = a[r * n + col] / d;
                if f != 0.0 {
                    for j in col..n {
                        a[r * n + j] -= f * a[col * n + j];
                    }
                    for j in 0..n {
                        x[r * n + j] -= f * x[col * n + j];
                    }
                }
            }
        }
        for col in (0..n).rev() {
            let d = a[col * n + col];
            for j in 0..n {
                x[col * n + j] /= d;
            }
            for r in 0..col {
                let f = a[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        x[r * n + j] -= f * x[col * n + j];
                    }
                }
            }
        }
        Mat { n, a: x }
    }
}

const B: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];
const THETA13: f64 = 5.371920351148152;

/// e^A.
pub fn expm(a: &Mat) -> Mat {
    let s = (a.norm1() / THETA13).log2().ceil().max(0.0) as i32;
    let scale = 0.5f64.powi(s);
    let a = Mat {
        n: a.n,
        a: a.a.iter().map(|v| v * scale).collect(),
    };
    let i = Mat::eye(a.n);
    let a2 = a.mul(&a);
    let a4 = a2.mul(&a2);
    let a6 = a4.mul(&a2);
    let inner_u = a6.mul(&Mat::combine(&[(B[13], &a6), (B[11], &a4), (B[9], &a2)]));
    let u = a.mul(&Mat::combine(&[
        (1.0, &inner_u),
        (B[7], &a6),
        (B[5], &a4),
        (B[3], &a2),
        (B[1], &i),
    ]));
    let inner_v = a6.mul(&Mat::combine(&[(B[12], &a6), (B[10], &a4), (B[8], &a2)]));
    let v = Mat::combine(&[
        (1.0, &inner_v),
        (B[6], &a6),
        (B[4], &a4),
        (B[2], &a2),
        (B[0], &i),
    ]);
    let mut r =
        Mat::combine(&[(1.0, &v), (-1.0, &u)]).solve(&Mat::combine(&[(1.0, &v), (1.0, &u)]));
    for _ in 0..s {
        r = r.mul(&r);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rotation_and_a_decay() {
        let t = 2.0;
        let mut a = Mat::zeros(2);
        a.set(0, 1, t);
        a.set(1, 0, -t);
        let e = expm(&a);
        assert!((e.at(0, 0) - t.cos()).abs() < 1e-13 && (e.at(0, 1) - t.sin()).abs() < 1e-13);
        let mut d = Mat::zeros(3);
        d.set(0, 0, -50.0);
        d.set(1, 1, 3.0);
        d.set(1, 2, 1.0);
        d.set(2, 2, 3.0);
        let e = expm(&d);
        assert!((e.at(0, 0) / (-50f64).exp() - 1.0).abs() < 1e-10);
        assert!((e.at(1, 2) / 3f64.exp() - 1.0).abs() < 1e-13); // the Jordan block's t e^{λt}
    }
}
