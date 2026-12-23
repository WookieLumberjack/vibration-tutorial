//! Torsional vibration of a drive train (`core/torsional.py`): disks on shafts, and gear meshes between them.
//!
//! Each disk's angle is in its own shaft's direction of turning, so a mesh with z_in teeth on the motor's side and
//! z_out on the far side turns the far shaft at s = z_in / z_out times the near one's speed. A mesh keeps both gears'
//! inertias and joins them by a spring along the line of action on δ = r_in θ_in − r_out θ_out − e. Referred to the
//! motor's shaft (`referred`) the train is a plain chain with the same frequencies; with every mesh rigid as well
//! (`rigid_gears`) each pair of gears is one inertia, the n² reflection. The modes come from K φ = ω² M φ (the
//! rigid-body one left out), the steady response to each speed-proportional order from one complex solve a speed
//! (`forced_response`), and the criticals from where the orders' lines cross the flat natural frequencies.

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::continuum::generalized_eigen;
use crate::text::number;
use crate::transient::linspace;

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const RIGID_HZ: f64 = 1e-6; // a mode below this (relative to the highest) is the rigid-body one

/// Whether x > 0 (false for NaN, as Python's `not x > 0` checks).
pub fn positive(x: f64) -> bool {
    x > 0.0
}

/// An inertia on the train (kg·m²), with an optional damper to ground (N·m·s/rad).
#[derive(Clone, Debug, PartialEq)]
pub struct Disc {
    pub name: String,
    pub inertia: f64,
    pub damping: f64,
}

impl Disc {
    pub fn new(name: &str, inertia: f64, damping: f64) -> Self {
        Disc {
            name: name.into(),
            inertia,
            damping,
        }
    }
}

/// A shaft or coupling between two disks: torsional stiffness (N·m/rad) and damping (N·m·s/rad).
#[derive(Clone, Debug, PartialEq)]
pub struct Shaft {
    pub stiffness: f64,
    pub damping: f64,
    pub name: String,
}

impl Shaft {
    pub fn new(stiffness: f64, damping: f64, name: &str) -> Self {
        Shaft {
            stiffness,
            damping,
            name: name.into(),
        }
    }
}

/// A gear mesh: teeth on the motor's side and the far side, the near gear's base radius (m), the mesh's stiffness
/// (N/m) and damping (N·s/m) along the line of action, and the transmission error's amplitude (m) at tooth-pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub teeth_in: u32,
    pub teeth_out: u32,
    pub base_radius: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub error: f64,
    pub name: String,
}

impl Mesh {
    /// The far shaft's speed over the near one's.
    pub fn ratio(&self) -> f64 {
        self.teeth_in as f64 / self.teeth_out as f64
    }

    pub fn radius_out(&self) -> f64 {
        self.base_radius * self.teeth_out as f64 / self.teeth_in as f64
    }
}

/// A shaft or a mesh (`Link`).
#[derive(Clone, Debug, PartialEq)]
pub enum Link {
    Shaft(Shaft),
    Mesh(Mesh),
}

impl Link {
    pub fn stiffness(&self) -> f64 {
        match self {
            Link::Shaft(s) => s.stiffness,
            Link::Mesh(m) => m.stiffness,
        }
    }

    pub fn damping(&self) -> f64 {
        match self {
            Link::Shaft(s) => s.damping,
            Link::Mesh(m) => m.damping,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Link::Shaft(s) => &s.name,
            Link::Mesh(m) => &m.name,
        }
    }

    pub fn mesh(&self) -> Option<&Mesh> {
        match self {
            Link::Mesh(m) => Some(m),
            Link::Shaft(_) => None,
        }
    }
}

/// A pulsating torque on one disk: (order, amplitude in N·m) pairs, each order of that disk's own speed.
#[derive(Clone, Debug, PartialEq)]
pub struct Excitation {
    pub disc: usize,
    pub harmonics: Vec<(f64, f64)>,
    pub name: String,
}

/// Disks in order from the motor, a link between each pair, and the torque that drives it.
#[derive(Clone, Debug, PartialEq)]
pub struct DriveTrain {
    pub discs: Vec<Disc>,
    pub links: Vec<Link>,
    pub excitation: Option<Excitation>,
}

impl DriveTrain {
    /// The train, checked as `DriveTrain.__post_init__` does.
    pub fn new(discs: Vec<Disc>, links: Vec<Link>, excitation: Option<Excitation>) -> Result<Self> {
        if discs.len() < 2 {
            return Err("a drive train needs two disks".into());
        }
        if links.len() != discs.len() - 1 {
            return Err("one link between each pair of disks".into());
        }
        for d in &discs {
            if !positive(d.inertia) {
                return Err(format!("{}: inertia must be positive", d.name));
            }
            if d.damping < 0.0 {
                return Err(format!("{}: damping can't be negative", d.name));
            }
        }
        for link in &links {
            if !positive(link.stiffness()) {
                return Err(format!("{}: stiffness must be positive", link.name()));
            }
            if link.damping() < 0.0 {
                return Err(format!("{}: damping can't be negative", link.name()));
            }
            if let Link::Mesh(m) = link {
                if m.teeth_in < 1 || m.teeth_out < 1 {
                    return Err(format!("{}: a gear needs teeth", m.name));
                }
                if !positive(m.base_radius) {
                    return Err(format!("{}: base radius must be positive", m.name));
                }
            }
        }
        if let Some(e) = &excitation
            && e.disc >= discs.len()
        {
            return Err("the excitation's disk isn't on the train".into());
        }
        Ok(DriveTrain {
            discs,
            links,
            excitation,
        })
    }

    // ------------------------------------------------------------- editing
    pub fn with_disc(&self, i: usize, disc: Disc) -> Result<Self> {
        let mut discs = self.discs.clone();
        discs[i] = disc;
        DriveTrain::new(discs, self.links.clone(), self.excitation.clone())
    }

    pub fn with_link(&self, i: usize, link: Link) -> Result<Self> {
        let mut links = self.links.clone();
        links[i] = link;
        DriveTrain::new(self.discs.clone(), links, self.excitation.clone())
    }

    /// A copy of disk i added after it, joined by a copy of the shaft on its far side (or near side).
    pub fn inserted(&self, i: usize) -> Self {
        let near = if i < self.links.len() {
            &self.links[i]
        } else {
            &self.links[i - 1]
        };
        let shaft = match near {
            Link::Shaft(_) => near.clone(),
            Link::Mesh(_) => self
                .links
                .iter()
                .find(|l| matches!(l, Link::Shaft(_)))
                .cloned()
                .unwrap_or_else(|| Link::Shaft(Shaft::new(1e5, 0.0, "Shaft"))),
        };
        let d = &self.discs[i];
        let mut exc = self.excitation.clone();
        if let Some(e) = &mut exc
            && e.disc > i
        {
            e.disc += 1;
        }
        let mut discs = self.discs.clone();
        discs.insert(
            i + 1,
            Disc {
                name: format!("{} (2)", d.name),
                ..d.clone()
            },
        );
        let mut links = self.links.clone();
        links.insert(i, shaft);
        DriveTrain {
            discs,
            links,
            excitation: exc,
        }
    }

    /// Without disk i and the link on its far side (the last disk: the link on its near side).
    pub fn removed(&self, i: usize) -> Result<Self> {
        let j = i.min(self.links.len() - 1);
        let exc = match &self.excitation {
            Some(e) if e.disc == i => None,
            Some(e) => Some(Excitation {
                disc: e.disc - usize::from(e.disc > i),
                ..e.clone()
            }),
            None => None,
        };
        let mut discs = self.discs.clone();
        discs.remove(i);
        let mut links = self.links.clone();
        links.remove(j);
        DriveTrain::new(discs, links, exc)
    }

    // ------------------------------------------------------------- model
    pub fn n(&self) -> usize {
        self.discs.len()
    }

    /// Each disk's speed over the motor's (the first disk's).
    pub fn speeds(&self) -> Vec<f64> {
        let mut s = vec![1.0; self.n()];
        for (i, link) in self.links.iter().enumerate() {
            s[i + 1] = s[i] * link.mesh().map_or(1.0, Mesh::ratio);
        }
        s
    }

    /// Link i's twist as w · (θ_i, θ_i+1) (a mesh's stretch, in m), its stiffness and damping.
    pub fn link_terms(&self, i: usize) -> ([f64; 2], f64, f64) {
        match &self.links[i] {
            Link::Mesh(m) => ([m.base_radius, -m.radius_out()], m.stiffness, m.damping),
            Link::Shaft(s) => ([1.0, -1.0], s.stiffness, s.damping),
        }
    }

    /// M, C, K on the disks' angles.
    pub fn matrices(&self) -> (Mat, Mat, Mat) {
        let n = self.n();
        let mut m = Mat::zeros(n, n);
        let mut c = Mat::zeros(n, n);
        let mut k = Mat::zeros(n, n);
        for (i, d) in self.discs.iter().enumerate() {
            m.set(i, i, d.inertia);
            c.set(i, i, d.damping);
        }
        for i in 0..n - 1 {
            let (w, ki, ci) = self.link_terms(i);
            for a in 0..2 {
                for b in 0..2 {
                    let ww = w[a] * w[b];
                    k.set(i + a, i + b, k.at(i + a, i + b) + ki * ww);
                    c.set(i + a, i + b, c.at(i + a, i + b) + ci * ww);
                }
            }
        }
        (m, c, k)
    }

    /// The same train referred to the motor's shaft: a plain chain with the same frequencies.
    pub fn referred(&self) -> Self {
        let s = self.speeds();
        let discs = self
            .discs
            .iter()
            .enumerate()
            .map(|(i, d)| Disc {
                inertia: d.inertia * (s[i] * s[i]),
                damping: d.damping * (s[i] * s[i]),
                ..d.clone()
            })
            .collect();
        let links = self
            .links
            .iter()
            .enumerate()
            .map(|(i, link)| match link {
                Link::Mesh(m) => {
                    let r = m.base_radius * s[i];
                    Link::Shaft(Shaft::new(m.stiffness * r * r, m.damping * r * r, &m.name))
                }
                Link::Shaft(sh) => Link::Shaft(Shaft::new(
                    sh.stiffness * (s[i] * s[i]),
                    sh.damping * (s[i] * s[i]),
                    &sh.name,
                )),
            })
            .collect();
        DriveTrain {
            discs,
            links,
            excitation: None,
        }
    }

    /// Referred to the motor's shaft with every mesh rigid: each pair of gears one inertia (the n² reflection).
    /// Without a mesh, the referred train itself.
    pub fn rigid_gears(&self) -> Result<Self> {
        let r = self.referred();
        let mut discs = vec![r.discs[0].clone()];
        let mut links = Vec::new();
        for (i, link) in self.links.iter().enumerate() {
            let d = &r.discs[i + 1];
            if matches!(link, Link::Mesh(_)) {
                let last = discs.last_mut().expect("a disk before a mesh");
                *last = Disc {
                    name: format!("{} + {}", last.name, d.name),
                    inertia: last.inertia + d.inertia,
                    damping: last.damping + d.damping,
                };
            } else {
                links.push(r.links[i].clone());
                discs.push(d.clone());
            }
        }
        if discs.len() < 2 {
            return Err("with the gears rigid nothing is left to twist".into());
        }
        Ok(DriveTrain {
            discs,
            links,
            excitation: None,
        })
    }

    pub fn meshes(&self) -> Vec<usize> {
        (0..self.links.len())
            .filter(|&i| matches!(self.links[i], Link::Mesh(_)))
            .collect()
    }
}

// ------------------------------------------------------------------ modes
#[derive(Clone, Debug)]
pub struct TorsionalMode {
    pub freq_hz: f64,
    pub zeta: f64,
    pub shape: Vec<f64>, // referred to the motor's shaft (θ_i / s_i), largest swing +1
    pub twist: Vec<f64>, // each link's share of the mode's strain energy
}

impl TorsionalMode {
    /// The link that twists most (the first of a tie, as `np.argmax`).
    pub fn link(&self) -> usize {
        let mut best = 0;
        for (i, v) in self.twist.iter().enumerate() {
            if *v > self.twist[best] {
                best = i;
            }
        }
        best
    }
}

fn quad(v: &[f64], a: &Mat) -> f64 {
    let n = v.len();
    (0..n)
        .map(|i| v[i] * (0..n).map(|j| a.at(i, j) * v[j]).sum::<f64>())
        .sum()
}

/// The flexible modes, slowest first (the rigid-body mode left out).
pub fn modes(train: &DriveTrain) -> Vec<TorsionalMode> {
    let (m, c, k) = train.matrices();
    let n = train.n();
    let (w2, phi) = generalized_eigen(&k, &m);
    let w2: Vec<f64> = w2.iter().map(|v| v.max(0.0)).collect();
    let top = w2[n - 1].sqrt();
    let s = train.speeds();
    let mut out = Vec::new();
    for (j, w2j) in w2.iter().enumerate() {
        let w = w2j.sqrt();
        if w <= RIGID_HZ * top {
            continue;
        }
        let v: Vec<f64> = (0..n).map(|i| phi.at(i, j)).collect();
        let zeta = quad(&v, &c) / (2.0 * w * quad(&v, &m));
        let shape: Vec<f64> = v.iter().zip(&s).map(|(a, b)| a / b).collect();
        let big = shape[crate::continuum::argmax_abs(&shape)];
        let shape = shape.iter().map(|x| x / big).collect();
        let energy: Vec<f64> = (0..n - 1)
            .map(|i| {
                let (wi, ki, _) = train.link_terms(i);
                let t = wi[0] * v[i] + wi[1] * v[i + 1];
                ki * (t * t)
            })
            .collect();
        let total: f64 = energy.iter().sum();
        out.push(TorsionalMode {
            freq_hz: w / TWO_PI,
            zeta,
            shape,
            twist: energy.iter().map(|e| e / total).collect(),
        });
    }
    out
}

pub fn natural_hz(train: &DriveTrain) -> Vec<f64> {
    modes(train).iter().map(|md| md.freq_hz).collect()
}

/// Holzer's walk at one frequency along the train referred to the motor's shaft: each disk's swing (the first 1),
/// the torque each shaft carries out of it, and the torque left over past the last disk.
#[derive(Clone, Debug)]
pub struct HolzerWalk {
    pub omega: f64, // rad/s
    pub angles: Vec<f64>,
    pub torques: Vec<f64>, // into each shaft (the last: past the last disk)
    pub residual: f64,     // N·m a radian of the first disk's swing: zero at a natural frequency
    pub inertia: f64,      // Σ J, referred
}

impl HolzerWalk {
    /// The residual over the whole train's inertia torque Σ J ω²: 1 at rest, zero at a mode.
    pub fn share(&self) -> f64 {
        if self.omega > 0.0 {
            self.residual / (self.inertia * (self.omega * self.omega))
        } else {
            1.0
        }
    }
}

/// Holzer's method: swing the first disk by 1 at ω and walk out along the train, each disk adding J ω² θ to the
/// torque the next shaft carries, which twists it by that torque over its k. Undamped, referred to the motor.
pub fn holzer(train: &DriveTrain, omega: f64) -> HolzerWalk {
    let r = train.referred();
    let n = r.n();
    let w2 = omega * omega;
    let mut angles = vec![0.0; n];
    let mut torques = vec![0.0; n];
    angles[0] = 1.0;
    let mut torque = 0.0;
    for (i, d) in r.discs.iter().enumerate() {
        if i > 0 {
            angles[i] = angles[i - 1] - torques[i - 1] / r.links[i - 1].stiffness();
        }
        torque += d.inertia * w2 * angles[i];
        torques[i] = torque;
    }
    let total = r.discs.iter().map(|d| d.inertia).sum();
    HolzerWalk {
        omega,
        angles,
        residual: torques[n - 1],
        torques,
        inertia: total,
    }
}

// ------------------------------------------------------------------ excitation
/// One speed-proportional excitation: its order of the motor's speed and what it does.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub label: String,
    pub order: f64,          // of the motor's speed
    pub disc: Option<usize>, // a torque (N·m) on this disk...
    pub torque: f64,
    pub mesh: Option<usize>, // ... or this mesh's transmission error (m)
    pub error: f64,
}

/// The excitation's orders and each mesh's tooth-pass, each as an order of the motor's speed.
pub fn sources(train: &DriveTrain) -> Vec<Source> {
    let s = train.speeds();
    let mut out = Vec::new();
    if let Some(exc) = &train.excitation {
        for &(order, amplitude) in &exc.harmonics {
            if order > 0.0 && amplitude > 0.0 {
                out.push(Source {
                    label: format!("{} {}×", exc.name, number(order, 6)),
                    order: order * s[exc.disc],
                    disc: Some(exc.disc),
                    torque: amplitude,
                    mesh: None,
                    error: 0.0,
                });
            }
        }
    }
    for i in train.meshes() {
        let m = train.links[i].mesh().expect("a mesh");
        if m.error > 0.0 {
            out.push(Source {
                label: format!("Tooth pass ({})", m.name),
                order: m.teeth_in as f64 * s[i],
                disc: None,
                torque: 0.0,
                mesh: Some(i),
                error: m.error,
            });
        }
    }
    out
}

fn isclose(a: f64, b: f64, rel: f64) -> bool {
    a == b || (a - b).abs() <= rel * a.abs().max(b.abs())
}

/// Every order the interference diagram draws: the sources', then 1X and 2X of each shaft's speed (each shaft named
/// after the last disk on it, or with one shaft, the running speed's).
pub fn order_lines(train: &DriveTrain) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = sources(train).into_iter().map(|s| (s.label, s.order)).collect();
    let s = train.speeds();
    // a dict keyed by speed: the first disk at a speed sets its place, the last its name
    let mut shafts: Vec<(f64, String)> = Vec::new();
    for (i, d) in train.discs.iter().enumerate() {
        match shafts.iter_mut().find(|(v, _)| *v == s[i]) {
            Some(entry) => entry.1 = d.name.clone(),
            None => shafts.push((s[i], d.name.clone())),
        }
    }
    if shafts.len() == 1 {
        shafts = vec![(1.0, "running speed".into())];
    }
    for (speed, name) in shafts {
        for k in [1.0, 2.0] {
            let order = k * speed;
            if !out.iter().any(|(_, o)| isclose(order, *o, 1e-9)) {
                out.push((format!("{}× {name}", k as u32), order));
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Critical {
    pub mode: usize, // index into modes()
    pub label: String,
    pub order: f64,
    pub rpm: f64, // the motor's speed
    pub freq_hz: f64,
}

/// Where each order line crosses each natural frequency, up to top_rpm of the motor, slowest first.
pub fn criticals(train: &DriveTrain, top_rpm: f64, lines: Option<&[(String, f64)]>) -> Vec<Critical> {
    let own;
    let lines = match lines {
        Some(l) => l,
        None => {
            own = order_lines(train);
            &own
        }
    };
    let mut out = Vec::new();
    for (j, md) in modes(train).iter().enumerate() {
        for (label, order) in lines {
            let rpm = 60.0 * md.freq_hz / order;
            if rpm <= top_rpm {
                out.push(Critical {
                    mode: j,
                    label: label.clone(),
                    order: *order,
                    rpm,
                    freq_hz: md.freq_hz,
                });
            }
        }
    }
    out.sort_by(|a, b| a.rpm.total_cmp(&b.rpm)); // stable, as Python's sorted
    out
}

/// How far a critical is from the operating speed, as a fraction of it.
pub fn separation(critical_rpm: f64, operating_rpm: f64) -> f64 {
    (critical_rpm - operating_rpm).abs() / operating_rpm
}

// ------------------------------------------------------------------ steady response
#[derive(Clone, Debug)]
pub struct ForcedResponse {
    pub rpm: Vec<f64>,
    pub sources: Vec<Source>,
    pub torque: Vec<Vec<Vec<f64>>>, // [source][link][speed]: each link's dynamic torque amplitude (N·m)
    pub angle: Vec<Vec<Vec<f64>>>,  // [source][disk][speed]: each disk's angle amplitude (rad)
}

impl ForcedResponse {
    /// [link][speed]: the amplitudes summed, the peak when every order's swing lines up.
    pub fn total(&self, links: usize) -> Vec<Vec<f64>> {
        (0..links)
            .map(|i| {
                (0..self.rpm.len())
                    .map(|b| self.torque.iter().map(|src| src[i][b]).sum())
                    .collect()
            })
            .collect()
    }
}

/// Each source's steady response at each motor speed: (K − ω²M + iωC) Θ = T at ω = order × Ω.
pub fn forced_response(train: &DriveTrain, rpm: &[f64]) -> ForcedResponse {
    let (m, c, k) = train.matrices();
    let srcs = sources(train);
    let (n, nl) = (train.n(), train.n() - 1);
    let mut torque = vec![vec![vec![0.0; rpm.len()]; nl]; srcs.len()];
    let mut angle = vec![vec![vec![0.0; rpm.len()]; n]; srcs.len()];
    let terms: Vec<_> = (0..nl).map(|i| train.link_terms(i)).collect();
    for (a, src) in srcs.iter().enumerate() {
        for (b, &speed) in rpm.iter().enumerate() {
            let w = src.order * speed * TWO_PI / 60.0;
            if w <= 0.0 {
                continue;
            }
            let z = FMat::<c64>::from_fn(n, n, |i, j| c64::new(k.at(i, j) - w * w * m.at(i, j), w * c.at(i, j)));
            let mut f = FMat::<c64>::zeros(n, 1);
            if let Some(d) = src.disc {
                f[(d, 0)] = c64::new(src.torque, 0.0);
            }
            let mut stretch = 0.0;
            if let Some(i) = src.mesh {
                let (wi, ki, ci) = terms[i];
                for q in 0..2 {
                    f[(i + q, 0)] += c64::new(ki, w * ci) * src.error * wi[q];
                }
                stretch = src.error;
            }
            let theta = z.partial_piv_lu().solve(&f);
            for d in 0..n {
                angle[a][d][b] = theta[(d, 0)].norm();
            }
            for (i, &(wi, ki, ci)) in terms.iter().enumerate() {
                let mut twist = theta[(i, 0)] * wi[0] + theta[(i + 1, 0)] * wi[1];
                if src.mesh == Some(i) {
                    twist -= c64::new(stretch, 0.0);
                }
                torque[a][i][b] = (c64::new(ki, w * ci) * twist * wi[0]).norm(); // a mesh's force times r_in
            }
        }
    }
    ForcedResponse {
        rpm: rpm.to_vec(),
        sources: srcs,
        torque,
        angle,
    }
}

/// Two disks on one shaft: the textbook f = √(k (J1 + J2) / (J1 J2)) / 2π.
pub fn two_inertia_hz(j1: f64, j2: f64, k: f64) -> f64 {
    (k * (j1 + j2) / (j1 * j2)).sqrt() / TWO_PI
}

/// Motor speeds to plot the forced response at: an even spread, packed round each critical (over a few half-power
/// widths), so a lightly damped peak isn't missed.
pub fn response_speeds(train: &DriveTrain, top_rpm: f64, points: usize) -> Vec<f64> {
    let mut rpm = linspace(top_rpm / points as f64, top_rpm, points);
    let ms = modes(train);
    let lines: Vec<(String, f64)> = sources(train).into_iter().map(|s| (s.label, s.order)).collect();
    for c in criticals(train, top_rpm, Some(&lines)) {
        let width = ms[c.mode].zeta.max(1e-4);
        rpm.extend(linspace(-6.0, 6.0, 61).iter().map(|x| c.rpm * (1.0 + width * x)));
    }
    rpm.sort_by(f64::total_cmp);
    rpm.dedup();
    rpm.retain(|&r| r > 0.0 && r <= top_rpm);
    rpm
}

// ------------------------------------------------------------------ presets
/// A train the page offers (`TorsionalPreset`; its note and prediction stay with the Python's tests).
#[derive(Clone, Debug)]
pub struct TorsionalPreset {
    pub name: &'static str,
    pub train: DriveTrain,
    pub operating_rpm: f64, // the motor's
    pub top_rpm: f64,       // the speed range shown
}

fn shaft(k: f64, c: f64, name: &str) -> Link {
    Link::Shaft(Shaft::new(k, c, name))
}

/// The motor and fan on a coupling (`FAN`).
pub fn fan() -> DriveTrain {
    DriveTrain::new(
        vec![Disc::new("Motor", 2.0, 0.0), Disc::new("Fan", 10.0, 2.0)],
        vec![shaft(1.8e5, 20.0, "Coupling")],
        Some(Excitation {
            disc: 1,
            harmonics: vec![(2.0, 50.0)],
            name: "Misalignment".into(),
        }),
    )
    .expect("the fan")
}

/// A motor driving a compressor through a 4:1 speed-up gearbox (`COMPRESSOR`).
pub fn compressor() -> DriveTrain {
    DriveTrain::new(
        vec![
            Disc::new("Motor", 10.0, 0.0),
            Disc::new("Bull gear", 3.0, 0.0),
            Disc::new("Pinion", 0.05, 0.0),
            Disc::new("Compressor", 0.3, 0.05),
        ],
        vec![
            shaft(5e5, 20.0, "Low-speed coupling"),
            Link::Mesh(Mesh {
                teeth_in: 120,
                teeth_out: 30,
                base_radius: 0.3,
                stiffness: 2e9,
                damping: 2e4,
                error: 2e-6,
                name: "Gear mesh".into(),
            }),
            shaft(2e4, 2.0, "High-speed coupling"),
        ],
        Some(Excitation {
            disc: 3,
            harmonics: vec![(1.0, 20.0)],
            name: "Compressor".into(),
        }),
    )
    .expect("the compressor")
}

/// A six-cylinder diesel driving a generator through a flexible coupling (`GENSET`).
pub fn genset() -> DriveTrain {
    let mut discs = vec![Disc::new("Pulley", 0.3, 0.0)];
    discs.extend((0..6).map(|i| Disc::new(&format!("Crank {}", i + 1), 0.5, 0.0)));
    discs.extend([Disc::new("Flywheel", 10.0, 0.0), Disc::new("Generator", 15.0, 5.0)]);
    let mut links = vec![shaft(3e6, 200.0, "Nose")];
    links.extend((0..5).map(|i| shaft(3e6, 200.0, &format!("Crank {}–{}", i + 1, i + 2))));
    links.extend([
        shaft(3e6, 200.0, "Crank–flywheel"),
        shaft(1e5, 100.0, "Flexible coupling"),
    ]);
    DriveTrain::new(
        discs,
        links,
        Some(Excitation {
            disc: 3,
            harmonics: vec![(3.0, 3000.0), (6.0, 300.0)],
            name: "Firing".into(),
        }),
    )
    .expect("the diesel set")
}

pub fn presets() -> Vec<TorsionalPreset> {
    vec![
        TorsionalPreset {
            name: "Motor and fan: two inertias",
            train: fan(),
            operating_rpm: 1480.0,
            top_rpm: 3600.0,
        },
        TorsionalPreset {
            name: "Geared compressor",
            train: compressor(),
            operating_rpm: 1490.0,
            top_rpm: 1800.0,
        },
        TorsionalPreset {
            name: "Diesel generator set",
            train: genset(),
            operating_rpm: 1500.0,
            top_rpm: 1800.0,
        },
    ]
}
