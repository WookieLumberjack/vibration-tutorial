//! Component mode synthesis of the chain: Craig–Bampton, Rubin and MacNeal (`core/substructure.py`).
//!
//! The chain is cut at interface masses into substructures A, B, C, …; each owns the springs and dampers between its
//! nodes and its nodes' masses (Craig–Bampton gives an interface mass to the substructure on its left, the free-interface
//! methods split it half and half). The boundary DOFs are the interface masses and the chain's last mass, where the
//! force acts; every other DOF is interior to one substructure. Each substructure is reduced to its boundary DOFs and
//! a few of its own modes — held at the boundary (Craig–Bampton, with the constraint modes Ψ = −K_ii⁻¹K_ib), or free
//! (Rubin and MacNeal, with the discarded modes' residual flexibility) — and the reduced substructures are joined on
//! their shared boundary DOFs. Craig–Bampton keeping no mode is Guyan's static condensation; Craig–Bampton and Rubin
//! keeping every mode are exact; MacNeal never is, as it drops the discarded modes' inertia.

use faer::Mat as FMat;
use faer::c64;
use vib_kernels::linalg::{Mat, solve};

use crate::Result;
use crate::chain::{ChainSystem, assemble_chain};
use crate::modal::{ModalResult, fix_signs, largest_real, normal_modes, receptance};
use crate::oscillator::TWO_PI;

pub const SUBSTRUCTURE_NAMES: [char; 8] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
pub const METHODS: [&str; 3] = ["craig-bampton", "rubin", "macneal"];
pub const ROUND_OFF: f64 = 1e-9; // a relative error or damping coupling below this is round-off

/// A method's name, as the page writes it (`METHOD_NAMES`).
pub fn method_name(method: &str) -> &'static str {
    match method {
        "craig-bampton" => "Craig–Bampton",
        "rubin" => "Rubin",
        _ => "MacNeal",
    }
}

/// A method's short name (`METHOD_SHORT`).
pub fn method_short(method: &str) -> &'static str {
    match method {
        "craig-bampton" => "CB",
        "rubin" => "Rubin",
        _ => "MacNeal",
    }
}

/// One component, its matrices in local [interior | boundary] order (`Substructure`).
#[derive(Clone)]
pub struct Substructure {
    pub name: char,
    pub elements: Vec<usize>, // 0-based element indices (element e joins node e − 1 to e)
    pub interior: Vec<usize>, // global 0-based DOFs
    pub boundary: Vec<usize>, // global 0-based DOFs
    pub m: Mat,
    pub c: Mat,
    pub k: Mat,
    pub free: bool, // component modes with the boundary free (Rubin, MacNeal) or held (Craig–Bampton)
    pub omegas: Vec<f64>, // rad/s, every component mode's
    pub phi: Mat,   // every component mode, mass-normalized: fixed (n_i × n_i) or free (local, n × n)
    pub n_kept: usize,
    pub psi: Mat, // (n_i × n_b) T's boundary columns: constraint or residual attachment modes
    pub t: Mat,   // (n_i + n_b) × (n_kept + n_b)
    pub m_red: Mat,
    pub c_red: Mat,
    pub k_red: Mat,
    pub n_rigid: usize, // free-interface rigid-body modes (always kept)
    pub g: Option<Mat>, // free interface: the discarded modes' residual flexibility, local order
}

impl Substructure {
    /// Global DOFs in local order: interior then boundary.
    pub fn dofs(&self) -> Vec<usize> {
        self.interior.iter().chain(&self.boundary).copied().collect()
    }

    pub fn ni(&self) -> usize {
        self.interior.len()
    }

    pub fn nb(&self) -> usize {
        self.boundary.len()
    }

    /// A partition of a local matrix: `block(K, 'i', 'b')` is K_ib.
    pub fn block(&self, mat: &Mat, rows: char, cols: char) -> Mat {
        let part = |p: char| -> Vec<usize> {
            if p == 'i' {
                (0..self.ni()).collect()
            } else {
                (self.ni()..self.ni() + self.nb()).collect()
            }
        };
        mat.select(&part(rows), &part(cols))
    }
}

/// The chain reduced by one of `METHODS` (`CMSModel`).
#[derive(Clone)]
pub struct CmsModel {
    pub system: ChainSystem,
    pub method: &'static str,
    pub substructures: Vec<Substructure>,
    pub boundary: Vec<usize>, // global boundary DOFs, ascending
    pub labels: Vec<String>,  // one a reduced coordinate: "q_A1", …, "x3"
    pub t: Mat,               // N × n_red: reduced coordinates to physical x
    pub m: Mat,
    pub c: Mat,
    pub k: Mat,
    pub omegas: Vec<f64>, // rad/s, the reduced model's (fewer than n_red for MacNeal)
    pub shapes: Mat,      // N × omegas: physical mode shapes T η, largest |entry| +1
}

impl CmsModel {
    pub fn n_red(&self) -> usize {
        self.labels.len()
    }

    pub fn fn_hz(&self) -> Vec<f64> {
        self.omegas.iter().map(|w| w / TWO_PI).collect()
    }

    pub fn n_modal(&self) -> usize {
        self.substructures.iter().map(|s| s.n_kept).sum()
    }

    pub fn name(&self) -> &'static str {
        method_name(self.method)
    }

    pub fn short_name(&self) -> &'static str {
        method_short(self.method)
    }

    pub fn free(&self) -> bool {
        self.method != "craig-bampton"
    }
}

/// The method as `METHODS` spells it, or why not.
fn method_of(method: &str) -> Result<&'static str> {
    METHODS
        .iter()
        .find(|m| **m == method)
        .copied()
        .ok_or_else(|| "method must be one of ('craig-bampton', 'rubin', 'macneal')".to_string())
}

pub fn transpose(a: &Mat) -> Mat {
    let mut t = Mat::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            t.set(j, i, a.at(i, j));
        }
    }
    t
}

/// Tᵀ A T.
pub fn congruent(t: &Mat, a: &Mat) -> Mat {
    transpose(t).matmul(&a.matmul(t))
}

/// The 2-norm condition number, infinite for a singular matrix (`np.linalg.cond`).
pub fn cond(a: &Mat) -> f64 {
    if a.rows == 0 {
        return 1.0;
    }
    let s = FMat::<f64>::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
        .singular_values()
        .unwrap_or_default();
    let (top, low) = (
        s.iter().copied().fold(0.0, f64::max),
        s.iter().copied().fold(f64::INFINITY, f64::min),
    );
    if low > 0.0 { top / low } else { f64::INFINITY }
}

fn neg(a: &Mat) -> Mat {
    a.combine(-1.0, a, 0.0)
}

/// The number of interior DOFs in each substructure for these interface masses.
pub fn interior_counts(n: usize, interfaces: &[usize]) -> Result<Vec<usize>> {
    Ok(partition(n, interfaces)?.1.iter().map(Vec::len).collect())
}

type Partition = (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>);

/// Per substructure: its elements, interior DOFs and boundary DOFs (`_partition`).
fn partition(n: usize, interfaces: &[usize]) -> Result<Partition> {
    let mut cuts: Vec<usize> = interfaces.to_vec();
    cuts.sort_unstable();
    cuts.dedup();
    if cuts.last().is_some_and(|&j| j + 1 >= n) {
        return Err("each interface must be between the first and the last mass".into());
    }
    let lefts: Vec<Option<usize>> = std::iter::once(None).chain(cuts.iter().map(|&c| Some(c))).collect();
    let rights: Vec<usize> = cuts.iter().copied().chain(std::iter::once(n - 1)).collect();
    let (mut elements, mut interiors, mut boundaries) = (Vec::new(), Vec::new(), Vec::new());
    for (left, &right) in lefts.iter().zip(&rights) {
        let first = left.map_or(0, |l| l + 1);
        elements.push((first..=right).collect());
        interiors.push((first..right).collect());
        boundaries.push(left.iter().copied().chain(std::iter::once(right)).collect());
    }
    Ok((elements, interiors, boundaries))
}

/// One substructure's M, C, K in local [interior | boundary] order (`_substructure_matrices`); with `split`, each
/// interface mass shared half and half.
fn substructure_matrices(
    system: &ChainSystem,
    elements: &[usize],
    dofs: &[usize],
    boundary: &[usize],
    interfaces: &[usize],
    split: bool,
) -> (Mat, Mat, Mat) {
    let n = system.n();
    let mut mask = vec![0.0; n];
    for &e in elements {
        mask[e] = 1.0;
    }
    let mut share = mask.clone();
    if split {
        for &j in interfaces {
            if boundary.contains(&j) {
                share[j] = 0.5;
            }
        }
    }
    let masses: Vec<f64> = (0..n).map(|i| system.masses()[i] * share[i]).collect();
    let damping: Vec<f64> = (0..n).map(|i| system.damping()[i] * mask[i]).collect();
    let stiffness: Vec<f64> = (0..n).map(|i| system.stiffness()[i] * mask[i]).collect();
    let mut m = Mat::zeros(n, n);
    for (i, &v) in masses.iter().enumerate() {
        m.set(i, i, v);
    }
    (
        m.select(dofs, dofs),
        assemble_chain(&damping).select(dofs, dofs),
        assemble_chain(&stiffness).select(dofs, dofs),
    )
}

fn rigid_count(w2: &[f64]) -> usize {
    let top = w2.last().copied().unwrap_or(0.0).abs().max(1.0);
    w2.iter().filter(|&&w| w <= 1e-9 * top).count()
}

/// (fewest, most) component modes each substructure can keep with this method (`kept_ranges`): the most is its
/// interior DOFs; the fewest 0 for Craig–Bampton, its rigid-body modes for the free-interface methods (and one mode
/// in all for MacNeal, whose boundary DOFs carry no mass).
pub fn kept_ranges(system: &ChainSystem, interfaces: &[usize], method: &str) -> Result<Vec<(usize, usize)>> {
    let (elements, interiors, boundaries) = partition(system.n(), interfaces)?;
    let mut out = Vec::new();
    for ((el, inner), bnd) in elements.iter().zip(&interiors).zip(&boundaries) {
        let mut lo = 0;
        if method != "craig-bampton" && !inner.is_empty() {
            let dofs: Vec<usize> = inner.iter().chain(bnd).copied().collect();
            let (m, _, k) = substructure_matrices(system, el, &dofs, bnd, interfaces, true);
            let (w2, _) = normal_modes(&k, &m, None, false)?;
            lo = rigid_count(&w2).min(inner.len());
        }
        out.push((lo, inner.len()));
    }
    if method == "macneal"
        && !out.iter().any(|&(lo, _)| lo > 0)
        && let Some(s) = out.iter().position(|&(_, hi)| hi > 0)
    {
        out[s].0 = 1;
    }
    Ok(out)
}

/// Reduce the chain with substructures cut at `interfaces` by any of `METHODS` (`component_mode_synthesis`);
/// `n_kept`, the component modes each substructure keeps, clipped to `kept_ranges`.
pub fn component_mode_synthesis(
    system: &ChainSystem,
    interfaces: &[usize],
    n_kept: &[usize],
    method: &str,
) -> Result<CmsModel> {
    let method = method_of(method)?;
    let (elements, interiors, boundaries) = partition(system.n(), interfaces)?;
    if n_kept.len() != elements.len() {
        return Err(format!("n_kept needs one entry per substructure ({})", elements.len()));
    }
    let free = method != "craig-bampton";
    let mut subs = Vec::new();
    for (s, ((el, inner), bnd)) in elements.iter().zip(&interiors).zip(&boundaries).enumerate() {
        let dofs: Vec<usize> = inner.iter().chain(bnd).copied().collect();
        let (m, c, k) = substructure_matrices(system, el, &dofs, bnd, interfaces, free);
        let parts = Parts {
            name: SUBSTRUCTURE_NAMES[s],
            elements: el.clone(),
            interior: inner.clone(),
            boundary: bnd.clone(),
            m,
            c,
            k,
        };
        subs.push(if free {
            reduce_free(parts, n_kept[s], method == "rubin")?
        } else {
            reduce_fixed(parts, n_kept[s])?
        });
    }
    let mut boundary: Vec<usize> = boundaries.concat();
    boundary.sort_unstable();
    boundary.dedup();
    assemble(system, method, subs, boundary)
}

pub fn craig_bampton(system: &ChainSystem, interfaces: &[usize], n_kept: &[usize]) -> Result<CmsModel> {
    component_mode_synthesis(system, interfaces, n_kept, "craig-bampton")
}

/// Free-interface modes and residual flexibility: Rubin's with the residual mass, MacNeal's without.
pub fn free_interface(
    system: &ChainSystem,
    interfaces: &[usize],
    n_kept: &[usize],
    residual_mass: bool,
) -> Result<CmsModel> {
    component_mode_synthesis(
        system,
        interfaces,
        n_kept,
        if residual_mass { "rubin" } else { "macneal" },
    )
}

/// (ω², Φ) of K and M, ascending, mass-normalized, signs fixed; coordinates whose row of M is all 0 (MacNeal's
/// boundary DOFs) are condensed out and recovered as −K_zz⁻¹K_zm φ_m (`normal_modes(..., massless=True)`).
pub fn normal_modes_massless(k: &Mat, m: &Mat) -> Result<(Vec<f64>, Mat)> {
    let n = m.rows;
    let z: Vec<bool> = (0..n).map(|i| (0..n).all(|j| m.at(i, j) == 0.0)).collect();
    if !z.iter().any(|&b| b) {
        return normal_modes(k, m, None, false);
    }
    let zs: Vec<usize> = (0..n).filter(|&i| z[i]).collect();
    let ms: Vec<usize> = (0..n).filter(|&i| !z[i]).collect();
    if ms.is_empty() {
        return Err("the reduced model has no mass".into());
    }
    let back = neg(&solve(k.select(&zs, &zs), k.select(&zs, &ms)));
    let kc = k.select(&ms, &ms).combine(1.0, &k.select(&ms, &zs).matmul(&back), 1.0);
    let (w2, phi_m) = normal_modes(&kc, &m.select(&ms, &ms), None, false)?;
    let phi_z = back.matmul(&phi_m);
    let mut phi = Mat::zeros(n, w2.len());
    for c in 0..w2.len() {
        for (r, &i) in ms.iter().enumerate() {
            phi.set(i, c, phi_m.at(r, c));
        }
        for (r, &i) in zs.iter().enumerate() {
            phi.set(i, c, phi_z.at(r, c));
        }
    }
    Ok((w2, fix_signs(&phi, None, false)))
}

/// Join the reduced substructures on their shared boundary DOFs and solve for the modes (`_assemble`).
fn assemble(
    system: &ChainSystem,
    method: &'static str,
    subs: Vec<Substructure>,
    boundary: Vec<usize>,
) -> Result<CmsModel> {
    let n = system.n();
    let mut labels: Vec<String> = subs
        .iter()
        .flat_map(|s| (0..s.n_kept).map(move |k| format!("q_{}{}", s.name, k + 1)))
        .collect();
    labels.extend(boundary.iter().map(|b| format!("x{}", b + 1)));
    let n_red = labels.len();
    let mut t = Mat::zeros(n, n_red);
    let (mut mr, mut cr, mut kr) = (
        Mat::zeros(n_red, n_red),
        Mat::zeros(n_red, n_red),
        Mat::zeros(n_red, n_red),
    );
    let nq: usize = subs.iter().map(|s| s.n_kept).sum();
    let mut q0 = 0;
    for sub in &subs {
        let cols: Vec<usize> = (q0..q0 + sub.n_kept)
            .chain(sub.boundary.iter().map(|b| nq + boundary.partition_point(|x| x < b)))
            .collect();
        q0 += sub.n_kept;
        for (a, &i) in cols.iter().enumerate() {
            for (b, &j) in cols.iter().enumerate() {
                mr.set(i, j, mr.at(i, j) + sub.m_red.at(a, b));
                cr.set(i, j, cr.at(i, j) + sub.c_red.at(a, b));
                kr.set(i, j, kr.at(i, j) + sub.k_red.at(a, b));
            }
        }
        for (a, &i) in sub.interior.iter().enumerate() {
            for (b, &j) in cols.iter().enumerate() {
                t.set(i, j, sub.t.at(a, b));
            }
        }
    }
    for (c, &b) in boundary.iter().enumerate() {
        t.set(b, nq + c, 1.0);
    }
    let (mut w2, eta) = normal_modes_massless(&kr, &mr)?;
    let rigid = rigid_count(&w2);
    w2.iter_mut().take(rigid).for_each(|w| *w = 0.0); // a rigid-body mode's ω² is round-off of either sign: 0
    let mut shapes = t.matmul(&eta);
    for c in 0..shapes.cols {
        let col: Vec<f64> = (0..n).map(|i| shapes.at(i, c)).collect();
        let s = col[largest_real(&col)]; // a tie: the first
        for i in 0..n {
            shapes.set(i, c, shapes.at(i, c) / s);
        }
    }
    Ok(CmsModel {
        system: system.clone(),
        method,
        substructures: subs,
        boundary,
        labels,
        t,
        m: mr,
        c: cr,
        k: kr,
        omegas: w2.iter().map(|w| w.max(0.0).sqrt()).collect(),
        shapes,
    })
}

/// What a substructure is before it's reduced.
struct Parts {
    name: char,
    elements: Vec<usize>,
    interior: Vec<usize>,
    boundary: Vec<usize>,
    m: Mat,
    c: Mat,
    k: Mat,
}

fn reduced(p: Parts, free: bool, omegas: Vec<f64>, phi: Mat, n_kept: usize, psi: Mat, t: Mat) -> Substructure {
    let (m_red, c_red, k_red) = (congruent(&t, &p.m), congruent(&t, &p.c), congruent(&t, &p.k));
    Substructure {
        name: p.name,
        elements: p.elements,
        interior: p.interior,
        boundary: p.boundary,
        m: p.m,
        c: p.c,
        k: p.k,
        free,
        omegas,
        phi,
        n_kept,
        psi,
        t,
        m_red,
        c_red,
        k_red,
        n_rigid: 0,
        g: None,
    }
}

/// Craig–Bampton: the modes with the boundary held and the constraint modes (`_reduce_fixed`).
fn reduce_fixed(p: Parts, n_kept: usize) -> Result<Substructure> {
    let (ni, nb) = (p.interior.len(), p.boundary.len());
    let (i, b): (Vec<usize>, Vec<usize>) = ((0..ni).collect(), (ni..ni + nb).collect());
    let (w2, phi, psi) = if ni > 0 {
        let kii = p.k.select(&i, &i);
        let (w2, phi) = normal_modes(&kii, &p.m.select(&i, &i), None, false)?;
        if w2[0] <= 1e-9 * w2[ni - 1].abs().max(1.0) {
            return Err(format!(
                "substructure {} has an interior mass that is free to move with its boundary fixed (a zero spring); \
                 Craig-Bampton needs K_ii to be invertible",
                p.name
            ));
        }
        let psi = neg(&solve(kii, p.k.select(&i, &b)));
        (w2, phi, psi)
    } else {
        (Vec::new(), Mat::zeros(0, 0), Mat::zeros(0, nb))
    };
    let k = n_kept.min(ni);
    let mut t = Mat::zeros(ni + nb, k + nb);
    for r in 0..ni {
        for c in 0..k {
            t.set(r, c, phi.at(r, c));
        }
        for c in 0..nb {
            t.set(r, k + c, psi.at(r, c));
        }
    }
    for c in 0..nb {
        t.set(ni + c, k + c, 1.0);
    }
    let omegas = w2.iter().map(|w| w.max(0.0).sqrt()).collect();
    Ok(reduced(p, false, omegas, phi, k, psi, t))
}

/// Rubin and MacNeal: the free modes and the discarded ones' residual flexibility (`_reduce_free`).
fn reduce_free(p: Parts, n_kept: usize, residual_mass: bool) -> Result<Substructure> {
    let (ni, nb) = (p.interior.len(), p.boundary.len());
    if ni == 0 {
        let t = Mat::eye(nb);
        return Ok(reduced(p, true, Vec::new(), Mat::zeros(nb, 0), 0, Mat::zeros(0, nb), t));
    }
    let n = ni + nb;
    let (i, b): (Vec<usize>, Vec<usize>) = ((0..ni).collect(), (ni..n).collect());
    let (mut w2, phi) = normal_modes(&p.k, &p.m, None, false)?;
    let n_rigid = rigid_count(&w2);
    for w in w2.iter_mut().take(n_rigid) {
        *w = 0.0;
    }
    if n_rigid > ni {
        return Err(format!(
            "substructure {} has {n_rigid} rigid-body modes but only {ni} interior DOFs (zero springs); the \
             free-interface methods must keep every rigid-body mode",
            p.name
        ));
    }
    let k = n_kept.clamp(n_rigid, ni);
    // The residual flexibility: the discarded modes' static flexibility, G = Φ_d W_d⁻² Φ_dᵀ.
    let mut g = Mat::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            g.set(r, c, (k..n).map(|d| phi.at(r, d) * phi.at(c, d) / w2[d]).sum());
        }
    }
    let gbb = g.select(&b, &b);
    if cond(&gbb) > 1e10 {
        return Err(format!(
            "substructure {}: the discarded modes give no flexibility at a boundary DOF (G_bb is singular), so its \
             displacement cannot be a coordinate; keep fewer modes",
            p.name
        ));
    }
    let r_mat = transpose(&solve(gbb, g.select(&b, &i))); // G_ib G_bb⁻¹
    let mut t = Mat::zeros(n, k + nb);
    for r in 0..ni {
        for c in 0..k {
            let tied: f64 = (0..nb).map(|j| r_mat.at(r, j) * phi.at(ni + j, c)).sum();
            t.set(r, c, phi.at(r, c) - tied);
        }
        for c in 0..nb {
            t.set(r, k + c, r_mat.at(r, c));
        }
    }
    for c in 0..nb {
        t.set(ni + c, k + c, 1.0);
    }
    let omegas = w2.iter().map(|w| w.sqrt()).collect();
    let mut sub = reduced(p, true, omegas, phi, k, r_mat, t);
    if !residual_mass {
        // MacNeal: only the kept modes carry inertia; the residual flexibility is a massless spring.
        let mut m_red = Mat::zeros(k + nb, k + nb);
        for c in 0..k {
            m_red.set(c, c, 1.0);
        }
        sub.m_red = m_red;
    }
    sub.n_rigid = n_rigid;
    sub.g = Some(g);
    Ok(sub)
}

/// A substructure's own mode, and the coupled mode it gives most to (`ComponentMode`).
#[derive(Clone, Debug)]
pub struct ComponentMode {
    pub substructure: char,
    pub index: usize, // 1-based within the substructure
    pub fn_hz: f64,   // undamped; boundary held (fixed interface) or free
    pub zeta: Option<f64>,
    pub kept: bool,
    pub closest: usize, // 1-based chain mode it carries the most energy of
    pub closest_fn_hz: f64,
    pub share: f64,       // that fraction of the coupled mode's energy, 0..1
    pub dofs: Vec<usize>, // the substructure's global DOFs, ascending
    pub shape: Vec<f64>,  // on those DOFs (0 at a held boundary), peak |1|, signed as the coupled mode
}

/// Every substructure's own modes, each paired with the chain mode it carries the most energy of
/// (`component_modes`): fixed interface, the strain energy ω_r²q_r² of the coupled mode's in the substructure's
/// Craig–Bampton coordinates; free interface, the kinetic energy q_r².
pub fn component_modes(model: &CmsModel, full: &ModalResult) -> Vec<ComponentMode> {
    let n_modes = full.modes.len();
    let phi_full = |dof: usize, r: usize| full.modes[r].shape_mass_normalized[dof];
    let energy: Vec<f64> = full.modes.iter().map(|m| m.omega_n.max(1e-12).powi(2)).collect();
    let mut out = Vec::new();
    for sub in &model.substructures {
        if sub.ni() == 0 {
            continue;
        }
        let (zetas, q, shares, rows) = if sub.free {
            let zetas = match_zetas(&damped_poles(&sub.m, &sub.c, &sub.k), &sub.omegas);
            let dofs = sub.dofs();
            let ns = dofs.len();
            let u = Mat::from_rows(
                ns,
                n_modes,
                (0..ns * n_modes)
                    .map(|x| phi_full(dofs[x / n_modes], x % n_modes))
                    .collect(),
            );
            let q = transpose(&sub.phi).matmul(&sub.m.matmul(&u));
            let shares = Mat::from_rows(
                q.rows,
                q.cols,
                (0..q.rows * q.cols)
                    .map(|x| q.at(x / q.cols, x % q.cols).powi(2))
                    .collect(),
            );
            (zetas, q, shares, dofs)
        } else {
            let (mii, cii, kii) = (
                sub.block(&sub.m, 'i', 'i'),
                sub.block(&sub.c, 'i', 'i'),
                sub.block(&sub.k, 'i', 'i'),
            );
            let zetas = match_zetas(&damped_poles(&mii, &cii, &kii), &sub.omegas);
            let (ni, nb) = (sub.ni(), sub.nb());
            let mut d = Mat::zeros(ni, n_modes);
            for a in 0..ni {
                for r in 0..n_modes {
                    let dragged: f64 = (0..nb).map(|j| sub.psi.at(a, j) * phi_full(sub.boundary[j], r)).sum();
                    d.set(a, r, phi_full(sub.interior[a], r) - dragged);
                }
            }
            let q = transpose(&sub.phi).matmul(&mii.matmul(&d));
            let shares = Mat::from_rows(
                q.rows,
                q.cols,
                (0..q.rows * q.cols)
                    .map(|x| {
                        let (r, c) = (x / q.cols, x % q.cols);
                        sub.omegas[r].powi(2) * q.at(r, c).powi(2) / energy[c]
                    })
                    .collect(),
            );
            (zetas, q, shares, sub.interior.clone())
        };
        let mut dofs = sub.dofs();
        dofs.sort_unstable();
        for r in 0..sub.omegas.len() {
            let mut best = 0;
            for c in 1..n_modes {
                if shares.at(r, c) > shares.at(r, best) {
                    best = c;
                }
            }
            let mut shape = vec![0.0; dofs.len()];
            for (a, row) in rows.iter().enumerate() {
                shape[dofs.partition_point(|x| x < row)] = sub.phi.at(a, r);
            }
            let q_best = q.at(r, best);
            let sign = if q_best > 0.0 {
                1.0
            } else if q_best < 0.0 {
                -1.0
            } else {
                1.0
            };
            let peak = shape.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for v in &mut shape {
                *v *= sign / peak;
            }
            out.push(ComponentMode {
                substructure: sub.name,
                index: r + 1,
                fn_hz: sub.omegas[r] / TWO_PI,
                zeta: zetas[r],
                kept: r < sub.n_kept,
                closest: best + 1,
                closest_fn_hz: full.modes[best].fn_hz(),
                share: shares.at(r, best),
                dofs: dofs.clone(),
                shape,
            });
        }
    }
    out
}

/// 0 for a relative error of round-off size: an exact model's, which machines round differently.
fn chop_signed(v: f64) -> f64 {
    if v.abs() >= ROUND_OFF { v } else { 0.0 }
}

/// A reduced mode against the chain's (`ModeComparison`).
#[derive(Clone, Debug)]
pub struct ModeComparison {
    pub index: usize,        // 1-based
    pub fn_true: f64,        // Hz
    pub fn_red: Option<f64>, // Hz; None where the reduced model has fewer modes
    pub mac: Option<f64>,
    pub shape_true: Vec<f64>,        // largest |entry| +1
    pub shape_red: Option<Vec<f64>>, // signed as shape_true
    pub zeta_true: Option<f64>,
    pub zeta_red: Option<f64>,
}

impl ModeComparison {
    /// (f_red − f_true) / f_true; ≥ 0 for the Rayleigh–Ritz methods, 0 below `ROUND_OFF` (an exact model's round-off).
    pub fn error(&self) -> Option<f64> {
        let red = self.fn_red?;
        (self.fn_true > 0.0).then(|| chop_signed((red - self.fn_true) / self.fn_true))
    }

    /// (ζ_red − ζ_true) / ζ_true, 0 below `ROUND_OFF`.
    pub fn zeta_error(&self) -> Option<f64> {
        let (red, truth) = (self.zeta_red?, self.zeta_true?);
        (truth != 0.0).then(|| chop_signed((red - truth) / truth))
    }
}

/// Reduced mode r against the chain's mode r, both by frequency, damping ratios exact on both sides
/// (`compare_modes`).
pub fn compare_modes(model: &CmsModel, full: &ModalResult) -> Vec<ModeComparison> {
    let zeta_red = match_zetas(&damped_poles(&model.m, &model.c, &model.k), &model.omegas);
    let fn_red = model.fn_hz();
    full.modes
        .iter()
        .enumerate()
        .map(|(r, mode)| {
            let truth = mode.shape.clone();
            let zeta_true = mode.damped.as_ref().map(|d| d.zeta());
            if r < model.omegas.len() {
                let mut red: Vec<f64> = (0..model.shapes.rows).map(|i| model.shapes.at(i, r)).collect();
                let along: f64 = red.iter().zip(&truth).map(|(a, b)| a * b).sum();
                if along < 0.0 {
                    red.iter_mut().for_each(|v| *v = -*v);
                }
                let along = along.abs();
                let rr: f64 = red.iter().map(|v| v * v).sum();
                let tt: f64 = truth.iter().map(|v| v * v).sum();
                ModeComparison {
                    index: r + 1,
                    fn_true: mode.fn_hz(),
                    fn_red: Some(fn_red[r]),
                    mac: Some(along * along / (rr * tt)),
                    shape_true: truth,
                    shape_red: Some(red),
                    zeta_true,
                    zeta_red: zeta_red[r],
                }
            } else {
                ModeComparison {
                    index: r + 1,
                    fn_true: mode.fn_hz(),
                    fn_red: None,
                    mac: None,
                    shape_true: truth,
                    shape_red: None,
                    zeta_true,
                    zeta_red: None,
                }
            }
        })
        .collect()
}

/// The damping ratio of the damped pole nearest in |λ| to each undamped ω, each pole used once (`_match_zetas`).
pub fn match_zetas(damped: &[c64], omegas: &[f64]) -> Vec<Option<f64>> {
    let mut poles = damped.to_vec();
    omegas
        .iter()
        .map(|&w| {
            if poles.is_empty() || w <= 1e-9 {
                return None;
            }
            let mut best = 0;
            for p in 1..poles.len() {
                if (poles[p].norm() - w).abs() < (poles[best].norm() - w).abs() {
                    best = p;
                }
            }
            let p = poles.remove(best);
            Some(-p.re / p.norm())
        })
        .collect()
}

/// The reduced model's receptance in physical DOFs, a row a frequency: T (K̂ − ω²M̂ + iωĈ)⁻¹ Tᵀ e (`reduced_frf`).
pub fn reduced_frf(model: &CmsModel, freqs_hz: &[f64], input_dof: usize) -> Vec<Vec<c64>> {
    let n_red = model.n_red();
    let f: Vec<c64> = (0..n_red).map(|j| c64::new(model.t.at(input_dof, j), 0.0)).collect();
    receptance(&model.m, &model.c, &model.k, freqs_hz, &f)
        .into_iter()
        .map(|r| {
            (0..model.t.rows)
                .map(|i| (0..n_red).map(|j| r[j] * model.t.at(i, j)).sum())
                .collect()
        })
        .collect()
}

/// The oscillatory eigenvalues (Im > 0) of M x'' + C x' + K x = 0, by |λ| (`damped_poles`), of the pencil
/// [[0, I], [−K, −C]] − λ[[I, 0], [0, M]]. A singular M (MacNeal's massless DOFs) gives infinite eigenvalues, which
/// are dropped: the pencil is shifted and inverted, μ the eigenvalues of (A − σB)⁻¹B and λ = σ + 1/μ, so they're
/// the μ = 0 (σ > 0, where a passive chain has none).
pub fn damped_poles(m: &Mat, c: &Mat, k: &Mat) -> Vec<c64> {
    let n = m.rows;
    if n == 0 {
        return Vec::new();
    }
    if (0..n).all(|i| (0..n).any(|j| m.at(i, j) != 0.0)) {
        return crate::modal_coupling::damped_poles(m, c, k);
    }
    const SIGMA: f64 = 1.0;
    let size = 2 * n;
    let mut shifted = Mat::zeros(size, size); // A − σB
    let mut b = Mat::zeros(size, size);
    for i in 0..n {
        shifted.set(i, i, -SIGMA);
        shifted.set(i, n + i, 1.0);
        b.set(i, i, 1.0);
        for j in 0..n {
            shifted.set(n + i, j, -k.at(i, j));
            shifted.set(n + i, n + j, -c.at(i, j) - SIGMA * m.at(i, j));
            b.set(n + i, n + j, m.at(i, j));
        }
    }
    let inv = solve(shifted, b);
    let Ok(mu) = FMat::<f64>::from_fn(size, size, |i, j| inv.at(i, j)).eigenvalues() else {
        return Vec::new();
    };
    let top = mu.iter().map(|u| u.norm()).fold(0.0, f64::max);
    let lam: Vec<c64> = mu
        .iter()
        .filter(|u| u.norm() > 1e-6 * top) // an undamped pencil's infinite ones are a Jordan block: μ ~ √ε
        .map(|u| c64::new(SIGMA, 0.0) + c64::new(1.0, 0.0) / u)
        .collect();
    let big = lam.iter().map(|l| l.norm()).fold(0.0, f64::max);
    let tol = 1e-6 * big.max(1.0);
    let mut upper: Vec<c64> = lam.into_iter().filter(|l| l.im > tol).collect();
    upper.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
    upper
}

/// How far Ĉ is from diagonal in the kept modes, and how much it couples them to the boundary
/// (`substructure_damping`): the largest off-diagonal term of Ĉ_qq and the largest of Ĉ_qb, each relative to
/// √(Ĉ_rr Ĉ_ss); below `ROUND_OFF` either is 0.
pub fn substructure_damping(sub: &Substructure) -> (f64, f64) {
    let cr = &sub.c_red;
    let size = cr.rows;
    let rel = |i: usize, j: usize| {
        let d = (cr.at(i, i) * cr.at(j, j)).abs().sqrt();
        if d > 0.0 { cr.at(i, j).abs() / d } else { 0.0 }
    };
    let k = sub.n_kept;
    let mut qq = 0.0f64;
    let mut qb = 0.0f64;
    for i in 0..k {
        for j in 0..k {
            if i != j {
                qq = qq.max(rel(i, j));
            }
        }
        for j in k..size {
            qb = qb.max(rel(i, j));
        }
    }
    let chop = |v: f64| if v >= ROUND_OFF { v } else { 0.0 };
    (chop(qq), chop(qb))
}
