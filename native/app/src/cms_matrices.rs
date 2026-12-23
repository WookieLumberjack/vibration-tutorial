//! The Substructuring page's Matrices tab (`course/cms_matrices.py`): every step of the reduction with the current
//! numbers. The full model; the chain cut into substructures (each one's K, C, M, the interface entries split); the
//! component modes and T (fixed interface: Φ, Ψ; free interface: Φ, G_d and R); each substructure's reduced
//! matrices with its damping note; the reduced model assembled; its modes; its damping ratios against the chain's;
//! and each substructure's output and loads transformation matrices (back expansion). Each matrix is a
//! `tables::Table`, its cells tinted by block (interior, boundary, modal).

use eframe::egui::{self, Color32, FontId, Sense};
use vib_kernels::linalg::{Mat, solve};
use vib_models::modal::ModalResult;
use vib_models::oscillator::TWO_PI;
use vib_models::substructure::{CmsModel, Substructure, compare_modes, cond, substructure_damping};
use vib_models::text::{entry, number, tint};

use crate::look;
use crate::rich;

fn e(v: f64) -> String {
    entry(v, 1.0, 4)
}

fn sig4(v: f64) -> String {
    number(v, 4)
}

fn labels(dofs: &[usize]) -> Vec<String> {
    dofs.iter().map(|d| format!("x{}", d + 1)).collect()
}

fn join(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.join(", ")
    }
}

/// The groups of a substructure's DOFs in local order: interior, then boundary.
fn local_groups(sub: &Substructure) -> Vec<&'static str> {
    std::iter::repeat_n("i", sub.ni())
        .chain(std::iter::repeat_n("b", sub.nb()))
        .collect()
}

/// A substructure's reduced coordinates' names and groups: its kept modes, then its boundary DOFs.
fn reduced_labels(sub: &Substructure) -> (Vec<String>, Vec<&'static str>) {
    let mut names: Vec<String> = (0..sub.n_kept)
        .map(|k| format!("q<sub>{}{}</sub>", sub.name, k + 1))
        .collect();
    names.extend(labels(&sub.boundary));
    let groups = std::iter::repeat_n("q", sub.n_kept)
        .chain(std::iter::repeat_n("b", sub.nb()))
        .collect();
    (names, groups)
}

/// What a matrix table shows.
struct Shown<'a> {
    symbol: &'a str,
    rows: &'a [String],
    cols: &'a [String],
    row_groups: &'a [&'a str],
    col_groups: &'a [&'a str],
    dim_from: Option<usize>,
}

/// One matrix as a table (`matrix_html`): its entries to 4 figures, 0 below 10⁻¹⁰ of its largest.
fn table(ui: &mut egui::Ui, s: &Shown, value: impl Fn(usize, usize) -> f64, paint: &dyn Fn(&str) -> Color32) {
    let (nr, nc) = (s.rows.len(), s.cols.len());
    let scale = (0..nr)
        .flat_map(|i| (0..nc).map(move |j| (i, j)))
        .fold(0.0f64, |a, (i, j)| a.max(value(i, j).abs()));
    let entries: Vec<Vec<String>> = (0..nr)
        .map(|i| (0..nc).map(|j| entry(value(i, j), scale, 4)).collect())
        .collect();
    let marked = vec![vec![false; nc]; nr];
    let t = crate::tables::Table {
        symbol: s.symbol,
        unit: "",
        entries: &entries,
        rows: s.rows.iter().map(String::as_str).collect(),
        cols: s.cols.iter().map(String::as_str).collect(),
        row_groups: s.row_groups,
        col_groups: s.col_groups,
        marked: &marked,
        lit: None,
        dim_from: s.dim_from,
        tip: "",
    };
    crate::tables::table(ui, &t, paint);
}

/// A matrix `m` as a table, its rows and columns named and grouped.
fn mat(
    ui: &mut egui::Ui,
    symbol: &str,
    m: &Mat,
    r: (&[String], &[&str]),
    c: (&[String], &[&str]),
    paint: &dyn Fn(&str) -> Color32,
) {
    let shown = Shown {
        symbol,
        rows: r.0,
        cols: c.0,
        row_groups: r.1,
        col_groups: c.1,
        dim_from: None,
    };
    table(ui, &shown, |i, j| m.at(i, j), paint);
}

/// Tables in a row (`side_by_side`), wrapped where the tab is narrow.
fn side_by_side(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(14.0, 8.0);
        add(ui);
    });
}

fn heading(ui: &mut egui::Ui, t: &str) {
    ui.add_space(8.0);
    ui.label(egui::RichText::new(t).strong().size(look::TEXT_PX + 2.0));
}

fn text(ui: &mut egui::Ui, t: &str, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, t, false, paint);
}

/// The key to the cell tints (`legend_html`).
fn legend(ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
    ui.horizontal_wrapped(|ui| {
        ui.small("Cell colors:");
        for (pair, name) in [
            ("i|i", "interior–interior (ii)"),
            ("b|i", "interior–boundary (ib, bi)"),
            ("b|b", "boundary–boundary (bb)"),
            ("q|q", "modal–modal (qq)"),
            ("b|q", "modal–boundary (qb)"),
        ] {
            let fill = paint(&format!("block_tints.{pair}"));
            let galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    format!(" {name} "),
                    FontId::proportional(11.0),
                    ui.visuals().text_color(),
                )
            });
            let (r, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
            ui.painter().rect_filled(r, 0.0, fill);
            crate::shown::record("label", name);
            ui.painter().galley(r.min, galley, ui.visuals().text_color());
        }
    });
}

/// Every step of the reduction, with the current numbers (`matrices_html`).
pub fn matrices_ui(ui: &mut egui::Ui, model: &CmsModel, full: &ModalResult, paint: &dyn Fn(&str) -> Color32) {
    let system = &model.system;
    let n = system.n();
    let (m, c, k) = system.matrices();
    let subs = &model.substructures;
    let groups: Vec<&str> = (0..n)
        .map(|d| if model.boundary.contains(&d) { "b" } else { "i" })
        .collect();
    let all = labels(&(0..n).collect::<Vec<_>>());
    let interfaces: Vec<usize> = model.boundary[..model.boundary.len() - 1].to_vec();
    legend(ui, paint);

    heading(ui, "1. The full model");
    let cut = if interfaces.is_empty() {
        "(only the loaded tip: with no cut the whole chain is one substructure). ".to_string()
    } else {
        format!(
            "(the interface{} and the loaded tip). ",
            if interfaces.len() > 1 { "s" } else { "" }
        )
    };
    let interior: Vec<String> = all
        .iter()
        .zip(&groups)
        .filter(|(_, g)| **g == "i")
        .map(|(l, _)| l.clone())
        .collect();
    text(
        ui,
        &format!(
            "N = {n} physical DOFs. Boundary (master) DOFs: <b>{}</b> {cut}Interior: {}. K [N/m], C [N·s/m] and M \
             [kg]. C is assembled from the dampers exactly like K from the springs, so it has the same tridiagonal \
             pattern.",
            join(&labels(&model.boundary)),
            join(&interior)
        ),
        paint,
    );
    side_by_side(ui, |ui| {
        for (x, s) in [(&k, "K"), (&c, "C"), (&m, "M")] {
            mat(ui, s, x, (&all, &groups), (&all, &groups), paint);
        }
    });

    heading(ui, "2. Cut into substructures");
    for sub in subs {
        let springs: Vec<String> = sub
            .elements
            .iter()
            .map(|e| format!("k<sub>{}</sub>, c<sub>{}</sub>", e + 1, e + 1))
            .collect();
        text(
            ui,
            &format!(
                "<b>Substructure {}</b>: springs and dampers {}; interior {}; boundary {}. Reordered [interior | \
                 boundary]:",
                sub.name,
                springs.join(", "),
                join(&labels(&sub.interior)),
                join(&labels(&sub.boundary))
            ),
            paint,
        );
        let (l, g) = (labels(&sub.dofs()), local_groups(sub));
        side_by_side(ui, |ui| {
            for (x, s) in [(&sub.k, "K"), (&sub.c, "C"), (&sub.m, "M")] {
                mat(
                    ui,
                    &format!("{s}<sup>({})</sup>", sub.name),
                    x,
                    (&l, &g),
                    (&l, &g),
                    paint,
                );
            }
        });
    }
    let (ks, cs, ms) = (system.stiffness(), system.damping(), system.masses());
    for &j in &interfaces {
        let left = subs
            .iter()
            .find(|s| s.boundary.contains(&j) && !s.dofs().contains(&(j + 1)));
        let right = subs
            .iter()
            .find(|s| s.boundary.contains(&j) && left.is_none_or(|l| l.name != s.name));
        let (Some(left), Some(right)) = (left, right) else {
            continue;
        };
        let mass = if model.free() {
            format!(
                "is split half and half, {} to each, so that both have mass at every DOF their free modes can move \
                 (any split works: assembly adds them back). ",
                e(ms[j] / 2.0)
            )
        } else {
            format!("goes to {} (any split works: assembly adds them back). ", left.name)
        };
        text(
            ui,
            &format!(
                "The interface entry of the full model, K<sub>{a},{a}</sub> = k<sub>{a}</sub> + k<sub>{b}</sub> = {}, \
                 is split: {} goes to {} and {} to {}. C<sub>{a},{a}</sub> = c<sub>{a}</sub> + c<sub>{b}</sub> = {} \
                 splits the same way ({} + {}). The interface mass m<sub>{a}</sub> = {} {mass}Every other entry \
                 belongs to one substructure only, so K = Σ L<sub>s</sub><sup>T</sup>K<sup>(s)</sup>L<sub>s</sub> \
                 exactly, and the same for C and M.",
                e(k.at(j, j)),
                e(ks[j]),
                left.name,
                e(ks[j + 1]),
                right.name,
                e(c.at(j, j)),
                e(cs[j]),
                e(cs[j + 1]),
                e(ms[j]),
                a = j + 1,
                b = j + 2,
            ),
            paint,
        );
    }
    if model.free() {
        free_steps(ui, model, paint);
    } else {
        fixed_steps(ui, model, paint);
    }
    assembly_steps(ui, model, full, paint);
}

/// The component modes' frequencies, the kept ones bold, the discarded gray.
fn frequencies(sub: &Substructure) -> String {
    sub.omegas
        .iter()
        .map(|w| if *w > 1e-9 { w / TWO_PI } else { 0.0 })
        .enumerate()
        .map(|(r, f)| {
            if r < sub.n_kept {
                format!("<b>{}</b>", sig4(f))
            } else {
                tint("grey", &sig4(f), false)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// A substructure's Φ, its discarded columns gray.
fn phi_table(ui: &mut egui::Ui, sub: &Substructure, rows: &[usize], paint: &dyn Fn(&str) -> Color32) {
    let modes = sub.phi.cols;
    let cols: Vec<String> = (0..modes).map(|r| format!("φ<sub>{}</sub>", r + 1)).collect();
    let rl = labels(rows);
    let rg: Vec<&str> = if rows.len() == sub.ni() {
        vec!["i"; sub.ni()]
    } else {
        local_groups(sub)
    };
    let cg = vec!["q"; modes];
    let shown = Shown {
        symbol: &format!("Φ<sup>({})</sup>", sub.name),
        rows: &rl,
        cols: &cols,
        row_groups: &rg,
        col_groups: &cg,
        dim_from: Some(sub.n_kept),
    };
    table(ui, &shown, |i, j| sub.phi.at(i, j), paint);
}

/// A substructure's T, local DOFs by reduced coordinates.
fn t_table(ui: &mut egui::Ui, sub: &Substructure, paint: &dyn Fn(&str) -> Color32) {
    let (red, red_g) = reduced_labels(sub);
    mat(
        ui,
        &format!("T<sup>({})</sup>", sub.name),
        &sub.t,
        (&labels(&sub.dofs()), &local_groups(sub)),
        (&red, &red_g),
        paint,
    );
}

/// A substructure's K̂, Ĉ and M̂.
fn reduced_tables(ui: &mut egui::Ui, sub: &Substructure, paint: &dyn Fn(&str) -> Color32) {
    let (red, red_g) = reduced_labels(sub);
    side_by_side(ui, |ui| {
        for (x, s) in [(&sub.k_red, "K̂"), (&sub.c_red, "Ĉ"), (&sub.m_red, "M̂")] {
            mat(
                ui,
                &format!("{s}<sup>({})</sup>", sub.name),
                x,
                (&red, &red_g),
                (&red, &red_g),
                paint,
            );
        }
    });
}

/// Craig–Bampton's steps 3 to 6: fixed-interface modes, constraint modes, T, reduced matrices (`_fixed_steps`).
fn fixed_steps(ui: &mut egui::Ui, model: &CmsModel, paint: &dyn Fn(&str) -> Color32) {
    let subs = &model.substructures;
    heading(ui, "3. Fixed-interface normal modes");
    text(
        ui,
        "Boundary clamped (x<sub>b</sub> = 0): K<sub>ii</sub>φ = ω²M<sub>ii</sub>φ, mass-normalized so \
         Φ<sup>T</sup>M<sub>ii</sub>Φ = I. These are <i>undamped</i> modes: C plays no part in choosing the basis \
         (steps 3 to 5). It is only projected onto that basis in step 6.",
        paint,
    );
    for sub in subs {
        if sub.ni() == 0 {
            text(
                ui,
                &format!(
                    "<b>{}</b> has no interior DOFs, so it has no fixed-interface modes: it is represented by its \
                     boundary DOFs alone.",
                    sub.name
                ),
                paint,
            );
            continue;
        }
        text(
            ui,
            &format!(
                "<b>{}</b>: f = {} Hz (<b>bold</b>: kept, {} of {}; gray: discarded).",
                sub.name,
                frequencies(sub),
                sub.n_kept,
                sub.ni()
            ),
            paint,
        );
        phi_table(ui, sub, &sub.interior, paint);
    }

    heading(ui, "4. Constraint modes");
    text(
        ui,
        "Ψ = −K<sub>ii</sub><sup>−1</sup>K<sub>ib</sub>: column j is the static shape of the interior when boundary \
         DOF j moves 1 m and the other boundary DOFs are held. Along a chain the interior simply interpolates \
         between its boundary masses, weighted by the spring flexibilities.",
        paint,
    );
    if subs.iter().all(|s| s.ni() == 0) {
        text(ui, "No interior DOFs.", paint);
    } else {
        side_by_side(ui, |ui| {
            for sub in subs.iter().filter(|s| s.ni() > 0) {
                psi_table(ui, sub, "Ψ", paint);
            }
        });
    }

    heading(ui, "5. Transformation");
    text(
        ui,
        "[x<sub>i</sub>; x<sub>b</sub>] = T [q; x<sub>b</sub>] with T = [ Φ<sub>k</sub> Ψ ; 0 I ]. Only the kept modes \
         appear, so T is tall: that is the reduction.",
        paint,
    );
    side_by_side(ui, |ui| {
        for sub in subs {
            t_table(ui, sub, paint);
        }
    });

    heading(ui, "6. Reduced substructure matrices");
    text(
        ui,
        "K̂ = T<sup>T</sup>KT is block diagonal: the kept ω² (in rad²/s²) for q, and the boundary stiffness \
         K̂<sub>bb</sub> = K<sub>bb</sub> − K<sub>bi</sub>K<sub>ii</sub><sup>−1</sup>K<sub>ib</sub>. M̂ = \
         T<sup>T</sup>MT has I for q and the coupling M̂<sub>qb</sub>. The damping is projected onto the same basis, \
         Ĉ = T<sup>T</sup>CT:",
        paint,
    );
    text(
        ui,
        "    Ĉ<sub>qq</sub> = Φ<sub>k</sub><sup>T</sup>C<sub>ii</sub>Φ<sub>k</sub>,   Ĉ<sub>qb</sub> = \
         Φ<sub>k</sub><sup>T</sup>(C<sub>ii</sub>Ψ + C<sub>ib</sub>),   Ĉ<sub>bb</sub> = C<sub>bb</sub> + \
         C<sub>bi</sub>Ψ + Ψ<sup>T</sup>C<sub>ib</sub> + Ψ<sup>T</sup>C<sub>ii</sub>Ψ",
        paint,
    );
    text(
        ui,
        "Unlike K̂, Ĉ is <b>not</b> block diagonal in general. Ψ is a static solution for K, not for C, so \
         Ĉ<sub>qb</sub> ≠ 0, and the undamped Φ<sub>k</sub> only diagonalize Ĉ<sub>qq</sub> when the damping is \
         proportional. The exception is damping proportional to stiffness inside the substructure (C<sup>(s)</sup> = \
         βK<sup>(s)</sup>, e.g. every c<sub>i</sub>/k<sub>i</sub> equal): then Ĉ = βK̂ and it inherits K̂'s \
         block-diagonal form. The diagonal of Ĉ<sub>qq</sub> gives each kept fixed-interface mode a damping ratio \
         ζ<sub>r</sub> = Ĉ<sub>rr</sub> / 2ω<sub>r</sub>.",
        paint,
    );
    for sub in subs {
        reduced_tables(ui, sub, paint);
        text(ui, &damping_note(sub), paint);
    }
}

/// A substructure's Ψ (or R): interior by boundary.
fn psi_table(ui: &mut egui::Ui, sub: &Substructure, symbol: &str, paint: &dyn Fn(&str) -> Color32) {
    mat(
        ui,
        &format!("{symbol}<sup>({})</sup>", sub.name),
        &sub.psi,
        (&labels(&sub.interior), &vec!["i"; sub.ni()]),
        (&labels(&sub.boundary), &vec!["b"; sub.nb()]),
        paint,
    );
}

/// Rubin's and MacNeal's steps 3 to 6: free-interface modes, residual flexibility, T, reduced matrices
/// (`_free_steps`).
fn free_steps(ui: &mut egui::Ui, model: &CmsModel, paint: &dyn Fn(&str) -> Color32) {
    let subs = &model.substructures;
    heading(ui, "3. Free-interface normal modes");
    text(
        ui,
        "Boundary free: Kφ = ω²Mφ over <i>all</i> the substructure's DOFs, mass-normalized so Φ<sup>T</sup>MΦ = I. \
         Every mode moves the boundary too. Rigid-body modes (ω = 0) come first and are always kept. These are \
         <i>undamped</i> modes: C plays no part in choosing the basis.",
        paint,
    );
    for sub in subs {
        if sub.ni() == 0 {
            text(
                ui,
                &format!(
                    "<b>{}</b> has no interior DOFs, so there is nothing to reduce: it is kept as its physical boundary \
                     DOFs.",
                    sub.name
                ),
                paint,
            );
            continue;
        }
        let rigid = match sub.n_rigid {
            0 => String::new(),
            1 => " 1 rigid-body mode at 0 Hz.".into(),
            r => format!(" {r} rigid-body modes at 0 Hz."),
        };
        text(
            ui,
            &format!(
                "<b>{}</b>: f = {} Hz (<b>bold</b>: kept, {} of {}; gray: discarded).{rigid}",
                sub.name,
                frequencies(sub),
                sub.n_kept,
                sub.omegas.len()
            ),
            paint,
        );
        phi_table(ui, sub, &sub.dofs(), paint);
    }

    heading(ui, "4. Residual flexibility");
    text(
        ui,
        "G<sub>d</sub> = Φ<sub>d</sub>Λ<sub>d</sub><sup>−1</sup>Φ<sub>d</sub><sup>T</sup> [m/N]: the static \
         flexibility of the <i>discarded</i> modes, which respond almost statically to the interface forces because \
         they are high in frequency. Without rigid-body modes it equals K<sup>−1</sup> − \
         Φ<sub>k</sub>Λ<sub>k</sub><sup>−1</sup>Φ<sub>k</sub><sup>T</sup>, so in practice the discarded modes are \
         never computed. Only its boundary columns are used: G<sub>d</sub>E<sub>b</sub> are the residual attachment \
         modes. Scaled to a unit boundary displacement, R = G<sub>ib</sub>G<sub>bb</sub><sup>−1</sup>.",
        paint,
    );
    for sub in subs.iter().filter(|s| s.ni() > 0) {
        let (l, g) = (labels(&sub.dofs()), local_groups(sub));
        side_by_side(ui, |ui| {
            if let Some(gd) = &sub.g {
                mat(
                    ui,
                    &format!("G<sub>d</sub><sup>({})</sup>", sub.name),
                    gd,
                    (&l, &g),
                    (&l, &g),
                    paint,
                );
            }
            psi_table(ui, sub, "R", paint);
        });
    }

    heading(ui, "5. Transformation");
    text(
        ui,
        "x = Φ<sub>k</sub>q + G<sub>d</sub>E<sub>b</sub>f<sub>b</sub>. Its boundary rows give f<sub>b</sub> = \
         G<sub>bb</sub><sup>−1</sup>(x<sub>b</sub> − Φ<sub>bk</sub>q), and substituting: [x<sub>i</sub>; \
         x<sub>b</sub>] = T [q; x<sub>b</sub>] with T = [ Φ<sub>ik</sub> − RΦ<sub>bk</sub>  R ; 0  I ]. The same \
         shape as Craig–Bampton's T, so x<sub>b</sub> is physical and assembly is unchanged. The modal columns are \
         the kept free modes with their boundary motion taken out.",
        paint,
    );
    side_by_side(ui, |ui| {
        for sub in subs {
            t_table(ui, sub, paint);
        }
    });

    heading(ui, "6. Reduced substructure matrices");
    text(
        ui,
        "K̂ = T<sup>T</sup>KT = [ Λ<sub>k</sub> + Φ<sub>bk</sub><sup>T</sup>G<sub>bb</sub><sup>−1</sup>Φ<sub>bk</sub> \
          −Φ<sub>bk</sub><sup>T</sup>G<sub>bb</sub><sup>−1</sup> ; −G<sub>bb</sub><sup>−1</sup>Φ<sub>bk</sub>  \
         G<sub>bb</sub><sup>−1</sup> ]: unlike Craig–Bampton, the modes are coupled to the boundary by stiffness. \
         G<sub>bb</sub><sup>−1</sup> is the residual stiffness at the boundary.",
        paint,
    );
    if model.method == "rubin" {
        text(
            ui,
            "<b>Rubin</b>: M̂ = T<sup>T</sup>MT, a Rayleigh–Ritz projection. The residual attachment modes carry mass \
             (the <i>residual mass</i>), so the modes are coupled to the boundary by mass as well. The damping is \
             projected the same way, Ĉ = T<sup>T</sup>CT.",
            paint,
        );
    } else {
        text(
            ui,
            "<b>MacNeal</b>: the residual flexibility is a massless spring. Only the kept modes carry inertia: M̂ = \
             [ I 0 ; 0 0 ], so the boundary rows of M̂ are zero. The damping is projected like the stiffness, Ĉ = \
             T<sup>T</sup>CT (damping was not part of MacNeal's method; this way it differs from Rubin's only in the \
             mass).",
            paint,
        );
    }
    for sub in subs {
        reduced_tables(ui, sub, paint);
        if sub.ni() > 0 && sub.n_kept > 0 {
            let zetas: Vec<String> = (0..sub.n_kept)
                .map(|r| {
                    let w = sub.omegas[r];
                    if w < 1e-9 {
                        return "rigid".into();
                    }
                    let size = sub.phi.rows;
                    let modal: f64 = (0..size)
                        .map(|i| {
                            (0..size)
                                .map(|j| sub.phi.at(i, r) * sub.c.at(i, j) * sub.phi.at(j, r))
                                .sum::<f64>()
                        })
                        .sum();
                    format!("{:.4}", modal / (2.0 * w))
                })
                .collect();
            text(
                ui,
                &format!(
                    "<b>{}</b>: kept free-interface ζ = φ<sub>r</sub><sup>T</sup>Cφ<sub>r</sub> / 2ω<sub>r</sub> = {}.",
                    sub.name,
                    zetas.join(", ")
                ),
                paint,
            );
        }
    }
}

/// Steps 7 to 10, the same for every method: assemble, solve and recover, damping, back expansion
/// (`_assembly_steps`).
fn assembly_steps(ui: &mut egui::Ui, model: &CmsModel, full: &ModalResult, paint: &dyn Fn(&str) -> Color32) {
    let n = model.system.n();
    let subs = &model.substructures;
    let groups: Vec<&str> = (0..n)
        .map(|d| if model.boundary.contains(&d) { "b" } else { "i" })
        .collect();
    let all = labels(&(0..n).collect::<Vec<_>>());
    let interfaces: Vec<usize> = model.boundary[..model.boundary.len() - 1].to_vec();
    heading(ui, "7. Assemble the reduced model");
    if interfaces.is_empty() {
        text(
            ui,
            &format!(
                "Coordinates [q, x<sub>b</sub>]: {} DOFs instead of {n} ({} modal + 1 boundary). With no cut there is \
                 only substructure A, so there is nothing to join: the reduced model is A's own reduced matrices.",
                model.n_red(),
                model.n_modal()
            ),
            paint,
        );
    } else {
        let many = interfaces.len() > 1;
        text(
            ui,
            &format!(
                "Coordinates [q, x<sub>b</sub>]: {} DOFs instead of {n} ({} modal + {} boundary). The interface DOF{} \
                 {} {} shared, so the entries of the substructures on either side add on its row and column, just \
                 like element matrices in step 1. The q of different substructures never touch.",
                model.n_red(),
                model.n_modal(),
                model.boundary.len(),
                if many { "s" } else { "" },
                join(&labels(&interfaces)),
                if many { "are" } else { "is" }
            ),
            paint,
        );
    }
    let glabels: Vec<String> = model
        .labels
        .iter()
        .map(|l| {
            l.strip_prefix("q_")
                .map_or(l.clone(), |rest| format!("q<sub>{rest}</sub>"))
        })
        .collect();
    let ggroups: Vec<&str> = model
        .labels
        .iter()
        .map(|l| if l.starts_with("q_") { "q" } else { "b" })
        .collect();
    for &j in &interfaces {
        let Some(g) = model.labels.iter().position(|l| *l == format!("x{}", j + 1)) else {
            continue;
        };
        let pieces: Vec<String> = [("K̂", &model.k), ("Ĉ", &model.c), ("M̂", &model.m)]
            .iter()
            .enumerate()
            .map(|(which, (sym, total))| {
                let terms: Vec<String> = subs
                    .iter()
                    .filter(|s| s.boundary.contains(&j))
                    .map(|s| {
                        let at = s.n_kept + s.boundary.partition_point(|&b| b < j);
                        let local = [&s.k_red, &s.c_red, &s.m_red][which];
                        format!("{} ({})", e(local.at(at, at)), s.name)
                    })
                    .collect();
                format!(
                    "{sym}<sub>x{a},x{a}</sub> = {} = {}",
                    terms.join(" + "),
                    e(total.at(g, g)),
                    a = j + 1
                )
            })
            .collect();
        text(ui, &format!("At the interface: {}.", pieces.join("; ")), paint);
    }
    side_by_side(ui, |ui| {
        for (x, s) in [(&model.k, "K̂"), (&model.c, "Ĉ"), (&model.m, "M̂")] {
            mat(ui, s, x, (&glabels, &ggroups), (&glabels, &ggroups), paint);
        }
    });

    heading(ui, "8. Solve and recover");
    text(
        ui,
        "K̂φ̂ = ω²M̂φ̂ gives the reduced model's modes; the physical shapes are x = Tφ̂, with the global T below (rows: \
         physical DOFs, columns: reduced coordinates). The comparison table and the Modes & FRF tab compare them \
         with the full model.",
        paint,
    );
    if model.method == "macneal" {
        text(
            ui,
            &format!(
                "MacNeal's M̂ is zero on the boundary rows, so the boundary DOFs have no inertia: they follow the modes \
                 statically. They are condensed out first, K̂<sub>c</sub> = K̂<sub>qq</sub> − \
                 K̂<sub>qb</sub>K̂<sub>bb</sub><sup>−1</sup>K̂<sub>bq</sub>, which leaves {} modes, and recovered as \
                 x<sub>b</sub> = −K̂<sub>bb</sub><sup>−1</sup>K̂<sub>bq</sub>q.",
                model.omegas.len()
            ),
            paint,
        );
    }
    mat(ui, "T", &model.t, (&all, &groups), (&glabels, &ggroups), paint);
    let freqs: Vec<String> = model.fn_hz().into_iter().map(sig4).collect();
    text(
        ui,
        &format!("Reduced-model natural frequencies: {} Hz.", freqs.join(", ")),
        paint,
    );
    damped_comparison(ui, model, full, paint);
    recovery_step(ui, model, paint);
}

/// Step 9: the exact damping ratios of the reduced model and of the chain, mode by mode (`_damped_comparison`).
fn damped_comparison(ui: &mut egui::Ui, model: &CmsModel, full: &ModalResult, paint: &dyn Fn(&str) -> Color32) {
    heading(ui, "9. Damping in the reduced model");
    text(
        ui,
        "The frequencies above ignore damping. The reduced model does include it: Ĉ is used for the FRF on the Modes \
         & FRF tab, and the damped eigenvalues of M̂p̈ + Ĉṗ + K̂p = 0 give its damping ratios. Both columns are exact \
         (state-space) values, so any difference comes from the reduction alone. The comparison table on the left \
         shows the same two columns.",
        paint,
    );
    let short = model.short_name();
    let heads = [
        "Mode".to_string(),
        "ζ true".into(),
        format!("ζ {short}"),
        "ζ error".into(),
    ];
    egui::Frame::group(ui.style()).show(ui, |ui| {
        egui::Grid::new("cms damping")
            .num_columns(4)
            .spacing([14.0, 3.0])
            .striped(true)
            .show(ui, |ui| {
                for h in &heads {
                    ui.strong(h);
                }
                ui.end_row();
                for c in compare_modes(model, full) {
                    let mut cells = vec![
                        c.index.to_string(),
                        c.zeta_true.map_or("overdamped".into(), |z| format!("{z:.4}")),
                    ];
                    match (c.fn_red, c.zeta_red) {
                        (None, _) => cells.extend([tint("grey", "not in model", false), "—".into()]),
                        (Some(_), None) => cells.extend(["overdamped".into(), "—".into()]),
                        (Some(_), Some(zr)) => {
                            let err = c.zeta_error();
                            let shown = err.map_or("—".into(), |er| {
                                let role = if er.abs() < 1e-3 {
                                    "good"
                                } else if er.abs() < 0.05 {
                                    "fair"
                                } else {
                                    "poor"
                                };
                                tint(
                                    role,
                                    &format!("{}%", vib_models::text::number_with(100.0 * er, 3, false, true)),
                                    false,
                                )
                            });
                            cells.extend([format!("{zr:.4}"), shown]);
                        }
                    }
                    for cell in cells {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            rich::painted(ui, &cell, false, paint);
                        });
                    }
                    ui.end_row();
                }
            });
    });
    text(
        ui,
        "With stiffness-proportional damping (the default), ζ<sub>r</sub> = βω<sub>r</sub>/2, so ζ CB errs exactly as \
         much as the frequency does. With non-proportional damping (try c<sub>1</sub> = 15 on the Simulation page), \
         the coupling terms of Ĉ matter, and truncating modes also loses the damping they carried: the higher modes' \
         ζ can be off by much more than their frequency.",
        paint,
    );
}

/// Step 10: each substructure's output (OTM) and loads (LTM) transformation matrices (`_recovery_step`).
fn recovery_step(ui: &mut egui::Ui, model: &CmsModel, paint: &dyn Fn(&str) -> Color32) {
    heading(ui, "10. Back expansion (data recovery)");
    text(
        ui,
        "The coupled solve gives p = [q, x<sub>b</sub>] only. Each substructure recovers its interior from its own q \
         and boundary DOFs with its rows of T (the output transformation matrix, OTM), and its spring forces \
         k<sub>e</sub>(x<sub>e</sub> − x<sub>e−1</sub>) with the loads transformation matrix (LTM). The <i>Back \
         expansion</i> tab applies them in time.",
        paint,
    );
    let (_, _, k) = model.system.matrices();
    let ks = model.system.stiffness();
    for sub in &model.substructures {
        if sub.ni() == 0 {
            text(
                ui,
                &format!("<b>{}</b> has no interior masses: nothing to recover.", sub.name),
                paint,
            );
            continue;
        }
        let (cols, cgroups) = reduced_labels(sub);
        let rows = labels(&sub.interior);
        let ig = vec!["i"; sub.ni()];
        let dofs = sub.dofs();
        let local = |d: usize| dofs.iter().position(|&x| x == d);
        // spring e joins node e − 1 (or the ground) to node e; both are DOFs of this substructure
        let nc = sub.t.cols;
        let mut ltm = Mat::zeros(sub.elements.len(), nc);
        for (r, &el) in sub.elements.iter().enumerate() {
            for j in 0..nc {
                let here = local(el).map_or(0.0, |a| sub.t.at(a, j));
                let before = if el > 0 {
                    local(el - 1).map_or(0.0, |a| sub.t.at(a, j))
                } else {
                    0.0
                };
                ltm.set(r, j, ks[el] * (here - before));
            }
        }
        let springs: Vec<String> = sub.elements.iter().map(|e| format!("k<sub>{}</sub>", e + 1)).collect();
        let sg = vec!["i"; springs.len()];
        let what = if sub.free {
            "Φ<sub>ik</sub> − RΦ<sub>bk</sub> in the q columns and R in the boundary columns. Boundary only (static) \
             uses −K<sub>ii</sub><sup>−1</sup>K<sub>ib</sub> instead, the exact static shape, shown on the right."
        } else {
            "Φ<sub>k</sub> in the q columns and Ψ in the boundary columns. Boundary only (static) keeps just the Ψ \
             columns."
        };
        text(
            ui,
            &format!("<b>{}</b>: x<sub>i</sub> = OTM [q; x<sub>b</sub>], {what}", sub.name),
            paint,
        );
        let kii = k.select(&sub.interior, &sub.interior);
        let guyan = (sub.free && cond(&kii) < 1e12).then(|| {
            let kib = k.select(&sub.interior, &sub.boundary);
            let x = solve(kii, kib);
            x.combine(-1.0, &x, 0.0)
        });
        side_by_side(ui, |ui| {
            let shown = Shown {
                symbol: &format!("OTM<sup>({})</sup>", sub.name),
                rows: &rows,
                cols: &cols,
                row_groups: &ig,
                col_groups: &cgroups,
                dim_from: None,
            };
            table(ui, &shown, |i, j| sub.t.at(i, j), paint);
            mat(
                ui,
                &format!("LTM<sup>({})</sup> [N]", sub.name),
                &ltm,
                (&springs, &sg),
                (&cols, &cgroups),
                paint,
            );
            if let Some(g) = &guyan {
                mat(
                    ui,
                    "−K<sub>ii</sub><sup>−1</sup>K<sub>ib</sub>",
                    g,
                    (&rows, &ig),
                    (&labels(&sub.boundary), &vec!["b"; sub.nb()]),
                    paint,
                );
            }
        });
    }
}

/// A substructure's damping note: its fixed-interface ζ, and how much Ĉ couples (`_damping_note`).
fn damping_note(sub: &Substructure) -> String {
    if sub.n_kept == 0 {
        return format!(
            "<b>{}</b> keeps no modes, so Ĉ<sup>({})</sup> is just the damping seen from the boundary (Ĉ<sub>bb</sub>).",
            sub.name, sub.name
        );
    }
    let (modal, boundary) = substructure_damping(sub);
    let zetas: Vec<String> = (0..sub.n_kept)
        .map(|r| format!("{:.4}", sub.c_red.at(r, r) / (2.0 * sub.omegas[r])))
        .collect();
    let verdict = if modal.max(boundary) < 1e-6 {
        "Ĉ has the same block-diagonal form as K̂: the damping in this substructure is proportional to its stiffness, \
         so it couples nothing."
            .to_string()
    } else {
        let found: Vec<String> = [("between kept modes", modal), ("mode–boundary", boundary)]
            .iter()
            .filter(|(_, v)| *v >= 1e-6)
            .map(|(name, v)| format!("{name} {v:.2}"))
            .collect();
        format!(
            "Ĉ couples what K̂ keeps apart. Largest relative coupling {} (0 = none, 1 = as large as the diagonal \
             terms).",
            found.join(", ")
        )
    };
    format!(
        "<b>{}</b>: fixed-interface ζ = {}. {verdict}",
        sub.name,
        zetas.join(", ")
    )
}
