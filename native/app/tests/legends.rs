//! Every legend draws a sample of each series, a stroke as it's drawn or its marker, over egui_plot's dot (#950
//! B9: a solid and a dashed line of one color showed the same dot). `plots::samples` matches the legend's entries to
//! the plot's series by order; a named mark added without `plots::listed` or `Styled` would leave them unmatched.

use eframe::egui;
use egui_kittest::Harness;
use vib_app::look;
use vib_app::shell::Shell;
use vib_app::shown;

#[test]
fn every_legend_matches_its_series() {
    let mut harness = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    harness.run_steps(3);
    let mut bad = Vec::new();
    for info in harness.state().order().to_vec() {
        harness.state_mut().show(&info.attr);
        let tabs = harness.state_mut().page_mut().tab_names().len().max(1);
        for tab in 0..tabs {
            harness.state_mut().page_mut().set_tab(tab);
            harness.run_steps(3);
            // at rest, then running (a run's series fill legends that wait empty)
            for running in [false, true] {
                if running {
                    harness.key_press(egui::Key::Space);
                    harness.run_steps(8);
                }
                shown::start();
                harness.run_steps(2);
                for t in shown::take() {
                    if let Some(name) = t.strip_prefix("legend unmatched: ") {
                        bad.push(format!("{} tab {tab} (running {running}): {name}", info.attr));
                    }
                }
            }
            harness.key_press(egui::Key::Space);
            harness.run_steps(2);
        }
    }
    bad.dedup();
    assert!(bad.is_empty(), "{} legends left unmatched:\n{bad:#?}", bad.len());
}
