//! vib-app's tests, one program (#923): a module a file, so a change links one test binary, not one a file.
//! `autotests = false` in Cargo.toml keeps a new file from becoming a program of its own: add its `mod` here.
//! One page's tests: `cargo test -p vib-app --test main isolation_page::`.

mod acoustics_page;
mod bases_page;
mod bearings_page;
mod builder_page;
mod cms_page;
mod continuum_page;
mod contrast;
mod control_page;
mod controls;
mod coupling_page;
mod crash;
mod deriving_page;
mod diagnostics_page;
mod duffing_page;
mod fatigue_page;
mod fill;
mod fluid_page;
mod forcing_page;
mod frame_budget;
mod frame_page;
mod frf_page;
mod glyphs;
mod grip;
mod gyroscope_page;
mod helpers;
mod ink;
mod integration_page;
mod isolation_page;
mod jeffcott_page;
mod legends;
mod measurements_page;
mod mounts_page;
mod narrow;
mod oma_page;
mod painted;
mod paths;
mod pendulum_page;
mod planning_page;
mod plot_series;
mod pluck;
mod practice;
mod quarter_car_page;
mod random_page;
mod rigid_body_page;
mod scrubs;
mod sdof_page;
mod self_page;
mod settings;
mod shell;
mod shock_page;
mod signals_page;
mod sim_page;
mod stability_page;
mod state_page;
mod test_page;
mod timing;
mod torsional_page;
mod trial_notes;
mod updating_page;
mod variability_page;

/// Every file and folder in tests/ is a module here: with `autotests = false`, one left out would never build.
#[test]
fn every_test_file_is_a_module() {
    let main = include_str!("main.rs");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let module = (path.extension().is_some_and(|e| e == "rs") && stem != "main") || path.join("mod.rs").exists();
        if module {
            assert!(
                main.lines().any(|l| l == format!("mod {stem};")), // `lines`: a Windows checkout's CRLF too
                "tests/{stem} isn't a module of main.rs"
            );
        }
    }
}
