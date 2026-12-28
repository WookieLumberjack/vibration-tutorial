//! vib-models' tests, one program (#923): a module a file, so a change links one test binary, not one a file.
//! `autotests = false` in Cargo.toml keeps a new file from becoming a program of its own: add its `mod` here.
//! One module's tests: `cargo test -p vib-models --test main fatigue::`.

mod acoustics_views;
mod active_control;
mod bases;
mod bases_views;
mod builder_plain;
mod builder_views;
mod cms_views;
mod continuum;
mod continuum_bodies;
mod continuum_views;
mod control_views;
mod coupling_views;
mod deriving;
mod deriving_views;
mod diagnostics;
mod diagnostics_views;
mod duffing;
mod duffing_views;
mod eigen;
mod equations_snapshot;
mod fatigue;
mod fatigue_views;
mod fluid;
mod fluid_views;
mod forcing;
mod forcing_views;
mod frame;
mod frame_plain;
mod frame_views;
mod frf_matrix;
mod frf_views;
mod golden;
mod gyroscope;
mod gyroscope_views;
mod helpers;
mod identification;
mod integration;
mod integration_views;
mod isolation;
mod isolation_views;
mod live_acoustics;
mod live_builder;
mod live_continuum;
mod live_frame;
mod live_measurement;
mod live_modal_test;
mod live_oma;
mod live_planning;
mod live_random;
mod live_ring;
mod live_signals;
mod live_top;
mod live_train;
mod live_updating;
mod measure_plain;
mod modal;
mod modal_coupling;
mod modal_test_views;
mod model_updating;
mod mounts_views;
mod noise;
mod numerics_edges;
mod oma;
mod oma_views;
mod pendulum;
mod pendulum_views;
mod planning_views;
mod problems;
mod problems_by_page;
mod quarter_car;
mod quarter_car_views;
mod radiation;
mod random_vibration;
mod random_views;
mod rigid_body;
mod rigid_body_views;
mod rigid_mounts;
mod rotor;
mod rotor_builder;
mod rotor_fits;
mod rotor_measurements;
mod rotor_measurements_fit_views;
mod rotor_measurements_views;
mod rotor_swept_fit;
mod self_excited;
mod self_views;
mod shock;
mod shock_views;
mod signals;
mod signals_views;
mod sim_views;
mod sliding_top;
mod state_modes;
mod state_space_views;
mod substructure;
mod test_planning;
mod torsional;
mod torsional_views;
mod updating_views;
mod variability;
mod variability_views;
mod views;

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
