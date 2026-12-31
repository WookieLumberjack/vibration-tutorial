//! vib_tutorial in egui (#689 item 14): the app, natively first.
//!
//! The Python app it replaced was retired after v0.3.0 (#950 A12); its models stay as the reference. The models are
//! `native/models` (golden-checked against the Python); what the shell shares with the Python (the course's order,
//! the themes, the keys) is read from `native/data/`, which the Python exports (`data`). `shell` is the app,
//! `page` what a page is to it, `look` the fonts and themes, `controls` the shared controls, `jobs` the work done off the frame, `practice` the Practice window, `shown` the painted
//! texts the tests read; the ported pages (`sdof_page`) draw with `drawn`'s body and
//! free-body diagram, `plots`' still plots, `rich`'s text, `trials`' Things to try and
//! `challenge`'s spec problems tuned on the page.

pub mod acoustics_page;
pub mod bases_drawn;
pub mod bases_page;
pub mod bearings_page;
pub mod builder_drawn;
pub mod builder_page;
pub mod car_drawn;
pub mod chain_drawn;
pub mod challenge;
pub mod cms_matrices;
pub mod cms_page;
pub mod cms_runs;
pub mod continuum_page;
pub mod control_page;
pub mod controls;
pub mod coupling_page;
pub mod crash;
pub mod data;
pub mod deriving_drawn;
pub mod deriving_page;
pub mod diagnostics_drawn;
pub mod diagnostics_page;
pub mod drawn;
pub mod duffing_page;
pub mod equations_ui;
pub mod fatigue_page;
pub mod fluid_drawn;
pub mod fluid_page;
pub mod forcing_page;
pub mod frame_page;
pub mod frf_page;
pub mod grip;
pub mod gyroscope_drawn;
pub mod gyroscope_page;
pub mod icon;
pub mod ink;
pub mod integration_page;
pub mod isolation_drawn;
pub mod isolation_page;
pub mod jeffcott_page;
pub mod jobs;
pub mod look;
pub mod matrix_plot;
pub mod measurements_page;
pub mod mounts_drawn;
pub mod mounts_page;
pub mod notes_link;
pub mod notes_server;
pub mod oma_page;
pub mod page;
pub mod pendulum_drawn;
pub mod pendulum_page;
pub mod plane_body;
pub mod planning_page;
pub mod plots;
pub mod practice;
pub mod present;
pub mod quarter_car_page;
pub mod random_page;
pub mod rich;
pub mod rigid_body_page;
pub mod rigid_drawn;
pub mod ring_drawn;
pub mod rotor_drawn;
pub mod sdof_page;
pub mod self_drawn;
pub mod self_page;
pub mod settings;
pub mod shell;
pub mod shock_page;
pub mod shown;
pub mod signals_page;
pub mod sim_drawn;
pub mod sim_page;
pub mod sim_proto_page; // PROTOTYPE (branch sim-proto)
pub mod stability_page;
pub mod state_page;
pub mod table_drawn;
pub mod tables;
pub mod test_page;
pub mod timing;
pub mod torsional_drawn;
pub mod torsional_page;
pub mod trials;
pub mod updating_page;
pub mod variability_page;
