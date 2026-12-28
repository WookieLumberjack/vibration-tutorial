//! vib_tutorial's models in plain Rust, on faer and the kernels: the core of the egui port (#689 item 14).
//!
//! The kernels crate (`native/kernels`) holds hot loops the Python app calls; this one holds models a front end
//! other than Qt runs whole, building on them: the chain (`chain`), its input (`forcing`), the step clock
//! (`stepping`), the chain stepped with its energy ledger and live changes (`simulator`), the Single oscillator's
//! closed forms (`oscillator`), its damping laws matched at f_n (`damping_models`), its mass with a Zener arm
//! (`arm_mass`), its live mass (`live_mass`, its energy books on `live_run`'s), its state and panels (`sdof`, the
//! laws' panels `damping`), recorder (`recorder`, on `signals`' phasor fit), session (`sdof_session`), free-body
//! diagram (`free_body`), grips (`grips`) and practice problems (`sdof_problems`, on `practice`); what the views are made of (`plot`'s curves, `numeric`'s NumPy and
//! SciPy routines) and the numbers as the pages print them (`text`); and Rotor stability's
//! rotors: the Jeffcott rotor with a massless shaft (`rotor_system`, its oil films `fluid_bearing`, its magnets
//! `magnetic_bearing`), its whirl
//! modes, Campbell diagram, onset and presets (`rotor_modes`), its time response (`rotor_simulator`), the live
//! rotor (`live_rotor`, its spectra `rotor_waterfall`; the Bearings page's at journal A, `live_bearing`), the Jeffcott page's state, views and practice problems
//! (`jeffcott_trials`, `jeffcott`, `jeffcott_problems`), Rotor stability's state, views and session
//! (`stability_trials`, `stability`, `stability_session`, on the Jeffcott page's body and free-body diagram), the
//! Bearings page's state, views and practice problems (`bearings_trials`, `bearings`, `bearings_problems`), the Rotor
//! builder's rotor, assembled on a beam mesh, its modes and sweep (`rotor_builder`, `rotor_builder_sweep`), its live run
//! (`live_builder`), its page's state, views and practice problems (`rotor_builder_trials`, `builder_views`,
//! `rotor_builder_problems`) and the asymmetric shaft's rotating frame (`rotor`); and Pendulums' pendulum (`pendulum`, on `ode`'s
//! RK4 step and quadrature) live pendulum (`live_pendulum`), state (`pendulum_trials`), views (`pendulum_views`) and practice problems
//! (`pendulum_problems`); and Vibration isolation's machine on its mounts (`isolation`, its bounded peak search
//! `numeric::fminbound`), its live run (`live_isolation`), state (`isolation_trials`), views (`isolation_views`) and practice
//! problems (`isolation_problems`); and Forcing an oscillator's pulses (`transient`), periodic forces (`periodic`), live
//! forced mass (`live_forcing`), state (`forcing_trials`), views (`forcing_views`) and practice problems
//! (`forcing_problems`); and Deriving the equations' disc rolling on a sliding block (`disc_block`, stepped
//! exactly through stick and slip) and double pendulum (`double_pendulum`), and their live runs (`live_disc_block`,
//! `live_double_pendulum`); and Coordinates & bases' two masses in any basis (`bases`, stepped exactly, free or on a
//! rail) and their live run (`live_bases`), its state
//! (`bases_trials`), views (`bases_views`) and practice problems (`bases_problems`); State-space modes' bases of the
//! state (`state_modes`), its state (`state_space_trials`), views (`state_space_views`) and practice problems
//! (`state_space_problems`); 3D rigid body's rotations (`rotation`), its body tumbling (`rigid_body`), its live run
//! (`live_rigid_body`), its state (`rigid_body_trials`), views (`rigid_body_views`, with the Components tab's
//! `components`) and problems (`rigid_body_problems`), with the equations at an instant written out
//! (`equations_snapshot`); Simulation & modal analysis's modes of the chain (`modal`), friction's frequency response
//! (`describing`), the exact modes against the approximation and a damper swept (`complex_modes`), the presets
//! (`presets`), its state (`sim_trials`), views (`sim_views`), Damping tab (`damper_sweep`) and problems
//! (`sim_problems`); FRF matrix's receptance matrix and its modal terms (`frf_matrix`) and force identification
//! (`force_id`, its draws `frf_draws`), its state and views (`frf_views`), Forces tab (`frf_forces`) and problems
//! (`frf_problems`); Rigid body on mounts' box on its six-mode mounts (`rigid_mounts`), its live run
//! (`live_mounts`), state (`mounts_trials`), views (`mounts_views`) and problems (`mounts_problems`);
//! Modal coupling's two subsystems, their oscillators, the 2-DOF model, its FRFs and sweeps (`modal_coupling`),
//! its state and views (`coupling_views`, the cells in `table`) and problems (`coupling_problems`).
//! Substructuring's reductions, Craig–Bampton, Rubin and MacNeal (`substructure`), the reduced model stepped beside
//! the chain (`cms_response`) and the back expansion (`back_expansion`), its state and views (`cms_views`) and
//! problems (`cms_problems`). Numerical integration's schemes, their amplification and spectral properties
//! (`integration`), its live run (`live_integration`), its state and views (`integration_views`) and problems
//! (`integration_problems`). Continuous systems' string, bar and beam, their exact modes, meshes and dispersion
//! (`continuum`), and Timoshenko's beams and the plates (`beams_plates`), and its live bodies (`continuum_bodies`) and live run (`live_continuum`), views (`continuum_views`) and problems (`continuum_problems`). It needs faer for a general real matrix's complex eigenvalues, which nalgebra lacks.
//!
//! Python stays the reference: each model mirrors a Python function, and `tests/golden.rs` checks it against the
//! numbers the Python keeps in `tests/golden/*.json` (`tests/golden.py` in the repo says what they hold).
//!
//! Working on it: no Python, no I/O, nothing that doesn't build for wasm32-unknown-unknown (CI builds
//! `examples/size.rs` there and holds it to a size budget). Name each model after the Python it mirrors.
//!
//! With the `serde` feature (the app turns it on), each page's state reads from its exported JSON by derive
//! (`plain`), not by indexing the JSON by hand.
//!
//! Memo caches (#950 A-5): a few models keep what's slow to work out and asked for again in a `thread_local!`, so
//! each thread (a page's worker, a test) has its own. Each is bounded by what it's keyed on, not by a size limit,
//! which keeps them small: `radiation`'s Gauss–Legendre rules (a few orders), `beams_plates`' clamped-circle roots
//! (by count), `continuum`'s beam roots and convergence runs (by end conditions, scheme and count, from fixed
//! lists), `continuum_bodies`' unit shapes (the same keys) and its plates (the last 16 kept), `cms_problems`' fewest
//! coordinates (a problem's few cases) and `filters`' FFT plans (by length, the lengths a page uses). A new cache
//! keyed on something the reader sets freely (a mass, a speed) needs a bound like the plates'.

pub mod acoustics_problems;
pub mod acoustics_trials;
pub mod acoustics_views;
pub mod active_control;
pub mod added_mass;
pub mod arm_mass;
pub mod back_expansion;
pub mod bases;
pub mod bases_problems;
pub mod bases_trials;
pub mod bases_views;
pub mod beams_plates;
pub mod bearings;
pub mod bearings_problems;
pub mod bearings_trials;
pub mod builder_views;
pub mod chain;
pub mod cms_problems;
pub mod cms_response;
pub mod cms_views;
pub mod complex_modes;
pub mod components;
pub mod continuum;
pub mod continuum_bodies;
pub mod continuum_problems;
pub mod continuum_views;
pub mod control_problems;
pub mod control_trials;
pub mod control_views;
pub mod coupling_problems;
pub mod coupling_views;
pub mod damper_sweep;
pub mod damping;
pub mod damping_models;
pub mod deriving_problems;
pub mod deriving_trials;
pub mod deriving_views;
pub mod describing;
pub mod diagnostics;
pub mod diagnostics_problems;
pub mod diagnostics_trials;
pub mod diagnostics_views;
pub mod disc_block;
pub mod double_pendulum;
pub mod duffing;
pub mod duffing_problems;
pub mod duffing_trials;
pub mod duffing_views;
pub mod equations_snapshot;
pub mod fatigue;
pub mod fatigue_problems;
pub mod fatigue_trials;
pub mod fatigue_views;
pub mod filters;
pub mod fluid_bearing;
pub mod fluid_problems;
pub mod fluid_trials;
pub mod fluid_views;
pub mod force_id;
pub mod forcing;
pub mod forcing_problems;
pub mod forcing_trials;
pub mod forcing_views;
pub mod frame;
pub mod frame_problems;
pub mod frame_response;
pub mod frame_views;
pub mod free_body;
pub mod frf_draws;
pub mod frf_forces;
pub mod frf_matrix;
pub mod frf_problems;
pub mod frf_views;
pub mod grips;
pub mod gyroscope;
pub mod gyroscope_problems;
pub mod gyroscope_views;
pub mod identification;
pub mod integration;
pub mod integration_problems;
pub mod integration_views;
pub mod isolation;
pub mod isolation_problems;
pub mod isolation_trials;
pub mod isolation_views;
pub mod jeffcott;
pub mod jeffcott_problems;
pub mod jeffcott_trials;
pub mod live_acoustics;
pub mod live_bases;
pub mod live_bearing;
pub mod live_builder;
pub mod live_car;
pub mod live_continuum;
pub mod live_control;
pub mod live_disc_block;
pub mod live_double_pendulum;
pub mod live_duffing;
pub mod live_fatigue;
pub mod live_fluid;
pub mod live_forcing;
pub mod live_frame;
pub mod live_integration;
pub mod live_isolation;
pub mod live_machine;
pub mod live_mass;
pub mod live_measurement;
pub mod live_modal_test;
pub mod live_mounts;
pub mod live_oma;
pub mod live_pendulum;
pub mod live_random;
pub mod live_rigid_body;
pub mod live_rotor;
pub mod live_run;
pub mod live_self;
pub mod live_signals;
pub mod live_top;
pub mod live_train;
pub mod live_updating;
pub mod magnetic_bearing;
pub mod measurement;
pub mod memo;
pub mod modal;
pub mod modal_coupling;
pub mod modal_test_problems;
pub mod modal_test_trials;
pub mod modal_test_views;
pub mod model_updating;
pub mod mounts_problems;
pub mod mounts_trials;
pub mod mounts_views;
pub mod noise;
pub mod numeric;
pub mod ode;
pub mod oma;
pub mod oma_problems;
pub mod oma_trials;
pub mod oma_views;
pub mod oscillator;
pub mod pendulum;
pub mod pendulum_problems;
pub mod pendulum_trials;
pub mod pendulum_views;
pub mod periodic;
pub mod plain;
pub mod plot;
pub mod practice;
pub mod presets;
pub mod problems;
pub mod quarter_car;
pub mod quarter_car_problems;
pub mod quarter_car_trials;
pub mod quarter_car_views;
pub mod radiation;
pub mod random_problems;
pub mod random_vibration;
pub mod random_views;
pub mod recorder;
pub mod rigid_body;
pub mod rigid_body_problems;
pub mod rigid_body_trials;
pub mod rigid_body_views;
pub mod rigid_mounts;
pub mod rotation;
pub mod rotor;
pub mod rotor_balance;
pub mod rotor_builder;
pub mod rotor_builder_problems;
pub mod rotor_builder_sweep;
pub mod rotor_builder_trials;
pub mod rotor_fits;
pub mod rotor_measurements;
pub mod rotor_measurements_problems;
pub mod rotor_measurements_trials;
pub mod rotor_measurements_views;
pub mod rotor_modes;
pub mod rotor_simulator;
pub mod rotor_sweep;
pub mod rotor_swept_fit;
pub mod rotor_system;
pub mod rotor_waterfall;
pub mod sdof;
pub mod sdof_problems;
pub mod sdof_session;
pub mod self_excited;
pub mod self_problems;
pub mod self_trials;
pub mod self_views;
pub mod signals;
pub mod signals_problems;
pub mod signals_views;
pub mod sim_problems;
pub mod sim_trials;
pub mod sim_views;
pub mod simulator;
pub mod sliding_top;
pub mod sloshing;
pub mod stability;
pub mod stability_problems;
pub mod stability_session;
pub mod stability_trials;
pub mod state_modes;
pub mod state_space_problems;
pub mod state_space_trials;
pub mod state_space_views;
pub mod stepping;
pub mod substructure;
pub mod table;
pub mod text;
pub mod torsional;
pub mod torsional_problems;
pub mod torsional_run;
pub mod torsional_startup;
pub mod torsional_views;
pub mod transient;
pub mod updating_problems;
pub mod updating_trials;
pub mod updating_views;

/// A model's result: a shape mismatch, or a factorization that failed, is an error naming it.
pub type Result<T> = std::result::Result<T, String>;
pub mod live_planning;
pub mod live_ring;
pub mod live_shock;
pub mod planning_problems;
pub mod planning_trials;
pub mod planning_views;
pub mod seismic;
pub mod shock;
pub mod shock_problems;
pub mod shock_trials;
pub mod shock_views;
pub mod test_planning;
pub mod variability;
pub mod variability_problems;
pub mod variability_trials;
pub mod variability_views;
