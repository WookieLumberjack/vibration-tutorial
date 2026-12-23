//! What the models cost a WebAssembly build: CI builds this for wasm32-unknown-unknown (release) and holds the
//! `.wasm` to a size budget (`.github/workflows/tests.yml`). It calls the eigensolver, the largest part, and runs
//! the live mass against friction and then with a Zener arm, so the build keeps the simulator, both kinds of
//! steps and the arm; and a session sweeping, so it keeps the recorder, the phasor fit and the text.

use faer::{Mat, Scale};
use vib_models::damping_models::Matched;
use vib_models::live_mass::{Drive, LiveMass, Params};
use vib_models::rotor::RotatingFrame;
use vib_models::sdof::SdofTrial;
use vib_models::sdof_session::SdofSession;
use vib_models::stepping::Stepper;

fn main() {
    let n = 8;
    let m = Mat::<f64>::identity(n, n);
    let k = Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0e5
        } else if i.abs_diff(j) == 1 {
            -1.0e5
        } else {
            0.0
        }
    });
    let c = Scale(20.0) * Mat::<f64>::identity(n, n);
    let j = Mat::from_fn(n, n, |i, j| match (i < n / 2, j < n / 2) {
        (false, true) if i - n / 2 == j => 1.0,
        (true, false) if j - n / 2 == i => -1.0,
        _ => 0.0,
    });
    let zero = Mat::<f64>::zeros(n, n);
    let r = RotatingFrame::new(m, c, k, zero.clone(), zero, j).expect("square");
    let onset = r.onset(std::hint::black_box(300.0), 61).expect("solved");
    let growth = r.growth_rate(std::hint::black_box(100.0)).expect("solved");
    let params = Params {
        friction: std::hint::black_box(1.5),
        ..Params::default()
    };
    let mut live = LiveMass::new(params, Drive::default(), 1000).expect("a valid mass");
    live.hold(0.03);
    live.let_go();
    let samples = live.advance(std::hint::black_box(0.5));
    let (k0, k1, tau) = Matched::default().zener().expect("matched");
    live.set_params(Params {
        stiffness: k0,
        damping: 0.0,
        arm_stiffness: std::hint::black_box(k1),
        arm_damping: k1 * tau,
        ..Params::default()
    })
    .expect("a valid arm");
    let more = live.advance(std::hint::black_box(0.5));
    let swept = SdofTrial {
        drive: true,
        sweep: std::hint::black_box(true),
        ..SdofTrial::default()
    };
    let mut session = SdofSession::new().expect("a session");
    session.setup(&swept).expect("set up");
    session.start_sweep(&swept).expect("a sweep");
    for _ in 0..std::hint::black_box(120) {
        session.advance(1.0 / 60.0);
        session.measure(&swept.key());
    }
    let clock = session.scrub(0.5, true).clock;
    std::hint::black_box((growth, onset, samples, more, live.x(), clock));
}
