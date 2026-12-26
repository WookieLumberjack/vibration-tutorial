//! Every page with motion has a scrub (`Page::scrub`): paused, its scrub sits at now, and a press or drag on its time
//! plot draws the body as it was then. A page left without one says why here (#689 item 16).

use vib_app::look;
use vib_app::page::{self, Page};
use vib_app::shell::Shell;

/// The pages with motion and no scrub, on purpose, each with its reason.
const NO_SCRUB: [(&str, &str); 4] = [
    (
        "frf_page",
        "its motion is H built up mode by mode: the plot is what moves, no body",
    ),
    (
        "random_page",
        "stationary noise: what it teaches is the statistics built over the run, not a moment",
    ),
    (
        "signals_page",
        "its time trace is already the record read, the spectra come from it",
    ),
    (
        "acoustics_page",
        "a panel in a steady sound field: no moment worth going back to",
    ),
];

#[test]
fn every_page_with_motion_scrubs_unless_named() {
    let h = egui_kittest::Harness::builder()
        .with_size([1280.0, 800.0])
        .build_eframe(|cc| {
            look::install_fonts(&cc.egui_ctx);
            Shell::new(None, Box::new(|_| {}))
        });
    let mut moving = 0;
    for info in h.state().order() {
        let mut made: Box<dyn Page> = page::make(info);
        if !made.has_motion() {
            continue;
        }
        moving += 1;
        let attr = info.attr.as_str();
        let excused = NO_SCRUB.iter().any(|(a, _)| *a == attr);
        made.set_running(true);
        made.step(0.3);
        assert_eq!(made.scrub(), None, "{attr}: running, no scrub");
        made.set_running(false);
        if excused {
            assert_eq!(made.scrub(), None, "{attr} scrubs now: take it off NO_SCRUB");
        } else {
            assert!(
                made.scrub().is_some(),
                "{attr}: paused after a run, its scrub should sit at now"
            );
        }
    }
    assert!(moving > NO_SCRUB.len(), "{moving} pages with motion");
}
