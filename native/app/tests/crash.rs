//! The report a panic leaves (#950 A3-10): `crash::report`'s text, and where it goes.

use vib_app::crash;

#[test]
fn a_crash_report_names_the_version_the_place_and_the_backtrace() {
    let text = crash::report("main", "index out of bounds", Some("app/src/page.rs:12:5"), "0: main");
    assert!(
        text.starts_with(&format!("Vibration tutorial {}", env!("CARGO_PKG_VERSION"))),
        "{text}"
    );
    assert!(
        text.contains("Thread 'main' panicked at app/src/page.rs:12:5:\nindex out of bounds"),
        "{text}"
    );
    assert!(text.contains("Backtrace:\n0: main"), "{text}");
    let nowhere = crash::report("worker", "stopped", None, "");
    assert!(nowhere.contains("Thread 'worker' panicked:\nstopped"), "{nowhere}");
}

#[test]
fn the_report_goes_beside_the_settings() {
    let path = crash::path();
    assert_eq!(path.file_name().and_then(|n| n.to_str()), Some(crash::FILE));
    if let Some(settings) = vib_app::settings::default_path() {
        assert_eq!(path.parent(), settings.parent());
    }
}
