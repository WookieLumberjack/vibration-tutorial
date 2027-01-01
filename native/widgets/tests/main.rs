//! The widgets' numbers, run natively (`cargo test -p vib-widgets`).

#[test]
fn the_version_is_the_workspace_s() {
    assert_eq!(vib_widgets::version(), env!("CARGO_PKG_VERSION"));
}
