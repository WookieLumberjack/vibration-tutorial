//! The egui app, natively: `cargo run --release -p vib-app` (in `native/`). The notes open from the folder
//! `VIB_NOTES` names, or `notes/` beside the executable: `uv run python scripts/export_notes.py <folder>` writes
//! them.

use std::path::PathBuf;

use vib_app::{look, shell::Shell};

fn notes_folder() -> Option<PathBuf> {
    let folder = std::env::var_os("VIB_NOTES").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        Some(exe.parent()?.join("notes"))
    })?;
    folder.is_dir().then(|| folder.canonicalize().unwrap_or(folder))
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Vibration tutorial")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Vibration tutorial",
        options,
        Box::new(|cc| {
            look::install_fonts(&cc.egui_ctx);
            let open: vib_app::shell::Opener = Box::new(|url| {
                let _ = webbrowser::open(url);
            });
            Ok(Box::new(Shell::new(notes_folder(), open)))
        }),
    )
}
