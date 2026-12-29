//! What the app leaves when it fails (#950 A3-10): a release build on Windows has no console, so a panic or a window
//! that can't open would close it without a word. `install` sets a panic hook that, after the usual message on
//! stderr, writes a report, `crash.txt` beside the reader's settings (`settings::default_path`): the version, the
//! message, where, and a backtrace. A panic on the main thread ends the app, so it also says so in a dialog, on
//! Windows, naming the report; one on a worker's thread (`jobs`) ends only that job, so it leaves the report alone.
//! `tell` is the same dialog for an error `main` returns (the window not opening).
//!
//! *Working on it:* the report's text is `report`, a pure function, which `tests/crash.rs` checks; the hook and the
//! dialog can't run in a test. Elsewhere than Windows the dialog is stderr alone: a macOS or Linux build has its
//! terminal, or the report.

use std::path::PathBuf;

/// The report's file name, beside the settings.
pub const FILE: &str = "crash.txt";

/// Where the report goes: beside the settings, or the system's temporary folder.
pub fn path() -> PathBuf {
    crate::settings::default_path()
        .and_then(|p| p.parent().map(|d| d.join(FILE)))
        .unwrap_or_else(|| std::env::temp_dir().join(FILE))
}

/// The report: the version, the thread, the message and where it was raised, then the backtrace.
pub fn report(thread: &str, message: &str, location: Option<&str>, backtrace: &str) -> String {
    let at = location.map(|l| format!(" at {l}")).unwrap_or_default();
    format!(
        "Vibration tutorial {} ({}, {})\nThread '{thread}' panicked{at}:\n{message}\n\nBacktrace:\n{backtrace}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

/// The panic's message, whether it was raised with a `&str` or a formatted `String`.
fn message(info: &std::panic::PanicHookInfo<'_>) -> String {
    let payload = info.payload();
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(no message)".into())
}

/// The panic hook: the usual message first, then the report, then (the main thread's) the dialog.
pub fn install() {
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        usual(info);
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed").to_string();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let backtrace = std::backtrace::Backtrace::force_capture().to_string();
        let text = report(&name, &message(info), location.as_deref(), &backtrace);
        let file = path();
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let written = std::fs::write(&file, text).is_ok();
        if name == "main" {
            let whereto = if written {
                format!("A report is in {}.", file.display())
            } else {
                "No report could be written.".into()
            };
            tell(&format!(
                "The Vibration tutorial stopped on an error:\n\n{}\n\n{whereto}",
                message(info)
            ));
        }
    }));
}

/// `text` in an error dialog on Windows; on stderr elsewhere, where there's a terminal to read it.
pub fn tell(text: &str) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBoxW(owner: *mut core::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
        }
        const MB_ICONERROR: u32 = 0x10;
        let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let (body, caption) = (wide(text), wide("Vibration tutorial"));
        // SAFETY: both are NUL-terminated UTF-16 that outlive the call, and the dialog has no owner window.
        unsafe {
            MessageBoxW(std::ptr::null_mut(), body.as_ptr(), caption.as_ptr(), MB_ICONERROR);
        }
    }
    #[cfg(not(windows))]
    eprintln!("vib-tutorial-egui: {text}");
}
