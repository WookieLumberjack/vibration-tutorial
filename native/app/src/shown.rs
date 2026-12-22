//! The texts the app paints rather than lays out as widgets (plots' axis labels and their series' names, the body's and
//! the free-body diagram's labels), which AccessKit can't read: kept while the parity check is on
//! (`examples/parity.rs`), to compare with the Python page's (`scripts/parity.py`). Off, `record` does nothing.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TEXTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Keep `text` (what it is, as "axis", "series" or "label"), if the check is on.
pub fn record(kind: &str, text: &str) {
    if ON.load(Ordering::Relaxed) && !text.is_empty() {
        TEXTS.with(|t| t.borrow_mut().push(format!("{kind}: {text}")));
    }
}

/// Start keeping texts, from none.
pub fn start() {
    TEXTS.with(|t| t.borrow_mut().clear());
    ON.store(true, Ordering::Relaxed);
}

/// The texts kept since `start`; keeping stops.
pub fn take() -> Vec<String> {
    ON.store(false, Ordering::Relaxed);
    TEXTS.with(|t| std::mem::take(&mut *t.borrow_mut()))
}
