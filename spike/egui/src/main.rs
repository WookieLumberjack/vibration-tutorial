//! The spike's egui page, natively. `SPIKE_BENCH=<seconds>` runs a scripted run and prints the frame timings
//! as JSON when it closes.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    use spike_egui::app::{Bench, SdofApp};
    use std::sync::{Arc, Mutex};
    /// The frame and CPU times, handed out of the app as it closes.
    type Shared = Arc<Mutex<Option<(Vec<f64>, Vec<f64>)>>>;

    let notes = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../notes/sdof_page.html");
    let notes = notes
        .canonicalize()
        .ok()
        .map(|p| format!("file://{}", p.display()));
    let bench = std::env::var("SPIKE_BENCH")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let out: Shared = Arc::default();
    let sink = out.clone();
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    struct Reporting(SdofApp, Shared);
    impl eframe::App for Reporting {
        fn ui(&mut self, ui: &mut eframe::egui::Ui, frame: &mut eframe::Frame) {
            self.0.ui(ui, frame);
        }
        fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
            if std::env::var("SPIKE_BENCH").is_ok() {
                eprintln!("edits at {:?}", self.0.edits());
            }
            let t = &self.0.timings;
            *self.1.lock().unwrap() = Some((t.all_frame_s.clone(), t.all_cpu_s.clone()));
        }
    }
    eframe::run_native(
        "Single oscillator (egui spike)",
        options,
        Box::new(move |cc| {
            spike_egui::app::install_fonts(&cc.egui_ctx);
            Ok(Box::new(Reporting(
                SdofApp::new(notes, bench.map(Bench::new)),
                sink,
            )))
        }),
    )?;
    if let (Some((frames, cpu)), Some(_)) = (out.lock().unwrap().take(), bench) {
        println!("{}", spike_egui::app::report(&frames, &cpu));
    }
    Ok(())
}

/// In the browser: the page on the canvas `#page`, the notes at `notes/sdof_page.html` (index.html shows them
/// beside it).
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast;
    eframe::WebLogger::init(log::LevelFilter::Warn).ok();
    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("page"))
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("index.html has a canvas #page");
        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| {
                    spike_egui::app::install_fonts(&cc.egui_ctx);
                    // `?bench=<seconds>` runs the timings' scripted run
                    let search = web_sys::window()
                        .and_then(|w| w.location().search().ok())
                        .unwrap_or_default();
                    let bench = search
                        .trim_start_matches('?')
                        .split('&')
                        .find_map(|kv| kv.strip_prefix("bench="))
                        .and_then(|v| v.parse::<f64>().ok())
                        .map(spike_egui::app::Bench::new);
                    Ok(Box::new(spike_egui::app::SdofApp::new(
                        Some("notes/sdof_page.html".into()),
                        bench,
                    )))
                }),
            )
            .await
            .expect("the page starts");
    });
}
