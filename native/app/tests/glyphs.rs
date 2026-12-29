//! Every text the course ships to the app has its glyphs (#950 U3-7, after Vibro-acoustics' σ tip drew "⟨v²⟩" as
//! boxes): each page's trials and tips (`native/data/<page>.json`), the course list and the keys, drawn with the
//! app's fonts, on which kittest fails at a glyph no font has. Some pages' own tests do this for theirs; this is every
//! page's.

use egui_kittest::Harness;
use vib_app::look;

/// Every string in `v`.
fn strings(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::String(s) => out.push(s.clone()),
        serde_json::Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| strings(x, out)),
        _ => {}
    }
}

#[test]
fn every_text_the_course_ships_has_its_glyphs() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data");
    let mut texts = Vec::new();
    let mut pages = 0;
    for entry in std::fs::read_dir(&dir).expect("native/data") {
        let path = entry.unwrap().path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let data: serde_json::Value = match serde_json::from_str(&text) {
            Ok(d) => d,
            Err(_) => continue,
        };
        if name.ends_with("_page.json") {
            pages += 1;
            strings(&data["trials"], &mut texts);
            strings(&data["tips"], &mut texts);
        } else if name == "course.json" || name == "keys.json" {
            strings(&data, &mut texts);
        }
    }
    assert!(pages >= 39, "only {pages} pages' data");
    assert!(texts.len() > 3000, "only {} texts", texts.len());
    let mut h = Harness::builder().with_size([400.0, 20000.0]).build_ui(move |ui| {
        look::install_fonts(ui.ctx());
        draw_all(ui, &texts);
    });
    h.run();
}

/// The texts as the app draws them: the course's rich text, which reads its markup.
fn draw_all(ui: &mut eframe::egui::Ui, texts: &[String]) {
    eframe::egui::ScrollArea::vertical().show(ui, |ui| {
        for t in texts {
            vib_app::rich::label(ui, t, false);
        }
    });
}
