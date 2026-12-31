//! What the shell shares with the Python app, read from `native/data/` (`course/native_data.py` writes it, and
//! `tests/test_native_data.py` keeps it current): the course's pages in order and its paths, the themes and the
//! keys. The files are built into the binary.

use serde::Deserialize;
use serde_json::{Map, Value};

const COURSE: &str = include_str!("../../data/course.json");
const THEMES: &str = include_str!("../../data/themes.json");
const KEYS: &str = include_str!("../../data/keys.json");

#[derive(Clone, Debug, Deserialize)]
pub struct PageInfo {
    /// The page's attribute in the Python app (`sdof_page`): its notes are `<attr>.html`.
    pub attr: String,
    pub title: String,
    pub about: String,
    /// The earlier pages it builds on (`links.builds_on`), by attribute.
    #[serde(default)]
    pub builds_on: Vec<String>,
    /// Its goals, *On this page you'll* (`links.goals_of`).
    #[serde(default)]
    pub goals: Vec<Goal>,
}

/// One of a page's goals: a trial to try and a problem to solve.
#[derive(Clone, Debug, Deserialize)]
pub struct Goal {
    /// The trial's number in the page's Things to try, from 1.
    pub trial: usize,
    /// The practice problem's key.
    pub problem: String,
    /// What the reader will do, rich text ("set a mount's natural frequency …;").
    pub text: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Group {
    pub name: String,
    /// What the group built, rich text: shown once every page in it is done (`links.GROUP_RECAPS`).
    pub recap: String,
    pub pages: Vec<PageInfo>,
}

/// A shorter path through the course (`links.PATHS`): every page its pages build on, in the course's order.
#[derive(Clone, Debug, Deserialize)]
pub struct CoursePath {
    pub name: String,
    /// What it covers, plain text ("one mass, isolation, …").
    pub about: String,
    /// Its pages, by attribute.
    pub pages: Vec<String>,
}

#[derive(Deserialize)]
struct CourseFile {
    groups: Vec<Group>,
    paths: Vec<CoursePath>,
}

/// The course's groups, their pages in order (`links.COURSE`).
pub fn course() -> Vec<Group> {
    let mut groups = serde_json::from_str::<CourseFile>(COURSE)
        .expect("native/data/course.json is the export's")
        .groups;
    // the titles are Qt's, an ampersand doubled so it isn't taken for a mnemonic: "Signals && spectra"
    for p in groups.iter_mut().flat_map(|g| g.pages.iter_mut()) {
        p.title = p.title.replace("&&", "&");
    }
    // PROTOTYPE (branch sim-proto): the proposed Simulation page listed right after the current one
    for g in groups.iter_mut() {
        if let Some(i) = g.pages.iter().position(|p| p.attr == "sim_page") {
            let mut proto = g.pages[i].clone();
            proto.attr = "sim_proto_page".into();
            proto.title = "Simulation (proposed)".into();
            proto.goals.clear();
            g.pages.insert(i + 1, proto);
        }
    }
    groups
}

/// The course's shorter paths (`links.PATHS`), as *Start here* in the first page's notes lists them (#950 C3-7).
pub fn paths() -> Vec<CoursePath> {
    serde_json::from_str::<CourseFile>(COURSE)
        .expect("native/data/course.json is the export's")
        .paths
}

/// A theme as `style.Theme` holds it: its fields by name (`null` where Light keeps the platform's widget colors).
#[derive(Clone, Debug)]
pub struct ThemeData {
    pub name: String,
    pub dark: bool,
    fields: Map<String, Value>,
}

impl ThemeData {
    /// A color by its role's name, as a view model gives it and `style.role` resolves it: "force", "mass.0" (a
    /// palette's entry), "energy.kinetic" (a mapping's). None for a role the theme leaves to the platform.
    pub fn role(&self, name: &str) -> Option<&str> {
        let (field, part) = name.split_once('.').map_or((name, None), |(f, p)| (f, Some(p)));
        let value = self.fields.get(field)?;
        let value = match part {
            None => value,
            Some(p) => match value {
                Value::Array(a) => a.get(p.parse::<usize>().ok()?)?,
                Value::Object(o) => o.get(p)?,
                _ => return None,
            },
        };
        value.as_str()
    }

    /// A number field (`line_scale`, `marker_scale`).
    pub fn number(&self, name: &str) -> Option<f64> {
        self.fields.get(name)?.as_f64()
    }

    /// A color field written as its red, green, blue and alpha (`band_shade`, a band's fill).
    pub fn rgba(&self, name: &str) -> Option<[u8; 4]> {
        let a = self.fields.get(name)?.as_array()?;
        let byte = |i: usize| a.get(i)?.as_u64().and_then(|v| u8::try_from(v).ok());
        Some([byte(0)?, byte(1)?, byte(2)?, byte(3)?])
    }
}

#[derive(Deserialize)]
struct ThemesFile {
    themes: Vec<Map<String, Value>>,
}

/// Every theme, Light first (`style.THEMES`).
pub fn themes() -> Vec<ThemeData> {
    serde_json::from_str::<ThemesFile>(THEMES)
        .expect("native/data/themes.json is the export's")
        .themes
        .into_iter()
        .map(|fields| ThemeData {
            name: fields["name"].as_str().expect("a theme has a name").to_owned(),
            dark: fields["dark"].as_bool().expect("a theme says if it's dark"),
            fields,
        })
        .collect()
}

#[derive(Clone, Debug, Deserialize)]
pub struct Key {
    pub keys: String,
    pub what: String,
}

#[derive(Clone, Debug, Deserialize)]
struct MacKey {
    pc: String,
    mac: String,
}

#[derive(Deserialize)]
struct KeysFile {
    keys: Vec<Key>,
    mac: Vec<MacKey>,
}

/// The app's keys (`links.KEYS`), written as macOS writes them when `mac` (`links.key_text`).
pub fn keys(mac: bool) -> Vec<Key> {
    let file: KeysFile = serde_json::from_str(KEYS).expect("native/data/keys.json is the export's");
    let mut keys = file.keys;
    if mac {
        for k in &mut keys {
            for m in file.mac.iter().rev() {
                k.keys = k.keys.replace(&m.pc, &m.mac);
            }
        }
    }
    keys
}

/// A page's trial read from its export (`vib_models::plain`): the state's defaults where the export leaves a field
/// out, and an error on a key the state doesn't know (#950 R3-4). Its prediction (`predict`) is `trials::Ask`'s,
/// set aside. A trial that doesn't read is the export and the port disagreeing: it panics, which every page's tests
/// catch.
pub fn trial<T: serde::de::DeserializeOwned>(v: &Value) -> T {
    read_without(v, &["predict"])
}

/// A trial read as `trial` reads it, into a state that holds neither its name nor its note (the page keeps them
/// beside it).
pub fn trial_state<T: serde::de::DeserializeOwned>(v: &Value) -> T {
    read_without(v, &["predict", "name", "note"])
}

fn read_without<T: serde::de::DeserializeOwned>(v: &Value, beside: &[&str]) -> T {
    let mut state = v.clone();
    if let Some(fields) = state.as_object_mut() {
        for k in beside {
            fields.remove(*k);
        }
    }
    T::deserialize(&state).unwrap_or_else(|e| {
        let name = v["name"].as_str().unwrap_or("?");
        panic!("the trial {name:?} doesn't read as {}: {e}", std::any::type_name::<T>())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_trial_reads_its_keyword_named_fields_and_refuses_a_key_it_doesnt_know() {
        // #950 R3-4: "static" and "fn" (Rust keywords, `static_mu` and `fn_` in Rust) were ignored quietly.
        let belt: vib_models::self_trials::SelfState = trial(&json!({"name": "a", "static": 0.7, "predict": null}));
        assert_eq!(belt.static_mu, 0.7);
        let mode: vib_models::rotor_measurements_trials::MeasureState = trial(&json!({"fn": 1234.0}));
        assert_eq!(mode.fn_, 1234.0);
        let typo = std::panic::catch_unwind(|| {
            trial::<vib_models::self_trials::SelfState>(&json!({"name": "a", "statik": 0.7}))
        });
        assert!(typo.is_err(), "an unknown key is the export and the port disagreeing");
        let signals: vib_models::signals_views::SignalsState =
            trial_state(&json!({"name": "a", "note": "b", "predict": null, "mass": 2.0}));
        assert_eq!(signals.mass, 2.0, "a state without a name or note reads beside them");
    }
}
