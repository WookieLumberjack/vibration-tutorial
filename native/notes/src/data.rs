//! What the export reads: the theory files, and from `native/data/` the course, the themes, each page's trials
//! and problems, `notes.json` (the parts the Python fills in, the symbols, the references) and the frozen figures.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;

/// Where the export reads from: the repo's `native/data/` and the Python package's theory, KaTeX, fonts and
/// `notes_static/`.
#[derive(Clone, Debug)]
pub struct Sources {
    pub data: PathBuf,
    pub package: PathBuf,
}

impl Sources {
    /// The checkout this crate is built in.
    pub fn repo() -> Self {
        let native = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("native/notes is in native/");
        Self::at(native.parent().expect("native/ is in the repo"))
    }

    pub fn at(root: &Path) -> Self {
        Self {
            data: root.join("native").join("data"),
            package: root.join("src").join("vib_tutorial"),
        }
    }

    pub fn theory(&self, name: &str) -> String {
        read(&self.package.join("theory").join(format!("{name}.html")))
    }

    pub fn figure(&self, name: &str) -> Option<String> {
        let path = self.data.join("figures").join(format!("{name}.svg"));
        path.is_file().then(|| read(&path).trim_end().to_string())
    }
}

/// A text file, its line endings `\n` whatever the checkout wrote (as Python reads text).
pub fn read(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    if text.contains('\r') {
        text.replace("\r\n", "\n")
    } else {
        text
    }
}

fn json<T: for<'de> Deserialize<'de>>(path: &Path) -> T {
    serde_json::from_str(&read(path)).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

#[derive(Clone, Debug, Deserialize)]
pub struct Symbol {
    pub key: String,
    pub symbol: String,
    pub meaning: String,
    pub units: String,
    pub page: String,
    #[serde(default)]
    pub anchor: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Reference {
    pub key: String,
    pub cite: String,
    pub entry: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NotesOf {
    pub file: String,
    pub trials: Option<String>,
    pub parts: Ordered<String>,
}

#[derive(Debug, Deserialize)]
struct NotesJson {
    pages: HashMap<String, NotesOf>,
    page_titles: HashMap<String, String>,
    symbols: Vec<Symbol>,
    references: Vec<Reference>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Page {
    pub attr: String,
    pub title: String,
    pub about: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Group {
    pub name: String,
    pub pages: Vec<Page>,
    /// What the group built, as the app's recap strip says it (#950 B8, C-4).
    #[serde(default)]
    pub recap: String,
}

#[derive(Debug, Deserialize)]
struct CourseJson {
    groups: Vec<Group>,
}

/// A Thing to try as the notes list it: its name and note, and its prediction's prompt when it has one.
#[derive(Clone, Debug)]
pub struct Trial {
    pub name: String,
    pub note: String,
    pub prompt: Option<String>,
}

/// A practice problem's names.
#[derive(Clone, Debug, Deserialize)]
pub struct Problem {
    pub key: String,
    pub title: String,
}

/// The app's keys and how a Mac writes them (`keys.json`).
#[derive(Clone, Debug, Deserialize)]
pub struct Key {
    pub keys: String,
    pub what: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MacKey {
    pub pc: String,
    pub mac: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Keys {
    pub keys: Vec<Key>,
    pub mac: Vec<MacKey>,
}

#[derive(Debug, Deserialize)]
struct PageJson {
    #[serde(default)]
    trials: Vec<Value>,
    #[serde(default)]
    problems: Vec<Problem>,
}

/// A JSON object's entries in the order the file writes them.
#[derive(Clone, Debug, Default)]
pub struct Ordered<T>(pub Vec<(String, T)>);

impl<T> Ordered<T> {
    pub fn get(&self, key: &str) -> Option<&T> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Ordered<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entries<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Entries<T> {
            type Value = Ordered<T>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, T>()? {
                    out.push((k, v));
                }
                Ok(Ordered(out))
            }
        }
        d.deserialize_map(Entries(std::marker::PhantomData))
    }
}

/// A theme's field: a mapping keeps its order (`energy`'s roles), anything else is as it reads.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Field {
    Map(Ordered<Value>),
    Other(Value),
}

impl Field {
    pub fn value(&self) -> Option<&Value> {
        match self {
            Field::Other(v) => Some(v),
            Field::Map(_) => None,
        }
    }
}

pub type Theme = Ordered<Field>;

/// Each theme's fields in their order (`themes.json`).
#[derive(Debug, Deserialize)]
struct ThemesJson {
    themes: Vec<Theme>,
}

/// Everything the export reads but the theory files.
#[derive(Debug)]
pub struct Course {
    pub sources: Sources,
    pub groups: Vec<Group>,
    pub notes: HashMap<String, NotesOf>,
    pub page_titles: HashMap<String, String>,
    pub symbols: Vec<Symbol>,
    pub by_key: HashMap<String, Symbol>,
    pub references: HashMap<String, Reference>,
    pub themes: Vec<Theme>,
    pub keys: Keys,
    pub trials: HashMap<String, Vec<Trial>>,
    pub problems: HashMap<String, Vec<Problem>>,
}

impl Course {
    pub fn load(sources: Sources) -> Self {
        let course: CourseJson = json(&sources.data.join("course.json"));
        let notes: NotesJson = json(&sources.data.join("notes.json"));
        let themes: ThemesJson = json(&sources.data.join("themes.json"));
        let keys: Keys = json(&sources.data.join("keys.json"));
        let mut trials = HashMap::new();
        let mut problems = HashMap::new();
        for page in course.groups.iter().flat_map(|g| &g.pages) {
            let path = sources.data.join(format!("{}.json", page.attr));
            if !path.is_file() {
                continue;
            }
            let data: PageJson = json(&path);
            trials.insert(page.attr.clone(), data.trials.iter().map(trial).collect());
            problems.insert(page.attr.clone(), data.problems);
        }
        let by_key = notes.symbols.iter().map(|s| (s.key.clone(), s.clone())).collect();
        let references = notes.references.into_iter().map(|r| (r.key.clone(), r)).collect();
        Self {
            sources,
            groups: course.groups,
            notes: notes.pages,
            page_titles: notes.page_titles,
            symbols: notes.symbols,
            by_key,
            references,
            themes: themes.themes,
            keys,
            trials,
            problems,
        }
    }

    /// Every page's attribute, in the course's order.
    pub fn order(&self) -> Vec<&str> {
        self.groups
            .iter()
            .flat_map(|g| g.pages.iter().map(|p| p.attr.as_str()))
            .collect()
    }

    /// A page's title as the course writes it (a doubled "&" is Qt's escape for one).
    pub fn title(&self, attr: &str) -> &str {
        self.groups
            .iter()
            .flat_map(|g| &g.pages)
            .find(|p| p.attr == attr)
            .map(|p| p.title.as_str())
            .unwrap_or_else(|| panic!("no page {attr} in the course"))
    }

    /// A page's title as the reader sees it.
    pub fn page_title(&self, attr: &str) -> String {
        self.title(attr).replace("&&", "&")
    }
}

fn trial(v: &Value) -> Trial {
    let text = |key: &str| v.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    let prompt = v
        .get("predict")
        .and_then(|p| p.get("prompt"))
        .and_then(Value::as_str)
        .map(str::to_string);
    Trial {
        name: text("name"),
        note: text("note"),
        prompt,
    }
}
