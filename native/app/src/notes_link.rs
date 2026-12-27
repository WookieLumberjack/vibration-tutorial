//! Links into the notes (#915): a page's notes file as a `file://` URL, and opening one at its section.
//!
//! - `file_url` builds the URL with `url::Url::from_file_path`, so a path with a space or an accent is
//!   percent-encoded and a Windows path is `file:///C:/…`; `dunce::simplified` first drops the `\\?\` a
//!   canonicalized Windows path starts with (`main.rs` canonicalizes the folder with `dunce` too).
//! - `with_theme` adds `?theme=<the app's theme>`, so the notes open in the theme the app shows (#915).
//! - Some ways of handing a browser a `file://` URL drop its `#section` (or `?query`) on the way, landing the
//!   reader at the top of the page. So `open` hands the browser no fragment at all: a URL with one goes through a
//!   small page written to the temp folder (`redirect_page`), which moves to the URL itself, fragment and all.
//!
//! Working on it: the unit tests below check the URLs and the redirect; `tests/shell.rs` and `tests/practice.rs`
//! check what Notes and the Practice hint open.

use std::path::Path;

/// The `file://` URL of `path`, at `anchor` when it isn't empty; None if `path` isn't absolute.
pub fn file_url(path: &Path, anchor: &str) -> Option<String> {
    let mut url = url::Url::from_file_path(dunce::simplified(path)).ok()?;
    if !anchor.is_empty() {
        url.set_fragment(Some(anchor));
    }
    Some(url.into())
}

/// `url` asking the notes to show `theme` (the app's, by name): `?theme=<slug>`, "Light" as light, which the notes'
/// `notes.js` reads (`course/notes_export.py`). The fragment stays.
pub fn with_theme(url: &str, theme: &str) -> String {
    let Ok(mut parsed) = url::Url::parse(url) else {
        return url.to_owned();
    };
    let slug = theme.to_lowercase().replace(' ', "-");
    parsed.query_pairs_mut().clear().append_pair("theme", &slug);
    parsed.into()
}

/// A page that moves straight to `url` (a meta refresh, and a script for a browser that blocks it), with a link
/// to follow by hand if neither runs.
pub fn redirect_page(url: &str) -> String {
    let attr = url.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;");
    let js = serde_json::to_string(url).expect("a string serializes");
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta http-equiv=\"refresh\" content=\"0; url={attr}\">\n<title>Opening the notes</title>\n\
         <script>location.replace({js});</script>\n</head>\n\
         <body><p><a href=\"{attr}\">Open the notes</a></p></body>\n</html>\n"
    )
}

/// Opens `url` in the browser: straight, or through `redirect_page` in the temp folder if it's a file's with a
/// fragment or a query a browser might drop (the served notes', `notes_server`, keep theirs).
pub fn open(url: &str) {
    let target = if url.starts_with("file:") && url.contains(['#', '?']) {
        let page = std::env::temp_dir().join("vib-tutorial-notes.html");
        match std::fs::write(&page, redirect_page(url)) {
            Ok(()) => file_url(&page, "").unwrap_or_else(|| url.to_owned()),
            Err(_) => url.to_owned(),
        }
    } else {
        url.to_owned()
    };
    let _ = webbrowser::open(&target);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_path_is_percent_encoded_and_keeps_its_anchor() {
        let url = file_url(Path::new("/home/a reader/notes é/sdof_page.html"), "free-vibration").unwrap();
        assert_eq!(
            url,
            "file:///home/a%20reader/notes%20%C3%A9/sdof_page.html#free-vibration"
        );
        assert_eq!(file_url(Path::new("/n/p.html"), ""), Some("file:///n/p.html".into()));
        assert_eq!(file_url(Path::new("relative.html"), ""), None);
    }

    #[cfg(windows)]
    #[test]
    fn a_verbatim_windows_path_loses_its_prefix() {
        let url = file_url(Path::new(r"\\?\C:\Program Files\vib\notes\sdof_page.html"), "a").unwrap();
        assert_eq!(url, "file:///C:/Program%20Files/vib/notes/sdof_page.html#a");
    }

    #[test]
    fn the_theme_rides_as_a_query_before_the_fragment() {
        let url = with_theme("file:///n/p.html#free-vibration", "Solarized");
        assert_eq!(url, "file:///n/p.html?theme=solarized#free-vibration");
        assert_eq!(with_theme("file:///n/p.html", "Light"), "file:///n/p.html?theme=light");
    }

    #[test]
    fn the_redirect_goes_to_the_url_with_its_fragment() {
        let url = "file:///n/p.html?theme=Dark&x=1#free-vibration";
        let page = redirect_page(url);
        assert!(page.contains("url=file:///n/p.html?theme=Dark&amp;x=1#free-vibration\""));
        assert!(page.contains("location.replace(\"file:///n/p.html?theme=Dark&x=1#free-vibration\")"));
        assert!(page.contains("<a href=\"file:///n/p.html?theme=Dark&amp;x=1#free-vibration\">"));
    }
}
