//! The notes served by the running app (#915 phase 2): a way back from the browser into the app.
//!
//! `NotesServer::start` serves the notes folder on `http://127.0.0.1:<port>/<token>/` from a thread of its own, so
//! a goal's *Try it* and *Practice it* in the notes (`go?page=<attr>&trial=<n>` or `&problem=<key>`, which
//! `course/notes_export.py` writes) reach the app: the thread hands each one to the shell as a `Go` (`take`) and
//! wakes it (the `wake` it was given, which asks egui for a frame), and answers 204, so the browser stays on the
//! notes. Served over HTTP, the notes keep a link's `#section` (a `file://` URL may lose it on the way to the
//! browser, `notes_link`), and `notes.js` shows the goals' links only there.
//!
//! - Only this computer: the server listens on the loopback address alone, and every path starts with a random
//!   token (`new_token`), so another site the browser shows can't guess its way to `go` and move the app.
//! - Only the folder: a path is the folder's file or nothing (no `..`, no absolute path, no backslash), answered
//!   with its type by extension (`content_type`); anything else is 404.
//! - One request a connection (`Connection: close`), each read with a timeout, so a stalled client can't hold the
//!   server up for long.
//!
//! Working on it: the unit tests below check the parsing and the paths; `tests/shell.rs` serves a folder and
//! follows `go` into the shell.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

/// What a link in the notes asks of the app.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Go {
    /// Show page `attr` with its Things to try's trial `trial` (from 1, as the notes number them) set up.
    Trial { attr: String, trial: usize },
    /// Show page `attr` and its problem `key` in the Practice window.
    Problem { attr: String, key: String },
}

/// The notes folder served on the loopback address (see the module).
pub struct NotesServer {
    base: String,
    asks: Receiver<Go>,
}

impl NotesServer {
    /// Serve `folder` on a free port of 127.0.0.1, calling `wake` after each `Go` is handed over.
    pub fn start(folder: PathBuf, wake: impl Fn() + Send + 'static) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let token = new_token();
        let base = format!("http://{}/{token}/", listener.local_addr()?);
        let (send, asks) = mpsc::channel();
        std::thread::Builder::new().name("notes server".into()).spawn(move || {
            for stream in listener.incoming().flatten() {
                serve(stream, &folder, &token, &send, &wake);
            }
        })?;
        Ok(Self { base, asks })
    }

    /// The notes' address, ending in `/`: a page's is this and `<attr>.html`.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// What the notes asked since the last call, oldest first.
    pub fn take(&self) -> Vec<Go> {
        self.asks.try_iter().collect()
    }
}

/// 32 hex digits no other program can guess: two hashers seeded at random by the standard library.
fn new_token() -> String {
    let half = |salt: u64| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(salt);
        h.write_u32(std::process::id());
        h.finish()
    };
    format!("{:016x}{:016x}", half(1), half(2))
}

/// What a request's target asks: a file of the folder, a `Go`, or nothing (404).
#[derive(Debug, PartialEq, Eq)]
enum Target {
    File(PathBuf),
    Go(Go),
    Missing,
}

/// The target `/<token>/<path>?<query>` means, in `folder`.
fn target(raw: &str, folder: &Path, token: &str) -> Target {
    let Some(rest) = raw.strip_prefix('/').and_then(|r| r.strip_prefix(token)) else {
        return Target::Missing;
    };
    let Some(rest) = rest.strip_prefix('/') else {
        return Target::Missing;
    };
    let rest = rest.split('#').next().unwrap_or("");
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    if path == "go" {
        return go(query).map_or(Target::Missing, Target::Go);
    }
    let path = if path.is_empty() { "index.html" } else { path };
    let Some(path) = decoded(path) else {
        return Target::Missing;
    };
    let safe = path
        .split('/')
        .all(|part| !part.is_empty() && part != "." && part != ".." && !part.contains(['\\', ':']));
    if !safe {
        return Target::Missing;
    }
    let file = folder.join(path);
    if file.is_file() {
        Target::File(file)
    } else {
        Target::Missing
    }
}

/// A `go` link's query, `page=<attr>&trial=<n>` or `page=<attr>&problem=<key>`.
fn go(query: &str) -> Option<Go> {
    let (mut page, mut trial, mut problem) = (None, None, None);
    for (k, v) in url::form_urlencoded::parse(query.as_bytes()) {
        match k.as_ref() {
            "page" => page = Some(v.into_owned()),
            "trial" => trial = v.parse::<usize>().ok().filter(|&n| n >= 1),
            "problem" => problem = Some(v.into_owned()),
            _ => {}
        }
    }
    let attr = page.filter(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase() || c == '_'))?;
    match (trial, problem) {
        (Some(trial), None) => Some(Go::Trial { attr, trial }),
        (None, Some(key)) if !key.is_empty() => Some(Go::Problem { attr, key }),
        _ => None,
    }
}

/// `path` with its `%xx` escapes decoded, if it's UTF-8.
fn decoded(path: &str) -> Option<String> {
    percent_encoding::percent_decode_str(path)
        .decode_utf8()
        .ok()
        .map(|s| s.into_owned())
}

/// A file's type, by its extension.
fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "otf" => "font/otf",
        "ttf" => "font/ttf",
        "png" => "image/png",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Answers one connection: reads its request line (and the headers, unread), then the file, the `Go` or a 404.
fn serve(stream: TcpStream, folder: &Path, token: &str, send: &Sender<Go>, wake: &impl Fn()) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut reader = BufReader::new(&stream);
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    loop {
        let mut header = String::new();
        match reader.read_line(&mut header) {
            Ok(n) if n > 2 => {}
            _ => break,
        }
    }
    let mut parts = line.split_whitespace();
    let (method, raw) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let mut out = &stream;
    if method != "GET" && method != "HEAD" {
        let _ = out.write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }
    match target(raw, folder, token) {
        Target::File(path) => match std::fs::read(&path) {
            Ok(body) => {
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\n\
                     X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
                    content_type(&path),
                    body.len()
                );
                let _ = out.write_all(head.as_bytes());
                if method == "GET" {
                    let _ = out.write_all(&body);
                }
            }
            Err(_) => not_found(out),
        },
        Target::Go(go) => {
            if send.send(go).is_ok() {
                wake(); // handed over before the answer, so the app has it once the browser hears back
            }
            let _ = out.write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
        }
        Target::Missing => not_found(out),
    }
}

fn not_found(mut out: &TcpStream) {
    let body = b"Not in the notes.";
    let head = format!(
        "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = out.write_all(head.as_bytes());
    let _ = out.write_all(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vib-notes-server-unit-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("katex")).unwrap();
        std::fs::write(dir.join("index.html"), "contents").unwrap();
        std::fs::write(dir.join("sdof_page.html"), "notes").unwrap();
        std::fs::write(dir.join("katex/katex.min.css"), "css").unwrap();
        dir
    }

    #[test]
    fn a_file_needs_the_token_and_stays_in_the_folder() {
        let dir = folder();
        let t = "abc";
        assert_eq!(
            target("/abc/sdof_page.html?theme=dark", &dir, t),
            Target::File(dir.join("sdof_page.html"))
        );
        assert_eq!(target("/abc/", &dir, t), Target::File(dir.join("index.html")));
        assert_eq!(
            target("/abc/katex/katex.min.css", &dir, t),
            Target::File(dir.join("katex/katex.min.css"))
        );
        for bad in [
            "/sdof_page.html",
            "/abd/sdof_page.html",
            "/abcsdof_page.html",
            "/abc/../abc/sdof_page.html",
            "/abc/%2e%2e/x",
            "/abc/katex//katex.min.css",
            "/abc/..%5csdof_page.html",
            "/abc/C:/x",
            "/abc/missing.html",
        ] {
            assert_eq!(target(bad, &dir, t), Target::Missing, "{bad}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn go_names_a_page_and_a_trial_or_a_problem() {
        let dir = PathBuf::from("/nowhere");
        let trial = Go::Trial {
            attr: "sdof_page".into(),
            trial: 2,
        };
        assert_eq!(target("/t/go?page=sdof_page&trial=2", &dir, "t"), Target::Go(trial));
        let problem = Go::Problem {
            attr: "sdof_page".into(),
            key: "natural-frequency".into(),
        };
        assert_eq!(
            target("/t/go?page=sdof_page&problem=natural-frequency", &dir, "t"),
            Target::Go(problem)
        );
        for bad in [
            "/t/go?page=sdof_page",
            "/t/go?page=sdof_page&trial=0",
            "/t/go?page=../x&trial=1",
            "/x/go?page=a&trial=1",
        ] {
            assert_eq!(target(bad, &dir, "t"), Target::Missing, "{bad}");
        }
    }

    #[test]
    fn tokens_differ() {
        let (a, b) = (new_token(), new_token());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
    }
}
