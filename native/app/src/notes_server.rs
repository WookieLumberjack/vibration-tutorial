//! The notes served by the running app (#915 phase 2, #950 B3): a way back from the browser into the app.
//!
//! `NotesServer::start` serves the notes folder on `http://127.0.0.1:<port>/<token>/` from a thread of its own, so
//! a goal's *Try it* and *Practice it* in the notes (`go?page=<attr>&trial=<n>` or `&problem=<key>`, which
//! `vib-notes` writes) reach the app: the thread hands each one to the shell as a `Go` (`take`) and
//! wakes it (the `wake` it was given, which asks egui for a frame), and answers 204, so the browser stays on the
//! notes; `notes.js` asks it with `fetch` and says what happened beside the link ("Opened in the app", or "Start
//! the app" if nothing answers). Served over HTTP, the notes keep a link's `#section` (a `file://` URL may lose it
//! on the way to the browser, `notes_link`), and `notes.js` shows the goals' links only there.
//!
//! - The same address every run (N-6): the port `PORT` if it's free (another program, or a second copy of the app,
//!   has it: any free port), and the token kept in the settings' folder (`kept_token`), so a bookmark or a tab the
//!   browser restores still reaches the notes once the app runs again.
//! - Only this computer: the server listens on the loopback address alone, a request must name it as its `Host`
//!   (no other name resolved to it), and every path starts with the token, so another site the browser shows can't
//!   guess its way to `go` and move the app. No response sends a `Referer` on (`Referrer-Policy`), so the token
//!   never leaves with a link to a book's site.
//! - Only the folder: a path is the folder's file or nothing (no `..`, no absolute path, no backslash), answered
//!   with its type by extension (`content_type`); anything else is 404, a page saying where the notes are.
//! - `go` acts on a GET alone: a HEAD (a link previewed) moves nothing. It answers 204 only for a page, trial and
//!   problem this app has (`known`), else 404, which `notes.js` reports as a link the app didn't know (#950 N3-5: a
//!   bookmark or a tab kept from older notes said "Opened in the app" while nothing opened).
//! - A thread a connection, `LIMIT` at once, so a browser's idle spare connection doesn't hold up the page's files
//!   (P-4); one request a connection (`Connection: close`), read within `DEADLINE` in all, its headers at most
//!   `MAX_HEAD` bytes.
//! - Each file an `ETag` (its size and time), so a page's fonts and KaTeX come from the browser's cache once it has
//!   asked (`Cache-Control: no-cache`, answered 304 Not Modified).
//!
//! Working on it: the unit tests below check the parsing, the paths and the answers; `tests/shell.rs` serves a
//! folder and follows `go` into the shell.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

/// The port the notes are served on when it's free: one no common program claims.
pub const PORT: u16 = 47_815;
/// The connections served at once; one more is answered 503.
const LIMIT: usize = 32;
/// How long a client has to send its whole request.
const DEADLINE: Duration = Duration::from_secs(2);
/// The most a request's line and headers may hold.
const MAX_HEAD: usize = 16 * 1024;
/// The file in the settings' folder that keeps the token.
const TOKEN_FILE: &str = "notes-token";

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

/// What every connection's thread shares.
struct Shared<W> {
    folder: PathBuf,
    token: String,
    port: u16,
    send: Sender<Go>,
    wake: W,
}

impl NotesServer {
    /// Serve `folder` on 127.0.0.1's port `port` if it's free (0, or taken: any free port), its paths under `token`,
    /// calling `wake` after each `Go` is handed over.
    pub fn start(
        folder: PathBuf,
        token: String,
        port: u16,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port)).or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
        let port = listener.local_addr()?.port();
        let base = format!("http://127.0.0.1:{port}/{token}/");
        let (send, asks) = mpsc::channel();
        let shared = Arc::new(Shared {
            folder,
            token,
            port,
            send,
            wake,
        });
        let busy = Arc::new(AtomicUsize::new(0));
        std::thread::Builder::new().name("notes server".into()).spawn(move || {
            for stream in listener.incoming().flatten() {
                if busy.fetch_add(1, Ordering::SeqCst) >= LIMIT {
                    busy.fetch_sub(1, Ordering::SeqCst);
                    let _ = (&stream).write_all(&reply("503 Service Unavailable", &[], b"", true));
                    continue;
                }
                let (shared, done) = (shared.clone(), busy.clone());
                let spawned = std::thread::Builder::new().name("notes request".into()).spawn(move || {
                    serve(stream, &shared);
                    done.fetch_sub(1, Ordering::SeqCst);
                });
                if spawned.is_err() {
                    busy.fetch_sub(1, Ordering::SeqCst);
                }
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

/// The token kept in `folder` (the settings'), made and kept there the first time; a new one each run with no
/// folder (the tests', which keep nothing) or none that can be written.
pub fn kept_token(folder: Option<&Path>) -> String {
    let Some(folder) = folder else {
        return new_token();
    };
    let file = folder.join(TOKEN_FILE);
    if let Ok(kept) = std::fs::read_to_string(&file) {
        let kept = kept.trim();
        if kept.len() == 32 && kept.chars().all(|c| c.is_ascii_hexdigit()) {
            return kept.to_string();
        }
    }
    let token = new_token();
    let _ = std::fs::create_dir_all(folder).and_then(|()| std::fs::write(&file, &token));
    token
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

/// Whether this app has what `go` names: the page built, its trial (counted from 1) or its problem.
fn known(go: &Go) -> bool {
    use std::collections::{HashMap, HashSet};
    use std::sync::OnceLock;
    // each page's trials and problem keys, read from its export the first time a link asks
    static HAS: OnceLock<HashMap<&'static str, (usize, HashSet<String>)>> = OnceLock::new();
    let has = HAS.get_or_init(|| {
        crate::page::PAGES
            .iter()
            .map(|p| {
                let data: serde_json::Value = serde_json::from_str(p.data).unwrap_or_default();
                let trials = data["trials"].as_array().map_or(0, Vec::len);
                let keys = data["problems"]
                    .as_array()
                    .map(|l| l.iter().filter_map(|q| q["key"].as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                (p.attr, (trials, keys))
            })
            .collect()
    });
    match go {
        Go::Trial { attr, trial } => has.get(attr.as_str()).is_some_and(|(n, _)| trial <= n),
        Go::Problem { attr, key } => has.get(attr.as_str()).is_some_and(|(_, keys)| keys.contains(key)),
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
        "wasm" => "application/wasm", // the notes' widgets (`vib-widgets`)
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

/// A request as far as the server reads it.
#[derive(Debug, Default, PartialEq, Eq)]
struct Request {
    method: String,
    target: String,
    host: String,
    if_none_match: Option<String>,
}

/// The request on `stream`, read within `DEADLINE` and `MAX_HEAD` bytes; `None` if it isn't, in time.
fn read_request(stream: &TcpStream) -> Option<Request> {
    let until = Instant::now() + DEADLINE;
    let mut reader = BufReader::new(stream);
    let mut lines: Vec<String> = Vec::new();
    let mut size = 0;
    loop {
        let left = until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero())?;
        stream.set_read_timeout(Some(left)).ok()?;
        let mut line = String::new();
        let n = (&mut reader)
            .take((MAX_HEAD - size) as u64 + 1)
            .read_line(&mut line)
            .ok()?;
        size += n;
        if n == 0 || size > MAX_HEAD {
            return None; // closed early, or too much
        }
        let line = line.trim_end_matches(['\r', '\n']).to_string();
        if line.is_empty() {
            break;
        }
        lines.push(line);
    }
    let first = lines.first()?;
    let mut parts = first.split_whitespace();
    let mut request = Request {
        method: parts.next()?.to_string(),
        target: parts.next()?.to_string(),
        ..Request::default()
    };
    for header in &lines[1..] {
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "host" => request.host = value.trim().to_string(),
            "if-none-match" => request.if_none_match = Some(value.trim().to_string()),
            _ => {}
        }
    }
    Some(request)
}

/// A response: its status, its headers beyond those every response carries, its body (left out for a HEAD).
fn reply(status: &str, headers: &[(&str, String)], body: &[u8], with_body: bool) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nReferrer-Policy: no-referrer\r\nX-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n",
        body.len()
    );
    for (name, value) in headers {
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str("\r\n");
    let mut out = out.into_bytes();
    if with_body {
        out.extend_from_slice(body);
    }
    out
}

/// A file's validator: its size and its time, as the browser hands it back.
fn etag(meta: &std::fs::Metadata) -> String {
    let time = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    format!("\"{:x}-{time:x}\"", meta.len())
}

/// The answer to `request`, with the `Go` it hands the app, if any.
fn answer(request: &Request, shared: &Shared<impl Fn()>) -> (Vec<u8>, Option<Go>) {
    let get = request.method == "GET";
    if !get && request.method != "HEAD" {
        return (
            reply("405 Method Not Allowed", &[("Allow", "GET, HEAD".into())], b"", false),
            None,
        );
    }
    let port = shared.port;
    if request.host != format!("127.0.0.1:{port}") && request.host != format!("localhost:{port}") {
        return (reply("421 Misdirected Request", &[], b"", false), None); // another name for this computer
    }
    match target(&request.target, &shared.folder, &shared.token) {
        Target::File(path) => {
            let Ok(meta) = std::fs::metadata(&path) else {
                return (not_found(get), None);
            };
            let tag = etag(&meta);
            let cache = ("Cache-Control", "no-cache".to_string());
            if request
                .if_none_match
                .as_deref()
                .is_some_and(|m| m.split(',').any(|t| t.trim() == tag || t.trim() == "*"))
            {
                return (reply("304 Not Modified", &[("ETag", tag), cache], b"", false), None);
            }
            match std::fs::read(&path) {
                Ok(body) => {
                    let kind = ("Content-Type", content_type(&path).to_string());
                    (reply("200 OK", &[kind, ("ETag", tag), cache], &body, get), None)
                }
                Err(_) => (not_found(get), None),
            }
        }
        // a HEAD (a link previewed, prefetched) moves nothing
        Target::Go(go) if known(&go) => (
            reply("204 No Content", &[("Cache-Control", "no-store".into())], b"", false),
            get.then_some(go),
        ),
        Target::Go(_) | Target::Missing => (not_found(get), None),
    }
}

/// Answers one connection: its request read in time, then the file, the `Go` or a 404.
fn serve(stream: TcpStream, shared: &Shared<impl Fn()>) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let Some(request) = read_request(&stream) else {
        return; // too slow or too big: dropped
    };
    let (out, go) = answer(&request, shared);
    if let Some(go) = go
        && shared.send.send(go).is_ok()
    {
        (shared.wake)(); // handed over before the answer, so the app has it once the browser hears back
    }
    let _ = (&stream).write_all(&out);
}

/// A page saying the address isn't the notes', and how to reach them: the app's F1 (the token stays unsaid).
fn not_found(with_body: bool) -> Vec<u8> {
    let body = "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>Not in the notes</title></head>\
        <body style=\"font-family: sans-serif; max-width: 36rem; margin: 3em auto; line-height: 1.5\">\
        <h1>Not in the notes</h1><p>This address isn't a page of the notes the app is serving. To open them, press \
        <b>F1</b> in the app: it opens the notes of the page it shows, and their sidebar and Contents reach the rest.\
        </p><p>A link from an older copy of the notes, or a mistyped one, ends here too.</p></body></html>\n";
    reply(
        "404 Not Found",
        &[("Content-Type", "text/html; charset=utf-8".into())],
        body.as_bytes(),
        with_body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder() -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("vib-notes-server-unit-{}-{n}", std::process::id()));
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

    fn shared(dir: &Path) -> Shared<impl Fn()> {
        Shared {
            folder: dir.to_path_buf(),
            token: "abc".into(),
            port: 9,
            send: mpsc::channel().0,
            wake: || {},
        }
    }

    fn ask(method: &str, target: &str, host: &str, tag: Option<&str>) -> Request {
        Request {
            method: method.into(),
            target: target.into(),
            host: host.into(),
            if_none_match: tag.map(str::to_owned),
        }
    }

    fn head(out: &[u8]) -> String {
        let text = String::from_utf8_lossy(out);
        text.split("\r\n\r\n").next().unwrap().to_string()
    }

    #[test]
    fn every_answer_keeps_the_token_and_a_file_comes_back_from_the_cache() {
        let dir = folder();
        let s = shared(&dir);
        let (out, _) = answer(&ask("GET", "/abc/sdof_page.html", "127.0.0.1:9", None), &s);
        let first = head(&out);
        assert!(
            first.starts_with("HTTP/1.1 200 OK") && first.contains("Referrer-Policy: no-referrer"),
            "{first}"
        );
        let tag = first
            .lines()
            .find_map(|l| l.strip_prefix("ETag: "))
            .unwrap()
            .to_string();
        assert!(String::from_utf8_lossy(&out).ends_with("notes"));
        let (again, _) = answer(&ask("GET", "/abc/sdof_page.html", "localhost:9", Some(&tag)), &s);
        assert!(head(&again).starts_with("HTTP/1.1 304 Not Modified") && again.ends_with(b"\r\n\r\n"));
        let (head_only, _) = answer(&ask("HEAD", "/abc/sdof_page.html", "127.0.0.1:9", None), &s);
        assert!(head_only.ends_with(b"\r\n\r\n") && head(&head_only).contains("Content-Length: 5"));
        let (missing, _) = answer(&ask("GET", "/abc/nothing.html", "127.0.0.1:9", None), &s);
        let missing = String::from_utf8_lossy(&missing).to_string();
        assert!(missing.starts_with("HTTP/1.1 404") && missing.contains("press <b>F1</b>") && !missing.contains("abc"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn go_moves_the_app_on_a_get_from_this_computer_alone() {
        let s = shared(Path::new("/nowhere"));
        let go = "/abc/go?page=sdof_page&trial=2";
        let (out, asked) = answer(&ask("GET", go, "127.0.0.1:9", None), &s);
        assert!(head(&out).starts_with("HTTP/1.1 204") && asked.is_some());
        let (out, asked) = answer(&ask("HEAD", go, "127.0.0.1:9", None), &s);
        assert!(
            head(&out).starts_with("HTTP/1.1 204") && asked.is_none(),
            "a HEAD moves nothing"
        );
        let (out, asked) = answer(&ask("POST", go, "127.0.0.1:9", None), &s);
        assert!(head(&out).starts_with("HTTP/1.1 405") && asked.is_none());
        for host in ["evil.example:9", "127.0.0.1:10", ""] {
            let (out, asked) = answer(&ask("GET", go, host, None), &s);
            assert!(head(&out).starts_with("HTTP/1.1 421") && asked.is_none(), "{host}");
        }
        // a link from older notes, to a trial, a problem or a page this app hasn't: 404, nothing moved (#950 N3-5)
        let (out, asked) = answer(
            &ask(
                "GET",
                "/abc/go?page=sdof_page&problem=natural-frequency",
                "127.0.0.1:9",
                None,
            ),
            &s,
        );
        assert!(
            head(&out).starts_with("HTTP/1.1 204") && asked.is_some(),
            "a problem it has"
        );
        for stale in [
            "/abc/go?page=sdof_page&trial=99",
            "/abc/go?page=sdof_page&problem=no-such-problem",
            "/abc/go?page=energy_page&trial=1",
        ] {
            let (out, asked) = answer(&ask("GET", stale, "127.0.0.1:9", None), &s);
            assert!(head(&out).starts_with("HTTP/1.1 404") && asked.is_none(), "{stale}");
        }
    }

    #[test]
    fn a_silent_connection_holds_up_nothing_and_is_dropped_by_the_deadline() {
        let dir = folder();
        let server = NotesServer::start(dir.clone(), "abc".into(), 0, || {}).unwrap();
        let host = server
            .base()
            .trim_start_matches("http://")
            .split('/')
            .next()
            .unwrap()
            .to_string();
        let mut idle = TcpStream::connect(&host).unwrap(); // a browser's spare connection, saying nothing
        let started = Instant::now();
        let mut page = TcpStream::connect(&host).unwrap();
        write!(page, "GET /abc/sdof_page.html HTTP/1.1\r\nHost: {host}\r\n\r\n").unwrap();
        let mut reply = String::new();
        page.read_to_string(&mut reply).unwrap();
        assert!(
            reply.starts_with("HTTP/1.1 200") && started.elapsed() < Duration::from_secs(1),
            "served beside it"
        );
        let mut rest = Vec::new();
        idle.set_read_timeout(Some(DEADLINE * 3)).unwrap();
        assert_eq!(idle.read_to_end(&mut rest).unwrap(), 0, "closed, unanswered");
        assert!(started.elapsed() >= DEADLINE - Duration::from_millis(100) && started.elapsed() < DEADLINE * 3);
        drop(server);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_token_is_kept_between_runs() {
        let dir = std::env::temp_dir().join(format!("vib-notes-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = kept_token(Some(&dir));
        assert_eq!(kept_token(Some(&dir)), first);
        std::fs::write(dir.join(TOKEN_FILE), "not a token").unwrap();
        let fresh = kept_token(Some(&dir));
        assert!(fresh != first && fresh.len() == 32 && kept_token(Some(&dir)) == fresh);
        assert_ne!(kept_token(None), kept_token(None), "nothing kept, a new one each run");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tokens_differ() {
        let (a, b) = (new_token(), new_token());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
    }
}
