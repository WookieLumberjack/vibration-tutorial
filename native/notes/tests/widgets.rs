//! The notes' widgets (`vib-widgets`, #950 B8): the export ships them, and its loader runs in a browser. Served
//! over HTTP, as the app serves the notes: a browser won't fetch WebAssembly from a `file://` page, where the
//! static figures stay.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;

use crate::{OUT, browser};

#[test]
fn the_export_ships_the_widgets() {
    for file in ["widgets.js", "vib_widgets.js", "vib_widgets_bg.wasm"] {
        assert!(
            OUT.join("widgets").join(file).is_file(),
            "the export lacks widgets/{file}"
        );
    }
}

/// `root`'s files served on a loopback port, one request at a time, until the test ends: its URL.
fn serve(root: &'static Path) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut line = String::new();
            if BufReader::new(&stream).read_line(&mut line).is_err() {
                continue;
            }
            let path = line
                .split_whitespace()
                .nth(1)
                .unwrap_or("/")
                .split('?')
                .next()
                .unwrap()
                .to_string();
            let file = root.join(path.trim_start_matches('/'));
            let kind = match file.extension().and_then(|e| e.to_str()) {
                Some("html") => "text/html; charset=utf-8",
                Some("js") => "text/javascript",
                Some("wasm") => "application/wasm",
                Some("css") => "text/css",
                _ => "application/octet-stream",
            };
            let reply = match std::fs::read(&file) {
                Ok(body) => {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    [head.into_bytes(), body].concat()
                }
                Err(_) => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
            };
            let _ = stream.write_all(&reply);
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[test]
fn the_widgets_load_in_a_browser() {
    let Some(browser) = browser() else {
        assert!(
            std::env::var_os("CI").is_none(),
            "no headless Chromium on CI: set VIB_BROWSER"
        );
        return;
    };
    let page = "<!doctype html><html><head><meta charset=\"utf-8\"></head><body>\
        <svg data-widget=\"no-such-widget\"><text>static</text></svg><pre id=\"smoke\"></pre>\
        <script type=\"module\" src=\"widgets/widgets.js\"></script><script src=\"widgets_probe.js\"></script>\
        </body></html>";
    std::fs::write(OUT.join("widgets_probe.html"), page).unwrap();
    std::fs::write(OUT.join("widgets_probe.js"), include_str!("widgets.js")).unwrap();
    let url = serve(OUT.as_path()) + "/widgets_probe.html";
    let run = std::process::Command::new(&browser)
        .args([
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--virtual-time-budget=10000",
        ])
        .args(["--dump-dom", &url])
        .output()
        .unwrap();
    let dom = String::from_utf8_lossy(&run.stdout);
    let found = dom
        .split_once("<pre id=\"smoke\">")
        .and_then(|(_, rest)| rest.split_once("</pre>"))
        .map(|(lines, _)| lines.to_string())
        .unwrap_or_else(|| panic!("no result: {}", String::from_utf8_lossy(&run.stderr)));
    assert!(found.lines().any(|l| l == "done"), "the checks ran:\n{found}");
    assert!(
        found.lines().all(|l| !l.starts_with("FAIL")),
        "in the browser:\n{found}"
    );
    assert!(
        found.contains(&format!("ok loaded {}", env!("CARGO_PKG_VERSION"))),
        "{found}"
    );
}
