//! `cargo run -p vib-notes -- <out> [--theme <name>]`: the notes as static HTML in `<out>` (see the library).

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (mut out, mut theme) = (None, "Light".to_string());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--theme" => theme = args.next().expect("--theme takes a theme's name"),
            _ if out.is_none() => out = Some(PathBuf::from(arg)),
            _ => {
                eprintln!("usage: vib-notes <out> [--theme <name>]");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(out) = out else {
        eprintln!("usage: vib-notes <out> [--theme <name>]");
        return ExitCode::FAILURE;
    };
    let course = vib_notes::Course::load(vib_notes::Sources::repo());
    match vib_notes::export(&course, &out, &theme, None) {
        Ok(written) => {
            println!("{} files in {}", written.len(), out.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("writing the notes to {}: {e}", out.display());
            ExitCode::FAILURE
        }
    }
}
