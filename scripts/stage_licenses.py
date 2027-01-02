"""Put the third-party licenses in a release bundle's `licenses/` folder (#1073 LIC-1, LIC-2).

    uv run python scripts/stage_licenses.py <bundle folder>

- `THIRD-PARTY-NOTICES.html`: every Rust crate built into the app, with its license text, written by cargo-about
  (`native/about.toml`, `native/about.hbs`; `cargo install cargo-about --features cli`), over every platform a
  bundle is built for, so the three bundles carry one file.
- `THIRD-PARTY-NOTICES-widgets.html`: the same for the notes' live figures (`vib-widgets`, WebAssembly in
  `notes/widgets`).
- `fonts/`: the licenses of the fonts built into the app (`look.rs` embeds Plex, STIX and the DejaVu symbols; egui's
  `default_fonts` adds its own, from `epaint_default_fonts`, found through `cargo metadata`), as `FONTS` lists them.

The release job runs it before packaging (`.github/workflows/release.yml`); a missing file fails it.

Working on it: a font added to `look.rs` or a new egui needs its line in `FONTS` (`tests/test_licenses.py` checks
`look.rs`' fonts are listed).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
EPAINT = "epaint_default_fonts"
# (the file in the bundle's licenses/fonts, where it comes from, the fonts it covers): a source "epaint:<name>" is
# that file in epaint_default_fonts' fonts/ folder
FONTS = (
    ("OFL-IBMPlexSans.txt", "src/vib_tutorial/fonts/OFL-IBMPlexSans.txt", "IBM Plex Sans"),
    ("OFL-STIXTwoText.txt", "src/vib_tutorial/fonts/OFL.txt", "STIX Two Text"),
    ("LICENSE-DejaVu.txt", "native/app/fonts/LICENSE-DejaVu.txt", "DejaVu Sans (its symbols)"),
    ("OFL-NotoEmoji.txt", "epaint:OFL.txt", "Noto Emoji (egui's)"),
    ("UFL-Ubuntu.txt", "epaint:UFL.txt", "Ubuntu Light (egui's)"),
    ("LICENSE-Hack.txt", "epaint:Hack-Regular.txt", "Hack (egui's)"),
    (
        "LICENSE-emoji-icon-font.txt",
        "epaint:emoji-icon-font-mit-license.txt",
        "emoji-icon-font and egui-icons (egui's)",
    ),
)
NOTICES = (
    ("THIRD-PARTY-NOTICES.html", "app/Cargo.toml", "the Vibration tutorial app"),
    ("THIRD-PARTY-NOTICES-widgets.html", "widgets/Cargo.toml", "the notes' live figures"),
)


def epaint_fonts() -> Path:
    """epaint_default_fonts' fonts/ folder, the version the app is built with."""
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"],
            cwd=NATIVE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    found = [p for p in meta["packages"] if p["name"] == EPAINT]
    if len(found) != 1:
        raise SystemExit(f"expected one {EPAINT} in the build, found {len(found)}")
    return Path(found[0]["manifest_path"]).parent / "fonts"


def stage(bundle: Path) -> list[Path]:
    """Write `bundle`/licenses; the files written."""
    out = bundle / "licenses"
    (out / "fonts").mkdir(parents=True, exist_ok=True)
    written = []
    # every crate the lock file names, for every platform, so cargo-about reads their licenses offline (asking no
    # web service: what it writes is what the crates ship)
    subprocess.run(["cargo", "fetch", "--locked"], cwd=NATIVE, check=True)
    for name, manifest, what in NOTICES:
        target = out / name
        subprocess.run(
            ["cargo", "about", "generate", "--locked", "--offline", "-m", manifest, "about.hbs", "-o", str(target)],
            cwd=NATIVE,
            check=True,
        )
        target.write_text(target.read_text(encoding="utf-8").replace("@WHAT@", what), encoding="utf-8")
        written.append(target)
    epaint = epaint_fonts()
    lines = ["The licenses of the fonts built into the app:", ""]
    for name, source, fonts in FONTS:
        path = epaint / source.removeprefix("epaint:") if source.startswith("epaint:") else ROOT / source
        shutil.copyfile(path, out / "fonts" / name)
        written.append(out / "fonts" / name)
        lines.append(f"- {fonts}: {name}")
    (out / "fonts" / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return written


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__.splitlines()[2].strip())
        return 2
    written = stage(Path(args[0]).resolve())  # cargo runs in native/
    empty = [p for p in written if p.stat().st_size == 0]
    if empty:
        print(f"empty: {empty}")
        return 1
    print(f"{len(written)} license file(s) in {Path(args[0]) / 'licenses'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
