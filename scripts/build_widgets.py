"""Build the notes' widgets (`native/widgets`, #950 B8) for the browser into `native/data/widgets/`.

`vib-widgets` is compiled for wasm32 in its own profile and target folder, its bindings written by the wasm-bindgen
CLI (the version `native/Cargo.lock` holds), and its JavaScript (`native/widgets/js/`) copied beside them. The
paths compiled into the module are remapped, so the same sources give the same bytes on any machine: CI rebuilds
and fails if the committed files differ. Needs the `wasm32-unknown-unknown` target and `wasm-bindgen`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
OUT = NATIVE / "data" / "widgets"
TARGET = NATIVE / "target" / "widgets"


def bindgen_version() -> str:
    lock = (NATIVE / "Cargo.lock").read_text()
    found = re.search(r'name = "wasm-bindgen"\nversion = "([^"]+)"', lock)
    assert found, "Cargo.lock holds no wasm-bindgen"
    return found.group(1)


def main() -> int:
    want = bindgen_version()
    have = subprocess.run(["wasm-bindgen", "--version"], capture_output=True, text=True, check=True).stdout.split()
    if have[-1] != want:
        print(f"wasm-bindgen {have[-1]} is installed; Cargo.lock wants {want}", file=sys.stderr)
        return 1
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    rustup_home = Path(os.environ.get("RUSTUP_HOME", Path.home() / ".rustup"))
    remaps = [(cargo_home, "/cargo"), (rustup_home, "/rustup"), (ROOT, "/repo")]
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
    env["RUSTFLAGS"] = " ".join(f"--remap-path-prefix={a}={b}" for a, b in remaps)
    build = ["cargo", "build", "-p", "vib-widgets", "--profile", "widgets", "--target", "wasm32-unknown-unknown"]
    subprocess.run([*build, "--locked"], cwd=NATIVE, env=env, check=True)
    wasm = TARGET / "wasm32-unknown-unknown" / "widgets" / "vib_widgets.wasm"
    if OUT.exists():
        shutil.rmtree(OUT)
    bindgen = ["wasm-bindgen", "--target", "web", "--no-typescript", "--remove-name-section"]
    subprocess.run([*bindgen, "--remove-producers-section", "--out-dir", str(OUT), str(wasm)], check=True)
    for js in sorted((NATIVE / "widgets" / "js").glob("*.js")):
        shutil.copy(js, OUT / js.name)
    for f in sorted(OUT.iterdir()):
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
