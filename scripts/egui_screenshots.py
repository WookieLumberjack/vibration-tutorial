"""Regenerate the README's and docs/' screenshots in docs/images from the egui app (#950 A8).

    uv run python scripts/egui_screenshots.py              # all of them
    uv run python scripts/egui_screenshots.py chirp pluck  # just these (the shots' names)

It runs `native/app/examples/screenshots.rs`, which sets each shot up in a headless egui harness and draws it
through wgpu (no window or display; a software adapter where there's no GPU), then saves each picture here as a
256-color PNG, the flat UI's look at about a third of the bytes. The shots, what each sets up and why, are in the
example. Run it after a visible change, then check that the captions' numbers in docs/ still match the images.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
COLOURS = 256
# A shot the docs show small, cut to the pane it's of (left, top, right, bottom, in the 1440 × 900 shot's pixels)
CROPS = {"frequency_response": (1044, 80, 1440, 850)}  # modes.md's FRF, 420 px wide


def main(names: list[str]) -> int:
    # The dev profile (the example's dependencies are built optimized there, `native/Cargo.toml`), without debug
    # info: a release build's fat LTO takes minutes longer than the shots do.
    env = dict(os.environ, CARGO_PROFILE_DEV_DEBUG="0")
    with tempfile.TemporaryDirectory(prefix="vib-shots-") as folder:
        run = subprocess.run(
            ["cargo", "run", "-q", "-p", "vib-app", "--example", "screenshots", "--", folder, *names],
            cwd=ROOT / "native",
            env=env,
        )
        for shot in sorted(Path(folder).glob("*.png")):
            picture = Image.open(shot).convert("RGB")
            if shot.stem in CROPS:
                picture = picture.crop(CROPS[shot.stem])
            picture.quantize(COLOURS).save(OUT / shot.name, optimize=True)
            print("wrote", (OUT / shot.name).relative_to(ROOT))
    return run.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
