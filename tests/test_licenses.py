"""The release bundles' third-party licenses (`scripts/stage_licenses.py`, #1073 LIC-1, LIC-2): every font the app
embeds has its license listed, the repo's license files are there, and the release job writes them and packs them
on every platform. (cargo-about itself runs in the release job: it isn't installed for the tests.)"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _stage():
    spec = importlib.util.spec_from_file_location("stage_licenses", ROOT / "scripts" / "stage_licenses.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_font_the_app_embeds_has_its_license_listed():
    stage = _stage()
    look = (ROOT / "native" / "app" / "src" / "look.rs").read_text(encoding="utf-8")
    embedded = set(re.findall(r'include_bytes!\(\s*"[^"]*/([A-Za-z]+)[^"/]*\.(?:otf|ttf)"', look))
    covered = " ".join(fonts.replace(" ", "") for _, _, fonts in stage.FONTS)
    missing = [font for font in embedded if font.replace("-", "") not in covered]
    assert embedded and not missing, f"fonts with no license in stage_licenses.FONTS: {missing}"
    for _, source, _ in stage.FONTS:
        if not source.startswith("epaint:"):
            assert (ROOT / source).is_file(), source
    cargo = (ROOT / "native" / "app" / "Cargo.toml").read_text(encoding="utf-8")
    assert '"default_fonts"' not in cargo or any(s.startswith("epaint:") for _, s, _ in stage.FONTS)


def test_the_release_job_writes_the_licenses_and_packs_them():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "scripts/stage_licenses.py egui" in release
    assert "egui/licenses" in release, "the macOS bundle moves licenses/ in with the rest"
    about = (ROOT / "native" / "about.toml").read_text(encoding="utf-8")
    deny = (ROOT / "native" / "deny.toml").read_text(encoding="utf-8")

    def listed(text: str, key: str) -> set[str]:
        found = re.search(rf"^{key} = \[(.*?)\]", text, re.S | re.M)
        assert found, key
        return set(re.findall(r'"([^"]+)"', found.group(1)))

    assert listed(about, "accepted") == listed(deny, "allow"), "about.toml accepts deny.toml's licenses"
