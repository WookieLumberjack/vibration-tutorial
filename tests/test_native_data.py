"""The egui port's shell data (`course/native_data.py`): the files in `native/data/` are what the Python makes now."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

from vib_tutorial.course import links, native_data, style


def test_the_ports_data_is_current():
    """Every file as the Python makes it; a figure on Linux only, where they're frozen (another platform's rounding
    moves a point drawn at a boundary: Windows draws `ring.svg` differently), else only that it's there."""

    def out_of_date(name: str, text: str) -> bool:
        path = native_data.FOLDER / name
        if not path.is_file():
            return True
        if name.startswith("figures/") and sys.platform != "linux":
            return False
        return path.read_text(encoding="utf-8") != text

    stale = [name for name, text in native_data.texts().items() if out_of_date(name, text)]
    assert not stale, f"{stale} out of date: run `uv run python scripts/export_native_data.py`"


def test_it_holds_every_page_theme_and_key():
    data = {name: json.loads(text) for name, text in native_data.texts().items() if name.endswith(".json")}
    pages = [p["attr"] for g in data["course.json"]["groups"] for p in g["pages"]]
    assert tuple(pages) == links.order()
    themes = {t["name"]: t for t in data["themes.json"]["themes"]}
    assert list(themes) == list(style.THEMES)
    # A role resolves in the JSON as `style.role` resolves it.
    for name, t in style.THEMES.items():
        for role in ("force", "mass.3", "energy.kinetic", "background"):
            field, _, part = role.partition(".")
            value = themes[name][field]
            value = value[int(part)] if isinstance(value, list) else value[part] if part else value
            assert value == style.role(role, t)
    assert themes["Light"]["window"] is None
    assert themes["Dark"]["block_tints"]["b|i"] == style.THEMES["Dark"].block_tints["b", "i"]
    assert [k["keys"] for k in data["keys.json"]["keys"]] == [k for k, _ in links.KEYS]


def test_the_script_writes_them(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_native_data.py"
    spec = importlib.util.spec_from_file_location("export_native_data", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main([str(tmp_path)]) == 0
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert written == sorted(native_data.texts())


def test_the_notes_data_holds_every_page_and_figure():
    """`notes.json` and `figures/`, for the Rust exporter (`native/notes`): every page's notes file and the parts
    the Rust doesn't make, and every figure the notes show, its colors the theme's."""
    texts = native_data.texts()
    notes = json.loads(texts["notes.json"])
    assert list(notes["pages"]) == [*links.order(), "glossary"]
    assert notes["pages"]["sdof_page"] == {
        "file": "sdof",
        "trials": "trials",
        "parts": {k: notes["pages"]["sdof_page"]["parts"][k] for k in ("course", "paths")},  # the keys the Rust's
    }
    assert notes["pages"]["duffing_page"]["trials"] == "presets"
    # every page's Things to try are written by the Rust (`native/notes`), which holds a prediction's answer and a
    # result after <then> back; a list made in Python gave Shock's away (#1073 RST-1)
    assert [p for p, page in notes["pages"].items() if p != "glossary" and not page["trials"]] == []
    shown = {
        f.removeprefix("fig:")
        for f in re.findall(r'<img src="(fig:[^"]+)"', "".join(map(links.notes_source, links.order())))
    }
    figures = {name.removeprefix("figures/").removesuffix(".svg") for name in texts if name.startswith("figures/")}
    assert shown <= figures
    assert all(
        "style=\"fill:var(--" in texts[f"figures/{name}.svg"] or "stroke:var(--" in texts[f"figures/{name}.svg"]
        for name in figures
    )
