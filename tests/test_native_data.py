"""The egui port's shell data (`course/native_data.py`): the files in `native/data/` are what the Python makes now."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from vib_tutorial.course import links, native_data, style


def test_the_ports_data_is_current():
    stale = [
        name
        for name, text in native_data.texts().items()
        if not (native_data.FOLDER / name).is_file() or (native_data.FOLDER / name).read_text(encoding="utf-8") != text
    ]
    assert not stale, f"{stale} out of date: run `uv run python scripts/export_native_data.py`"


def test_it_holds_every_page_theme_and_key():
    data = {name: json.loads(text) for name, text in native_data.texts().items()}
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
    egui_keys = [k for k, what in links.KEYS if not what.endswith(links.PYTHON_ONLY)]
    assert [k["keys"] for k in data["keys.json"]["keys"]] == egui_keys  # the Python app's own left out
    assert "Ctrl+F1" not in egui_keys and "F1" in egui_keys


def test_the_script_writes_them(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_native_data.py"
    spec = importlib.util.spec_from_file_location("export_native_data", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main([str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(native_data.texts())
