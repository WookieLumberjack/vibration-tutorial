"""The course's content without Qt (#574 item 10): what a front end needs besides drawing the pages.

The course's order and links (`links`), its symbols (`notation`), reading (`references`) and themes' colors
(`style`); each page's trials, problems and notes (`*_trials`), its notes' figures as SVG (`*_figures`, on
`figures`' primitives, measured by `font_metrics`) and maths (`maths`); the notes gathered and exported
(`notes_pages`, `notes_export`). Nothing here imports Qt, pyqtgraph or `gui/` at import (`tests/test_qt_free.py`
checks the whole package): a module that needs Qt for a part keeps that part in `gui/` (`notes_view.wire` follows
`links`' links in a browser), and a Qt front end and a second one import the same package.
"""
