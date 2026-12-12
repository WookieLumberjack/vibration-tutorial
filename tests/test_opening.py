"""What a page shows as it opens, and where a control's change shows (#409 U-21, I-5)."""

import pytest
from PySide6 import QtWidgets

pytestmark = pytest.mark.gui


def test_no_page_opens_with_no_sensors(main_window):
    """Nonlinearity & forces built its sensor boxes unticked while its state said m1: it opened on "No sensors" and
    an empty force panel, and Defaults put that back."""
    from vib_tutorial.course import links
    from vib_tutorial.gui import theming

    app = theming.application()
    w = main_window
    for attr in links.order():
        page = getattr(w, attr)
        w.pages.setCurrentWidget(page)
        tabs = page.findChild(QtWidgets.QTabWidget)
        for k in range(tabs.count() if tabs is not None else 1):
            if tabs is not None:
                tabs.setCurrentIndex(k)
            app.processEvents()
            said = [lab.text() for lab in page.findChildren(QtWidgets.QLabel) if "No sensors" in lab.text()]
            assert not said, f"{attr} opens saying {said[0]!r}"
    p = w.nonlinear_page
    assert p._sensors() == (0,) and p.practice_state().sensors == (0,)
    w.pages.setCurrentWidget(p)
    w.restore_defaults()
    assert p._sensors() == (0,)
