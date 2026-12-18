"""What a page shows as it opens, and where a control's change shows (#409 U-21, I-5)."""

import pytest
from PySide6 import QtWidgets

pytestmark = pytest.mark.gui


def test_no_page_opens_with_no_sensors(main_window):
    """No page opens on "No sensors", in any tab. The retired Nonlinearity & forces page once built its sensor
    boxes unticked while its state said m1, and so opened on an empty force panel."""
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
