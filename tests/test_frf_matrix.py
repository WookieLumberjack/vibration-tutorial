"""The FRF matrix page: its build-up (the first r modal terms summed, stepped from one to all), and its grid
kept across a new n."""

from dataclasses import replace

import numpy as np


def test_the_build_up_sums_the_first_terms_and_steps_to_all(main_window):
    from PySide6 import QtWidgets

    w = main_window
    page = w.frf_page
    w.pages.setCurrentWidget(page)
    QtWidgets.QApplication.processEvents()
    page.load_trial(0)
    n = len(page.mode_checks)
    assert page.build.maximum() == n and page.build_count.text() == f"{n} of {n}"

    page.build.setValue(2)  # the first two terms only
    assert list(page.selected_terms()) == [True, True] + [False] * (n - 2)
    assert page.practice_state().unticked == tuple(range(3, n + 1))  # modes 3 … n left out
    page.mode_checks[0].setChecked(False)  # not the first ones now: a pick of its own
    assert page.build_count.text() == "a pick" and page.build.value() == 2

    page.build_play.click()  # from one term, a step at a time
    assert page.build_timer.isActive() and page.build.value() == 1 and page.build_play.text() == "Pause"
    for r in range(2, n + 1):
        page._build_step()
        assert page.build.value() == r and page.selected_terms().sum() == r
    assert not page.build_timer.isActive() and page.build_play.text() == "Start"  # done: Start builds it again
    j, k = page.output, sorted(page.inputs)[0]
    assert np.allclose(page.term_H[:, :, j, k].sum(axis=0), page.H[:, j, k], rtol=1e-6, atol=1e-12)

    page.build_play.click()
    page._build_step()
    w.pages.setCurrentWidget(w.sim_page)  # hidden: it holds where it was
    assert not page.build_timer.isActive() and page.build_play.text() == "Resume" and page.build.value() == 2
    w.pages.setCurrentWidget(page)
    page.build_reset.click()  # H whole again, at rest
    assert page.build.value() == n and page.build_play.text() == "Start"


def test_a_new_n_keeps_the_grids_shared_cells_and_draws_them_all(main_window):
    from PySide6 import QtWidgets

    w = main_window
    page = w.frf_page
    w.pages.setCurrentWidget(page)
    QtWidgets.QApplication.processEvents()
    grid = page.grid
    page.dof.setValue(4)
    QtWidgets.QApplication.processEvents()
    kept = [row[:3] for row in grid.cells[:3]]
    for n in (6, 3):
        page.dof.setValue(n)
        QtWidgets.QApplication.processEvents()
        assert grid.n == n and len(grid.cells) == n and all(len(row) == n for row in grid.cells)
        assert len(grid.left_axes) == len(grid.bottom_axes) == len(grid.headers) == len(grid.row_labels) == n
        assert grid.footer is not None and grid.ci.items[grid.footer] == [(n + 2, c) for c in range(2, n + 2)]
        for k, axis in enumerate(grid.bottom_axes):
            assert grid.ci.items[axis] == [(n + 1, k + 2)], "the frequency axes below the last row"
        assert all(grid.ci.getItem(j + 1, k + 2) is grid.cells[j][k] for j in range(n) for k in range(n))
    assert [row[:3] for row in grid.cells] == kept, "the cells both sizes share are kept, not made again"
    assert len(grid.ci.items) == 2 + 3 * 3 + 3 * 4, "nothing left behind: corner, footer, cells, labels and axes"
    page.show_terms.setChecked(True)
    QtWidgets.QApplication.processEvents()
    shown = [c for c in grid.terms[2][1] if c.isVisible()]
    assert len(shown) == len(page.terms), "a curve per term, the spare ones hidden"
    x, _ = shown[0].getData()
    assert np.allclose(x, np.log10(page.data.freqs)), "log10 of the frequencies: the curves take the log themselves"


def test_the_antiresonances_tab_draws_its_trial_and_defaults_comes_back(main_window):
    from vib_tutorial.course.frf_trials import TRIALS

    w = main_window
    page = w.frf_page
    w.pages.setCurrentWidget(page)
    opening = page.practice_state()
    i = next(i for i, t in enumerate(TRIALS) if t.name.startswith("Opposite signs"))
    page.load_trial(i)
    tab = page.antiresonances
    assert page.tabs.currentWidget() is tab and (page.output, page.inputs) == (1, {2})
    assert tab.view is not None and len(tab.view.zeros) == 2 and "yet 2 antiresonances" in tab.note.text()
    assert list(w.sim_page.params.system().stiffness) == [200.0, 400.0, 400.0, 400.0]
    page._on_cell(1, 1, False)  # another cell: the tab follows
    assert tab.view.zeros == page.antiresonances.view.zeros and len(tab.view.zeros) == 3
    w.restore_defaults()  # all but the tab showing, which Defaults leaves
    assert replace(page.practice_state(), tab=opening.tab) == opening
