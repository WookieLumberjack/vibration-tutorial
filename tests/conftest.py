"""Test-wide setup, run before any test module imports NumPy."""

import atexit
import os
import re
import shutil
import tempfile

import pytest

from vib_tutorial import ONE_THREAD

# BLAS on one thread: the matrices are small, and OpenBLAS's pool makes their solves several times slower (worst on
# Windows CI).
for name in ONE_THREAD:
    os.environ.setdefault(name, "1")


def _temporary(prefix: str) -> str:
    """A new temporary directory, removed when the process exits (left behind, each run's ~11 MB of typeset
    equations piled up until they filled a tmpfs /tmp)."""
    path = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


os.environ["VIB_CACHE"] = _temporary("vib-cache-")  # typeset equations (maths.cache_dir), not the user's

WARN_SHARE = 0.8  # warn when a worker's peak address space passes this share of `ulimit -v`


# ------------------------------------------------------------------ the margin
# Each worker's peak address space, in the run's summary: a worker that reaches `ulimit -v` fails with a
# MemoryError or a segfault rather than a message. Beside it, the peak resident memory (VmHWM): the address space
# counts what glibc's per-thread arenas reserve without touching, so it runs well ahead of the memory a worker really holds (#689 item 4).


def _peak_mb(field: str = "VmPeak") -> float | None:
    """This process's peak address space (VmPeak) or resident memory (VmHWM), MB; None where there's no /proc."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            found = re.search(rf"{field}:\s+(\d+) kB", f.read())
    except OSError:
        return None
    return int(found.group(1)) / 1024 if found else None


def _limit_mb() -> float | None:
    """`ulimit -v` in MB, or None (unlimited, or Windows: no `resource` module)."""
    try:
        import resource
    except ImportError:
        return None
    soft = resource.getrlimit(resource.RLIMIT_AS)[0]
    return None if soft == resource.RLIM_INFINITY else soft / 2**20


_PEAKS: dict[str, float] = {}
_RESIDENT: dict[str, float] = {}


def pytest_sessionfinish(session):
    output = getattr(session.config, "workeroutput", None)
    if output is not None:  # a worker: its peak goes back to the controller
        output["peak_mb"] = _peak_mb()
        output["resident_mb"] = _peak_mb("VmHWM")


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    output = getattr(node, "workeroutput", {})
    if peak := output.get("peak_mb"):
        _PEAKS[node.gateway.id] = peak
    if resident := output.get("resident_mb"):
        _RESIDENT[node.gateway.id] = resident


def pytest_terminal_summary(terminalreporter, config):
    if hasattr(config, "workerinput"):
        return
    peaks, resident = dict(_PEAKS), dict(_RESIDENT)
    if not peaks and (own := _peak_mb()):  # no workers: this process ran them all
        peaks["main"] = own
        resident["main"] = _peak_mb("VmHWM") or 0.0
    if not peaks:
        return
    limit = _limit_mb()
    text = ", ".join(
        f"{name} {mb / 1024:.1f} GB" + (f" ({resident[name] / 1024:.1f} resident)" if resident.get(name) else "")
        for name, mb in sorted(peaks.items())
    )
    terminalreporter.write_sep("-", "peak address space (and resident memory) per worker")
    terminalreporter.write_line(text + (f" (ulimit -v {limit / 1024:.1f} GB)" if limit else ""))
    if limit:
        for name, mb in sorted(peaks.items()):
            if mb > WARN_SHARE * limit:
                terminalreporter.write_line(
                    f"WARNING: {name} reached {100 * mb / limit:.0f} % of ulimit -v (see CLAUDE.md)",
                    yellow=True,
                    bold=True,
                )
