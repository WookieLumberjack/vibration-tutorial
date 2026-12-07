"""The chain a chain-following page's state holds (#574 N1): its masses, springs and dampers, element by element.

`ChainFields` is the base a page's state dataclass inherits (Modal coupling's `CouplingTrial`, Substructuring's
`CmsTrial`, Random vibration's `RandomState`, the Simulation page's `SimTrial`). Its fields are keyword-only, so
a state's own fields keep their places after `name` and `note`; a state whose chain defaults to one (Coupling's
4 masses, CMS's 8) redeclares them with `field(default=..., kw_only=True)`. Empty tuples mean the state leaves
the chain to the page (the one it follows): `chain()` is then None. `elements(system)` is a chain as these
fields, `with_system` a state with them replaced.

A chain-following page's state inherits it when the page is rebuilt (Complex modes, Shock, Seismic, Variability,
the testing pages, Active control and Nonlinearity & forces still keep their own in `gui/`); FRF matrix's state
gives only its dampers and springs, on the uniform chain, and stays as it is.

Working on it: `tests/test_chain_state.py` checks, on every state that inherits it, that a chain goes in and
comes back, survives JSON (`plain`), and leaves `name` and `note` the first positional fields.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from ..core.model import ChainSystem


def elements(system: ChainSystem | None) -> dict[str, tuple[float, ...]]:
    """A chain as a state's masses, springs and dampers (None: empty, the page's own)."""
    if system is None:
        return dict(masses=(), springs=(), dampers=())
    return dict(
        masses=tuple(float(v) for v in system.masses),
        springs=tuple(float(v) for v in system.stiffness),
        dampers=tuple(float(v) for v in system.damping),
    )


@dataclass(frozen=True, kw_only=True)
class ChainFields:
    masses: tuple[float, ...] = ()  # the chain; empty: the one the page follows
    springs: tuple[float, ...] = ()
    dampers: tuple[float, ...] = ()

    def chain(self) -> ChainSystem | None:
        """The state's chain, or None if it leaves it to the page."""
        if not self.masses:
            return None
        return ChainSystem(np.array(self.masses), np.array(self.springs), np.array(self.dampers))

    def system(self) -> ChainSystem:
        """The state's chain, which it holds (a page's state read back, or a trial that sets one)."""
        system = self.chain()
        assert system is not None, "a state that holds its chain"
        return system

    def with_system(self, system: ChainSystem | None) -> Self:
        """The state with `system` as its chain (None: left to the page)."""
        return replace(self, **elements(system))
