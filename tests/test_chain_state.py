"""The chain a chain-following page's state holds (`view_models/chain_state.py`, #574 N1): one set of fields, one
way to a system and back, on every state that inherits it."""

from __future__ import annotations

import inspect
import json

import pytest

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.plain import from_plain, to_plain
from vib_tutorial.view_models.active_control import ControlState
from vib_tutorial.view_models.chain_state import ChainFields, elements
from vib_tutorial.view_models.cms import CmsTrial
from vib_tutorial.view_models.coupling import CouplingTrial
from vib_tutorial.view_models.random_vibration import RandomState
from vib_tutorial.view_models.simulation import SimTrial

STATES = (CouplingTrial, CmsTrial, RandomState, SimTrial, ControlState)


def odd_chain() -> ChainSystem:
    system = ChainSystem.uniform(3)
    system.masses[1] = 2.5
    system.stiffness[2] = 150.0
    system.damping[0] = 0.75
    return system


@pytest.mark.parametrize("cls", STATES, ids=lambda c: c.__name__)
def test_a_state_holds_a_chain_and_gives_it_back(cls):
    system = odd_chain()
    state = cls("", "").with_system(system)
    assert state.system().same_as(system)
    assert state.system() is not state.system()  # a fresh one each time: the state stays as it was
    assert cls("", "", **elements(system)) == state
    params = inspect.signature(cls).parameters
    assert list(params)[:2] == ["name", "note"]  # the chain's fields are keyword-only: a state's own keep their places
    assert all(params[f].kind is inspect.Parameter.KEYWORD_ONLY for f in ("masses", "springs", "dampers"))


@pytest.mark.parametrize("cls", STATES, ids=lambda c: c.__name__)
def test_its_chain_survives_json(cls):
    state = cls("", "").with_system(odd_chain())
    assert from_plain(cls, json.loads(json.dumps(to_plain(state)))) == state


def test_an_empty_chain_is_the_pages():
    assert RandomState("", "").chain() is None and SimTrial("", "").chain() is None
    assert CouplingTrial("", "").with_system(None).chain() is None
    with pytest.raises(AssertionError):
        ChainFields().system()


def test_coupling_and_cms_open_on_their_uniform_chains():
    assert CouplingTrial("", "").system().same_as(ChainSystem.uniform(4))
    assert CmsTrial("", "").system().same_as(ChainSystem.uniform(8))
