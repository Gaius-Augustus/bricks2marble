"""Tests for :mod:`bricks2marble.struct.spliced_stop`."""

import numpy as np
import pytest

from bricks2marble.struct import spliced_stop
from bricks2marble.tf.hmm.tools import state_names


@pytest.mark.parametrize("isc", [1, 2, 3])
def test_standard_state_names_match_the_hmm(isc):
    assert spliced_stop.standard_state_names(isc) == state_names(isc)


def test_state_names_and_copied_states():
    # predictions of the spliced stop model are given in this layout
    assert spliced_stop.state_names() == [
        "IR", "I00", "I10", "I20", "I30", "I40", "I50", "E0", "E1", "E2",
        "START", "EI0", "EI1", "EI2", "EI3", "EI4", "EI5",
        "IE0", "IE1", "IE2", "IE3", "IE4", "IE5", "STOP",
    ]
    standard = spliced_stop.standard_state_names()
    assert [standard[i] for i in spliced_stop.state_map()] == [
        "IR", "I00", "I10", "I20", "I20", "I00", "I00", "E0", "E1", "E2",
        "START", "EI0", "EI1", "EI2", "EI2", "EI0", "EI0",
        "IE0", "IE1", "IE2", "IE2", "IE0", "IE0", "STOP",
    ]


@pytest.mark.parametrize("isc", [1, 2, 3])
def test_standard_states_are_the_standard_model(isc):
    names = spliced_stop.state_names(isc)
    states = spliced_stop.standard_states(isc)
    assert [names[i] for i in states] == spliced_stop.standard_state_names(isc)
    assert np.array_equal(
        spliced_stop.state_map(isc)[states], np.arange(len(states)),
    )


def test_lane_mask_keeps_paths_in_their_lane():
    names = spliced_stop.state_names(2)
    mask = spliced_stop.lane_mask(2)

    def allowed(a: str, b: str) -> bool:
        return bool(mask[names.index(a), names.index(b)])

    # states outside of lanes connect to every lane
    assert allowed("E0", "EI4") and allowed("IE4", "E0")
    # a lane is followed through its intron chain
    assert allowed("EI4", "I40") and allowed("I40", "I41")
    assert allowed("I41", "IE4")
    # but never left
    assert not allowed("EI4", "I00") and not allowed("I40", "I01")
    assert not allowed("I41", "IE0") and not allowed("I00", "I40")
