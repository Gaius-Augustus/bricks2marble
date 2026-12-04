"""State layout of the spliced stop model of the annotation HMM.

In the standard gene model, a stop codon can be split by an intron and
still be predicted as part of a gene. The spliced stop model prevents
that. Its intron states, the last exon state before an intron (EI) and
the first one after it (IE) come in six lanes instead of three frames,
distinguished by the exon bases of the codon that the intron splits:

    lane  copies  intron after     codon starts with   next exon bases
    0     0       codon pos. 2     neither TA nor TG   -
    4     0       codon pos. 2     TA                  not A or G
    5     0       codon pos. 2     TG                  not A
    1     1       codon pos. 3     (no codon split)    -
    2     2       codon pos. 1     not T               -
    3     2       codon pos. 1     T                   not AA, AG or GA

Lanes 3, 4 and 5 are copies: their states have the transitions and
emissions of the states of the lane they copy, restricted to the codons
in the table. This module only describes the layout; the HMM itself is
built in :mod:`bricks2marble.tf.hmm.spliced_stop`.
"""

import numpy as np

COPIED_LANE = (0, 1, 2, 2, 0, 0)
"""Lane of the standard model that each lane of the spliced stop model
copies."""


def standard_state_names(isc: int = 1) -> list[str]:
    """State names of the standard gene model with an intron state
    chain of length ``isc``. Equal to
    :func:`bricks2marble.tf.hmm.tools.state_names`, which needs
    TensorFlow to be imported.
    """
    return (
        ["IR"]
        + [f"I{k}{j}" for j in range(isc) for k in range(3)]
        + ["E0", "E1", "E2"]
        + ["START", "EI0", "EI1", "EI2"]
        + ["IE0", "IE1", "IE2", "STOP"]
    )


def _states(isc: int) -> list[tuple[str, str, int]]:
    """Every state of the spliced stop model in order, as a triple of
    its name, the name of the standard state it copies and its lane
    (``-1`` for states outside of lanes).
    """
    lanes = range(len(COPIED_LANE))
    return (
        [("IR", "IR", -1)]
        + [
            (f"I{k}{j}", f"I{COPIED_LANE[k]}{j}", k)
            for j in range(isc) for k in lanes
        ]
        + [(name, name, -1) for name in ("E0", "E1", "E2", "START")]
        + [(f"EI{k}", f"EI{COPIED_LANE[k]}", k) for k in lanes]
        + [(f"IE{k}", f"IE{COPIED_LANE[k]}", k) for k in lanes]
        + [("STOP", "STOP", -1)]
    )


def state_names(isc: int = 1) -> list[str]:
    """State names of the spliced stop model."""
    return [name for name, _, _ in _states(isc)]


def state_map(isc: int = 1) -> np.ndarray:
    """Index of the standard state that each state of the spliced stop
    model copies. Indexing a matrix of the standard model with it
    yields the matrix of the spliced stop model, and indexing an array
    of predicted states with it turns them into states of the standard
    model.
    """
    standard = {name: i for i, name in enumerate(standard_state_names(isc))}
    return np.array([standard[copied] for _, copied, _ in _states(isc)])


def standard_states(isc: int = 1) -> np.ndarray:
    """Indices of the states of the spliced stop model that are no
    copies, in the order of the standard model.
    """
    return np.array([
        i for i, (name, copied, _) in enumerate(_states(isc))
        if name == copied
    ])


def lane_mask(isc: int = 1) -> np.ndarray:
    """Boolean matrix that is True for all pairs of states between
    which the spliced stop model may have a transition if the standard
    model has one between the states they copy: a path never switches
    lanes.
    """
    lanes = np.array([lane for _, _, lane in _states(isc)])
    outside = lanes < 0
    return (
        outside[:, np.newaxis] | outside[np.newaxis, :]
        | (lanes[:, np.newaxis] == lanes[np.newaxis, :])
    )
