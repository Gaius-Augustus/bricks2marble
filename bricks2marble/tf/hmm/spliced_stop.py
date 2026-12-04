"""Building blocks that turn the standard gene model of the annotation
HMM into the spliced stop model, whose layout is described in
:mod:`bricks2marble.struct.spliced_stop`.

Every module of the spliced stop HMM keeps the kernel of the standard
model. Its activation is wrapped by an expansion: the wrapper builds the
module's matrix in the standard model from that kernel, then copies the
rows (and columns) of copied states and restricts the codons they emit.
Copied states therefore share all parameters with the states they copy,
which keeps the model trainable, and a checkpoint of the standard model
fits the spliced stop model.

Restricting emissions this way partitions the codons of a state between
its copies, so matrices of the spliced stop model are not normalized:
the transition probabilities into the copies of a state add up to the
probability of the original transition.
"""

from collections.abc import Callable

import numpy as np
import tensorflow as tf

from ...struct import spliced_stop as layout
from .tools import make_codon_probs

STOP_CODONS = {"TAA", "TAG", "TGA"}
"""The stop codons that the codon restrictions below are written for."""

CODON_RESTRICTIONS: dict[str, tuple[bool, tuple[str, ...], bool]] = {
    # intron after codon position 2: the first two bases decide the lane
    "EI0": (False, ("NTA", "NTG"), False),
    "EI4": (False, ("NTA", ), True),
    "IE4": (True, ("ANN", "GNN"), False),  # no TA|A and TA|G
    "EI5": (False, ("NTG", ), True),
    "IE5": (True, ("ANN", ), False),  # no TG|A
    # intron after codon position 1: the first base decides the lane
    "EI2": (False, ("NNT", ), False),
    "EI3": (False, ("NNT", ), True),
    "IE3": (True, ("AAN", "AGN", "GAN"), False),  # no T|AA, T|AG, T|GA
}
"""Codons that a state may emit in addition to the restrictions of the
state it copies, as ``(pivot_left, patterns, allowed)``. Codons pivoted
right end at the state, so they hold the exon bases before an intron;
codons pivoted left start at the state and hold the exon bases after
it. With ``allowed``, a state emits only codons that match one of the
patterns, otherwise only codons that match none of them."""


def _codon_mask(
    pivot_left: bool,
    patterns: tuple[str, ...],
    allowed: bool,
) -> np.ndarray:
    """Mask of shape ``(65, )`` over the encoded codons and the last
    column for unrestricted states, which restricted states never
    emit.
    """
    match = np.zeros(64, dtype=bool)
    for pattern in patterns:
        probs = np.asarray(make_codon_probs([(pattern, 1.)], pivot_left))
        match |= probs.reshape(-1) > 0
    mask = match if allowed else ~match
    return np.append(mask, False).astype(np.float32)


def codon_masks(isc: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Masks of shape ``(states, 65)`` for the left and right pivoted
    codons emitted by each state of the spliced stop model.
    """
    names = layout.state_names(isc)
    left = np.ones((len(names), 65), dtype=np.float32)
    right = np.ones((len(names), 65), dtype=np.float32)
    for name, (pivot_left, patterns, allowed) in CODON_RESTRICTIONS.items():
        mask = left if pivot_left else right
        mask[names.index(name)] = _codon_mask(pivot_left, patterns, allowed)
    return left, right


def check_hidten() -> None:
    """Raises an ``ImportError`` if the installed hidten cannot wrap
    activations; older versions ignore them silently.
    """
    from hidten.tf import TFTransitioner
    if not hasattr(TFTransitioner, "activation_start"):
        raise ImportError("The spliced stop model requires hidten>=1.0.0.")


def check_stop_codons(stop_codons: list[tuple[str, float]]) -> None:
    """Raises a ``ValueError`` if the given stop codons are not the ones
    that :data:`CODON_RESTRICTIONS` prevents from being split.
    """
    if {codon for codon, _ in stop_codons} != STOP_CODONS:
        raise ValueError(
            "The spliced stop model only supports the stop codons "
            f"{sorted(STOP_CODONS)}, got "
            f"{sorted(codon for codon, _ in stop_codons)}."
        )


Activation = Callable[[tf.Tensor], tf.Tensor]


def expand_transitions(
    activation: Activation | None,
    isc: int = 1,
) -> Activation:
    """Wraps the activation of a transitioner. The returned function
    takes a matrix of shape ``(..., Q, Q)`` whose leading ``S x S``
    block holds the kernel of the standard model with ``S`` states.
    ``activation`` turns that block into the standard transition
    matrix; with None, the block already is that matrix.
    """
    S = len(layout.standard_state_names(isc))
    state_map = layout.state_map(isc)
    mask = tf.constant(layout.lane_mask(isc), dtype=tf.float32)

    def expanded(matrix: tf.Tensor) -> tf.Tensor:
        A = matrix[..., :S, :S]
        if activation is not None:
            A = activation(A)
        A = tf.gather(tf.gather(A, state_map, axis=-2), state_map, axis=-1)
        return A * mask

    return expanded


def expand_start(activation: Activation, isc: int = 1) -> Activation:
    """Wraps the activation of the start distribution, see
    :func:`expand_transitions`.
    """
    S = len(layout.standard_state_names(isc))
    state_map = layout.state_map(isc)

    def expanded(dist: tf.Tensor) -> tf.Tensor:
        return tf.gather(activation(dist[..., :S]), state_map, axis=-1)

    return expanded


def expand_emissions(
    activation: Activation,
    isc: int = 1,
    mask: np.ndarray | None = None,
) -> Activation:
    """Wraps the activation of an emitter, see
    :func:`expand_transitions`. The returned function takes a matrix of
    shape ``(..., Q, D)`` and multiplies the expanded matrix by an
    optional ``mask`` of shape ``(Q, D)``.
    """
    S = len(layout.standard_state_names(isc))
    state_map = layout.state_map(isc)
    mask_tensor = None if mask is None else tf.constant(mask, tf.float32)

    def expanded(matrix: tf.Tensor) -> tf.Tensor:
        B = tf.gather(activation(matrix[..., :S, :]), state_map, axis=-2)
        return B if mask_tensor is None else B * mask_tensor

    return expanded


def standard_allow(heads: int, isc: int, dim: int) -> list[tuple[int, ...]]:
    """Allowed entries of an emitter of the standard model whose matrix
    is fully allowed, in the order of the flattened matrix.
    """
    S = len(layout.standard_state_names(isc))
    return [
        (h, i, k) for h in range(heads) for i in range(S) for k in range(dim)
    ]


def standard_matrix(A: tf.Tensor, isc: int = 1) -> tf.Tensor:
    """Selects the transitions between states of the standard model
    from a transition matrix of the spliced stop model.
    """
    states = layout.standard_states(isc)
    return tf.gather(tf.gather(A, states, axis=-2), states, axis=-1)
