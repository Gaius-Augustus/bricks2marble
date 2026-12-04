"""Tests for the spliced stop model of
:class:`bricks2marble.tf.AnnotationHMM` (``no_spliced_stop=True``)."""

import numpy as np
import pytest
from hidten import HMMMode

from bricks2marble.struct import spliced_stop as layout
from bricks2marble.struct.start_stop_codons import get_stop_codons
from bricks2marble.tf.hmm.layer import AnnotationHMM

STOPS = ("TAA", "TAG", "TGA")


def _built(**config) -> AnnotationHMM:
    hmm = AnnotationHMM(**config)
    hmm.build((2, 50, 15))
    return hmm


@pytest.mark.parametrize("config", [
    dict(),
    dict(transitioner_share_frames=False),
    dict(transitions_model3=True, initial_exon_len=150.,
         initial_intron_len=300., initial_ir_len=5000.),
    dict(intron_state_chain=2, intron_chain_transitions=True),
    dict(intron_state_chain=3, intron_chain_starts=True,
         intron_chain_skips=True, intron_chain_loop=True,
         intron_chain_transitions=True),
])
def test_transitions_copy_the_standard_model(config):
    isc = config.get("intron_state_chain", 1)
    A = np.asarray(_built(**config).hmm.transitioner.matrix())
    A_nss = np.asarray(
        _built(no_spliced_stop=True, **config).hmm.transitioner.matrix()
    )
    m = layout.state_map(isc)
    expected = A[:, m][:, :, m] * layout.lane_mask(isc)
    np.testing.assert_allclose(A_nss, expected, atol=1e-7)


def test_checkpoint_of_the_standard_model_fits():
    config = dict(heads=2, repeats_emitter=0.5,
                  use_reverse_strand=True, intron_regularization=0.1)
    standard = _built(**config)
    nss = _built(no_spliced_stop=True, **config)
    nss.set_weights(standard.get_weights())

    states = layout.standard_states()
    A = np.asarray(standard.hmm.transitioner.matrix())
    A_nss = np.asarray(nss.hmm.transitioner.matrix())
    np.testing.assert_allclose(A_nss[:, states][:, :, states], A, atol=1e-7)
    start = np.asarray(standard.hmm.transitioner.start_dist())
    start_nss = np.asarray(nss.hmm.transitioner.start_dist())
    np.testing.assert_allclose(start_nss[:, states], start, atol=1e-7)
    for emitter, emitter_nss in zip(standard.hmm.emitter, nss.hmm.emitter):
        if emitter is standard.hmm.emitter[1]:
            break  # nucleotide emitters differ by the codon restrictions
        np.testing.assert_allclose(
            np.asarray(emitter_nss.matrix())[:, states],
            np.asarray(emitter.matrix()),
            atol=1e-7,
        )


def test_stop_codons_are_checked():
    _built(no_spliced_stop=True, translation_table=12)
    assert {c for c, _ in get_stop_codons(4)} != set(STOPS)
    with pytest.raises(ValueError, match="stop codons"):
        AnnotationHMM(no_spliced_stop=True, translation_table=4)


@pytest.mark.parametrize("isc", [1, 2])
def test_state_map_of_the_hmm(isc):
    standard = AnnotationHMM(intron_state_chain=isc)
    assert np.array_equal(
        standard.state_map(), np.arange(standard.config.n_states),
    )
    nss = AnnotationHMM(no_spliced_stop=True, intron_state_chain=isc)
    assert np.array_equal(nss.state_map(), layout.state_map(isc))
    assert nss.state_map().size == nss.config.n_states


def _genes_with_spliced_stops(rng, T):
    """Noisy class probabilities of a path through the standard model
    and nucleotides that match it. All codons split by an intron are
    stop codons, and no other codon but the last of a gene is one.
    """
    labels: list[int] = []
    # without T, only the codons written below can be stop codons
    nuc = rng.integers(0, 3, T + 100)

    def put(t: int, bases: str) -> None:
        nuc[t:t+len(bases)] = ["ACGT".index(b) for b in bases]

    while len(labels) < T:
        labels += [0] * int(rng.integers(10, 30))
        put(len(labels), "ATG")
        labels.append(7)
        pos = 0  # codon position of the last state, E0 is at 0
        for k in (0, 2, 0, 2):
            # exon up to Ek, which is followed by EIk and an intron
            for _ in range(int(rng.integers(6, 12))):
                pos = (pos + 1) % 3
                labels.append(4 + pos)
            while pos != k:
                pos = (pos + 1) % 3
                labels.append(4 + pos)
            ei = len(labels)
            labels.append(8 + k)
            labels += [1 + k] * int(rng.integers(8, 15))
            ie = len(labels)
            labels.append(11 + k)
            pos = (k + 2) % 3
            put(ei + 1, "GT")
            put(ie - 2, "AG")
            stop = STOPS[rng.integers(3)]
            if k == 0:  # EI0 is at codon position 1: stop split NN|N
                put(ei - 1, stop[:2])
                put(ie, stop[2])
            else:  # EI2 is at codon position 0: stop split N|NN
                put(ei, stop[0])
                put(ie, stop[1:])
        while pos != 1:
            pos = (pos + 1) % 3
            labels.append(4 + pos)
        put(len(labels) - 2, STOPS[rng.integers(3)])
        labels.append(14)
    path = np.array(labels[:T])
    x = 0.9 * np.eye(15)[path] + 0.1 * rng.dirichlet(np.ones(15), T)
    return x.astype(np.float32), np.eye(5, dtype=np.float32)[nuc[:T]]


def _internal_stop_codons(states: np.ndarray, nuc: np.ndarray) -> int:
    """Number of stop codons before the last codon of each complete
    gene in a path of the standard model.
    """
    count = 0
    genic = np.r_[False, states != 0, False]
    edges = np.flatnonzero(np.diff(genic.astype(int)))
    for start, end in zip(edges[::2], edges[1::2]):
        if start == 0 or end == states.size:
            continue
        coding = np.arange(start, end)[states[start:end] >= 4]
        cds = "".join("ACGT"[b] for b in nuc[coding].argmax(-1))
        count += sum(
            cds[i:i+3] in STOPS for i in range(0, len(cds) - 3, 3)
        )
    return count


def test_viterbi_never_predicts_spliced_stops():
    rng = np.random.default_rng(0)
    data = [_genes_with_spliced_stops(rng, 1500) for _ in range(2)]
    x = np.stack([d[0] for d in data])
    nuc = np.stack([d[1] for d in data])
    config = dict(emitter_eye=0.01, initial_exon_len=30,
                  initial_intron_len=30, initial_ir_len=50)

    standard = _built(**config)
    nss = _built(no_spliced_stop=True, **config)
    states = np.asarray(standard(x, nuc, mode=HMMMode.VITERBI))[..., 0]
    states_nss = np.asarray(nss(x, nuc, mode=HMMMode.VITERBI))[..., 0]
    states_nss = nss.state_map()[states_nss]

    stops = [_internal_stop_codons(s, n) for s, n in zip(states, nuc)]
    stops_nss = [_internal_stop_codons(s, n) for s, n in zip(states_nss, nuc)]
    # the standard model follows the given path with its spliced stops
    assert sum(stops) > 0
    assert sum(stops_nss) == 0
