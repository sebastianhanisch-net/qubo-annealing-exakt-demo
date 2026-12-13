"""Kopier-Test: qae_rng und qae_model sind Kopien von isq_rng und isq_model (Stück 1 der Linie) bis auf das Präfix; die eingefrorenen Werte stammen aus den Tests von Stück 1.
Die CI sieht nur diesen Ordner, darum stehen die Werte hier und nicht als Verweis."""

import hashlib
import itertools
from pathlib import Path

import numpy as np

import qae_instances as IN
import qae_model as M
import qae_rng as R

VORLAGE_ZEILEN = 83
VORLAGE_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
MIX_701 = 10817938129738334530  # mix_seed(701, 12, 20, 1, 0)
MIX_100001 = 5121737313992197645  # mix_seed(100001, 14, 50, 1, 1, 0)


def test_rng_vorlage_unveraendert():
    text = Path(R.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    kopf = b"\n".join(text[:VORLAGE_ZEILEN]) + b"\n"
    assert hashlib.sha256(kopf).hexdigest() == VORLAGE_SHA256


def test_rng_referenzfolge_und_mix_seed_eingefroren():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    assert R.mix_seed(701, 12, 20, 1, 0) == MIX_701
    assert R.mix_seed(100001, 14, 50, 1, 1, 0) == MIX_100001
    assert len(M.gnp_kanten(M.instanz_rng(100001, 14, 50, 1, 1, 0), 14, 0.5, 1)) == 52


def test_model_umrechnung_prisma_gegen_aufzaehlung():
    prisma = [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1), (3, 5, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)]
    Q = M.maxcut_qubo(6, prisma)
    E = M.energien_qubo(Q)
    assert E.min() == -7 and int(np.sum(E == -7)) == 6
    chk = M.pruefe_aequivalenz(Q, 0.0, M.maxcut_ising_direkt(6, prisma))
    assert chk["abweichend_umgerechnet"] == 0 and chk["abweichend_direkt"] == 0


def test_max_cut_erzeuger_gleiche_kanten_wie_gnp_kanten():
    """Gleicher Zufalls-Seed, gleiche Ziehungsreihenfolge: unser Erzeuger und `gnp_kanten` liefern dieselbe Kantenliste."""
    for seed in (1, 77, 123456):
        ours = IN.make_maxcut(14, 0.4, seed)
        theirs = M.gnp_kanten(R.SplitMix64(seed), 14, 0.4, 1)
        assert [(i, j) for i, j, _ in theirs] == ours.meta["edges"]


def test_unsere_maxcut_F_ist_m_plus_2E_der_qubo_form_von_stueck_1():
    inst = IN.make_maxcut(9, 0.5, 31)
    Q = M.maxcut_qubo(9, [(i, j, 1) for i, j in inst.meta["edges"]])
    E = M.energien_qubo(Q)  # Nummer k: Bit i ist x_i
    for k in itertools.islice(range(1 << 9), 0, 512, 7):
        x = np.array([(k >> i) & 1 for i in range(9)])
        s = 2.0 * x - 1
        assert inst.F(s[None, :])[0] == inst.m + 2 * E[k]


def test_unser_qubo_F_ist_4E_der_matrix_aus_stueck_1():
    inst = IN.make_beasley(9, 0.6, 5)
    Q = np.diag(inst.meta["diag"]) + np.triu(inst.meta["a"], 1)
    E = M.energien_qubo(Q)
    for k in range(0, 1 << 9, 13):
        x = np.array([(k >> i) & 1 for i in range(9)])
        assert inst.F((2.0 * x - 1)[None, :])[0] == 4 * E[k]
    h, J, c = M.qubo_zu_ising(Q)
    Ei = M.energien_ising(h, J, c)
    assert np.allclose(4 * Ei, [inst.F((2.0 * np.array([(k >> i) & 1 for i in range(9)]) - 1)[None, :])[0] for k in range(0, 1 << 9)])
