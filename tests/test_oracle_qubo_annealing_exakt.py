"""Orakel-Tests: jede Kernroutine gegen einen anderen Rechenweg (ORACLE-PLAYBOOK, DEMO-PLAYBOOK §12).

 * HiGHS-Linearisierung (qae_exact.solve_milp)         gegen Aufzählung aller 2^n Belegungen mit eigener Schleife über die Kantenliste
 * Profil-Dynamik für das ±J-Gitter (qae_planar)       gegen Aufzählung (L = 3, 4)
 * Min-Cut für Ferromagnet mit Feld (qae_flow)         gegen Aufzählung (n = 14)
 * Roof Duality, starke und schwache Menge (qae_flow)  gegen die Menge aller Grundzustände (n = 12)
 * Handbeispiele von Hand gerechnet (Prisma, K3, Falle) gegen die Module
Das Orakel (`_brute`) liest nur die Rohdaten (Kantenliste, Diagonale) und benutzt weder A noch die Module der Demo."""

import numpy as np
import pytest

import qae_exact as EX
import qae_flow as FL
import qae_instances as IN
import qae_planar as PL


def _brute(inst):
    """Alle Energien F über alle 2^n Belegungen, ausschließlich aus den Rohdaten (Kanten und Gewichte, Diagonale und Koeffizienten, Feld)."""
    n = inst.n
    out = []
    for z in range(1 << n):
        s = [1 - 2 * ((z >> i) & 1) for i in range(n)]  # Bit i von z gleich 1 heißt s_i = -1 (wie in qae_exact.enumerate_energies)
        if inst.fam == "maxcut":
            cut = sum(1 for (u, v) in inst.meta["edges"] if s[u] != s[v])
            out.append(len(inst.meta["edges"]) - 2 * cut)
        elif inst.fam == "qubo":
            x = [(1 + v) // 2 for v in s]
            E = sum(inst.meta["diag"][i] * x[i] for i in range(n)) + sum(inst.meta["a"][i][j] * x[i] * x[j] for i in range(n) for j in range(i + 1, n))
            out.append(4 * E)
        else:
            F = inst.const + sum(inst.g[i] * s[i] for i in range(n))
            weights = inst.meta["w"] if "w" in inst.meta else [-j for j in inst.meta["J"]]  # Klassen A bis D: A = -J
            F += sum(w * s[u] * s[v] for (u, v), w in zip(inst.meta["edges"], weights))
            out.append(F)
    return np.array(out, dtype=float)


@pytest.mark.parametrize("fam,dens", [("maxcut", 0.1), ("maxcut", 0.9), ("qubo", 0.5), ("qubo", 1.0)])
def test_milp_gleich_eigener_aufzaehlung(fam, dens):
    for k, inst in enumerate(IN.get_instances(IN.ROLE_EVAL, fam, 11, dens, 6)):
        E = _brute(inst)
        r = EX.solve_milp(inst, time_limit=30)
        assert r["optimal"], (fam, dens, k)
        assert r["F"] == pytest.approx(E.min()), (fam, dens, k)
        # die vom Löser gemeldete Belegung hat wirklich diesen Wert (Aufzählung an derselben Belegung)
        z = sum(1 << i for i, v in enumerate(r["s"]) if v < 0)
        assert E[z] == pytest.approx(r["F"]), (fam, dens, k)


@pytest.mark.parametrize("L", [3, 4])
def test_profil_dynamik_gleich_aufzaehlung(L):
    for k in range(5):
        g = IN.make_grid(L, 31 + 7 * k)
        assert PL.grid_ground_energy(g.A, L) == pytest.approx(_brute(g).min()), (L, k)


def test_profil_dynamik_bekanntes_gitter_von_hand():
    """2 × 2 mit allen vier Kopplungen +1 (antiferromagnetisch, ein Quadrat): ein Schachbrett hat vier gute Kanten, F = −4 ... hier aber F = +Σ w s s, also Minimum −4."""
    A = np.zeros((4, 4))
    for u, v in ((0, 1), (0, 2), (1, 3), (2, 3)):
        A[u, v] = A[v, u] = 1.0
    assert PL.grid_ground_energy(A, 2) == pytest.approx(-4.0)
    A[0, 1] = A[1, 0] = -1.0  # eine ferromagnetische Kante macht das Quadrat frustriert: bestes F = -2
    assert PL.grid_ground_energy(A, 2) == pytest.approx(-2.0)


def test_min_cut_gleich_aufzaehlung_klasse_A():
    for k in range(6):
        inst = IN.make_frust("A", 14, 500 + k)
        assert FL.flow_min_ferro(inst.n, inst.meta["edges"], inst.meta["J"], inst.meta["h"]) == pytest.approx(_brute(inst).min()), k


def test_klasse_C_grundzustand_minus_summe_betrag_J():
    for k in range(6):
        inst = IN.make_frust("C", 14, 900 + k)
        assert _brute(inst).min() == pytest.approx(-sum(abs(j) for j in inst.meta["J"])), k


@pytest.mark.parametrize("fam,dens", [("qubo", 0.3), ("qubo", 1.0), ("maxcut", 0.5)])
def test_roof_duality_starke_menge_in_allen_schwache_in_einem_grundzustand(fam, dens):
    for k, inst in enumerate(IN.get_instances(IN.ROLE_EVAL, fam, 12, dens, 10, start=300)):
        Q, c0 = FL.qubo_of(inst)
        L, strong, weak = FL.roof_duality(Q, c0)
        E = FL.to_E(inst, _brute(inst))
        emin = E.min()
        assert L <= emin + 1e-9, (fam, dens, k)
        gs = np.flatnonzero(E <= emin + 1e-9)
        for i, v in strong.items():
            assert np.all(((gs >> i) & 1) == 1 - v), (fam, dens, k, i)  # Zuordnung wie in qae_exact: Bit 1 heißt s = -1, also x = 0
        assert set(strong.items()) <= set(weak.items())
        ok = np.ones(len(gs), dtype=bool)
        for i, v in weak.items():
            ok &= ((gs >> i) & 1) == 1 - v
        assert ok.any(), (fam, dens, k)


def test_maxcut_hat_nie_eine_starke_menge():
    """Spiegelung: s und −s haben bei Max-Cut dieselbe Energie, also ist keine Variable in allen Grundzuständen gleich."""
    for k, inst in enumerate(IN.get_instances(IN.ROLE_EVAL, "maxcut", 12, 0.5, 8, start=400)):
        Q, c0 = FL.qubo_of(inst)
        assert FL.roof_duality(Q, c0)[1] == {}, k


def test_handbeispiel_prisma_k3_und_falle():
    """Prisma (zwei Dreiecke, drei Verbindungen): von Hand Schnitt 7 von 9 Kanten, F = 9 - 14 = -5. K3: F = 3 - 2 * 2 = -1, LP-Schranke -3 ist nicht erreichbar."""
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
    inst = IN._from_edges("maxcut", 6, edges, [1.0] * 9)
    E = _brute(inst)
    assert E.min() == -5 and int(np.sum(E == -5)) == 6
    k3 = IN._from_edges("maxcut", 3, [(0, 1), (1, 2), (0, 2)], [1.0] * 3)
    assert _brute(k3).min() == -1
