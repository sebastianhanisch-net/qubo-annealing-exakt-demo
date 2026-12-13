"""Randfälle der Kernroutinen (DEMO-PLAYBOOK §12): zwei Knoten, ein Knoten, keine Kanten, Gleichstände (Spiegelung), Budget an den Rändern, Gitter L = 2."""

import math

import numpy as np
import pytest

import qae_anneal as AN
import qae_exact as EX
import qae_instances as IN
import qae_planar as PL


def _maxcut(n, edges):
    return IN._from_edges("maxcut", n, edges, [1.0] * len(edges))


def test_zwei_knoten_eine_kante():
    """n = 2, eine Kante: der beste Schnitt trennt die beiden, F = 1 - 2 = -1; SA und Tabu finden ihn immer."""
    inst = _maxcut(2, [(0, 1)])
    assert EX.enumerate_min(inst) == (-1.0, 2)   # zwei Belegungen (Spiegelung)
    r = EX.solve_milp(inst)
    assert r["optimal"] and r["F"] == -1.0
    sa = AN.run_sa([inst], 100, AN.STANDARD_SA, 20, 5)[0]
    tb = AN.run_tabu([inst], 100, AN.STANDARD_TABU, 20, 5)[0]
    assert np.all(sa == -1.0) and np.all(tb == -1.0)


def test_ein_knoten_mit_feld():
    inst = IN.Inst("ising", 1, np.zeros((1, 1)), np.array([2.0]), 1.0, {})
    assert EX.enumerate_min(inst) == (-1.0, 1)
    assert np.all(AN.run_sa([inst], 100, AN.STANDARD_SA, 5, 5)[0] == -1.0)


def test_keine_kanten_alle_belegungen_gleich_gut():
    """Ohne Kanten ist u = 0 (Temperatur 0): die Läufe dürfen weder durch null teilen noch abstürzen; jeder Wert ist optimal."""
    inst = _maxcut(6, [])
    assert AN.skala_u(inst.A, inst.g) == 0.0
    sa = AN.run_sa([inst], 100, AN.STANDARD_SA, 4, 7)[0]
    assert np.all(np.isfinite(sa)) and np.all(sa == 0.0)
    tb = AN.run_tabu([inst], 100, AN.STANDARD_TABU, 4, 7)[0]
    assert np.all(tb == 0.0)


def test_spiegelung_entartung_mindestens_zwei():
    """Ohne Feld hat jeder Grundzustand sein Spiegelbild: die Zahl der Grundzustände ist gerade."""
    for k in range(5):
        inst = IN.get_instances(IN.ROLE_EVAL, "maxcut", 10, 0.5, 5, start=50)[k]
        assert EX.enumerate_min(inst)[1] % 2 == 0


def test_budget_c_am_rand_und_runs_eins():
    inst = IN.get_instances(IN.ROLE_EVAL, "maxcut", 8, 0.5, 1)[0]
    fmin = EX.enumerate_min(inst)[0]
    for c in (1, 3000):
        best = AN.run_sa([inst], c, AN.STANDARD_SA, 1, 3)[0]
        assert best.shape == (1, 1) and best[0, 0] >= fmin - 1e-9
        best = AN.run_tabu([inst], c, AN.STANDARD_TABU, 1, 3)[0]
        assert best.shape == (1, 1) and best[0, 0] >= fmin - 1e-9


def test_erfolg_mit_unerreichbarem_bezugswert_ist_null_und_tts_unendlich():
    best = np.array([[3.0, 4.0]])
    assert AN.success(best, np.array([2.0]))[0] == 0.0
    assert AN.tts99(0.0, 100) == math.inf


def test_gitter_2x2_von_hand():
    """2 × 2 mit Kopplungen (+1, +1, +1, -1) auf (0-1, 0-2, 1-3, 2-3): ein Quadrat mit einer ferromagnetischen Kante ist frustriert, Minimum -2."""
    g = IN._from_edges("grid", 4, [(0, 1), (0, 2), (1, 3), (2, 3)], [1.0, 1.0, 1.0, -1.0])
    assert PL.grid_ground_energy(g.A, 2) == pytest.approx(EX.enumerate_min(g)[0]) == pytest.approx(-2.0)


def test_node_limit_eins_gibt_status_ohne_absturz_auch_bei_n_zwei():
    inst = _maxcut(2, [(0, 1)])
    r = EX.solve_milp(inst, node_limit=1)
    assert r["F"] == -1.0 or not r["optimal"]
