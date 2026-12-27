"""Einheiten von qae_anneal, qae_exact und qae_instances an Mini-Instanzen von Hand (Prisma, Falle-Instanz, K3) und gegen Aufzählung (DEMO-PLAYBOOK §1b)."""

import itertools
import math

import numpy as np
import pytest

import qae_anneal as AN
import qae_checker as CK
import qae_exact as EX
import qae_instances as IN
from qae_rng import SplitMix64

PRISMA = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
FALLE = [(0, 1), (0, 3), (0, 4), (0, 7), (1, 3), (1, 5), (2, 5), (2, 6), (2, 7), (3, 4), (4, 6), (5, 7)]


def maxcut_inst(n, edges):
    return IN._from_edges("maxcut", n, edges, [1.0] * len(edges), {})


def schnitt(edges, x):
    return sum(1 for i, j in edges if x[i] != x[j])


# ------------------------------------------------------------------ Zufall
def test_rngbank_folge_gleich_splitmix64():
    seeds = [11, 12345, 2**63 + 5]
    bank = AN.RngBank(seeds)
    z = np.concatenate([bank.draw(3), bank.draw(4)], axis=1)
    for r, sd in enumerate(seeds):
        rng = SplitMix64(sd)
        for k in range(7):
            assert int(z[r, k]) == rng.next_u64()


def test_seed_of_eingefroren_und_unterscheidend():
    assert AN.seed_of(1, 2, 3) == AN.seed_of(1, 2, 3)
    assert AN.seed_of(1, 2, 3) != AN.seed_of(1, 3, 2)
    assert AN.seed_of(9001, 5) != AN.seed_of(100001, 5)
    # eingefroren (Windows, Python 3.14); SplitMix64 ist ganzzahlig, also auf jeder Plattform gleich
    assert AN.seed_of(1, 2, 3) == 17326972592648697640
    assert AN.seed_of(9001, 5) == 12667198586788401772
    assert AN.seed_of(7) == 12758886350361206784


# ------------------------------------------------------------------ Modell, Δ, Prüfer
def test_prisma_aufzaehlung_von_hand():
    inst = maxcut_inst(6, PRISMA)
    emin, cnt = EX.enumerate_min(inst)
    assert emin == -5.0 and cnt == 6  # F = 9 - 2 * 7; 3 Spiegelpaare
    assert inst.m == 9
    E = EX.enumerate_energies(inst)
    assert E.shape == (64,) and E.min() == -5.0


def test_F_ist_m_minus_2_schnitt_fuer_alle_belegungen():
    inst = maxcut_inst(6, PRISMA)
    for x in itertools.product((0, 1), repeat=6):
        s = np.array([1 - 2 * v for v in x], dtype=float)
        assert inst.F(s[None, :])[0] == 9 - 2 * schnitt(PRISMA, x)
        assert CK.check_value(inst, s, 9 - 2 * schnitt(PRISMA, x))


def test_delta_flip_gleich_volle_neubewertung():
    rng = np.random.default_rng(3)
    for fam in ("maxcut", "qubo"):
        inst = IN.get_instances(IN.ROLE_TUNE, fam, 9, 0.6, 1)[0]
        for _ in range(20):
            s = rng.choice([-1.0, 1.0], size=9)
            i = int(rng.integers(9))
            t = s.copy()
            t[i] = -t[i]
            d = AN.delta_flip(inst.A, inst.g, s, i)
            assert d == pytest.approx(inst.F(t[None, :])[0] - inst.F(s[None, :])[0], abs=1e-9)


def test_schnitt_weniger_heisst_dF_plus_2():
    inst = maxcut_inst(8, FALLE)
    emin, cnt = EX.enumerate_min(inst)
    assert emin == 12 - 2 * 10
    best = None
    for x in itertools.product((0, 1), repeat=8):
        if schnitt(FALLE, x) == 10:
            best = np.array([1 - 2 * v for v in x], dtype=float)
            break
    for i in range(8):
        d = AN.delta_flip(inst.A, inst.g, best, i)
        t = best.copy()
        t[i] = -t[i]
        assert d == 2 * (10 - schnitt(FALLE, [(1 + v) // 2 for v in t]))


def test_skala_u_ist_mittlerer_grad_bei_maxcut():
    inst = maxcut_inst(8, FALLE)
    assert AN.skala_u(inst.A, inst.g) == 3.0  # 2 m / n = 24 / 8


def test_tts99_und_tabu_dauer():
    assert AN.tts99(0.99, 500) == 500
    assert AN.tts99(1.0, 500) == 500
    assert AN.tts99(0.0, 500) == math.inf
    p = 0.441125
    assert AN.tts99(p, 80) == pytest.approx(80 * math.log(0.01) / math.log(1 - p))
    assert 633.0 < AN.tts99(p, 80) < 634.0  # Handbeispiel Plan 3: 633,2
    assert AN.tabu_tenure(10, 0.2) == 2 and AN.tabu_tenure(4, 0.5) == 2 and AN.tabu_tenure(3, 0.03) == 1


def test_raster_36_paare():
    assert len(AN.SA_GRID) == 36
    assert all(b <= a for a, b in AN.SA_GRID)
    assert AN.STANDARD_SA in AN.SA_GRID and AN.STANDARD_SA == (1.0, 0.1)


# ------------------------------------------------------------------ SA und Tabu: Zustand, Untergrenze, Wirkung
@pytest.mark.parametrize("fam", ["maxcut", "qubo"])
def test_sa_und_tabu_zustand_gleich_neubewertung_und_nie_unter_optimum(fam):
    insts = IN.get_instances(IN.ROLE_TUNE, fam, 12, 0.5, 3)
    A, g, const = AN.stack(insts)
    idx = np.repeat(np.arange(3), 4)
    sc = np.array([AN.skala_u(i.A, i.g) for i in insts])[idx]
    seeds = [AN.seed_of(5, r) for r in range(12)]
    res = AN.sa_batch(A, g, const, idx, seeds, 600, 1.0 * sc, 0.1 * sc)
    resT = AN.tabu_batch(A, g, const, idx, seeds, 40, 3)
    emin = np.array([EX.enumerate_min(i)[0] for i in insts])[idx]
    for r_ in (res, resT):
        for r in range(12):
            assert r_["final"][r] == pytest.approx(insts[idx[r]].F(r_["S"][r][None, :])[0], abs=1e-6)
        assert np.all(r_["best"] >= emin - 1e-6)
        assert np.all(r_["best"] <= r_["final"] + 1e-6)


def test_sa_findet_optimum_des_prismas_und_ist_wiederholbar():
    inst = maxcut_inst(6, PRISMA)
    A, g, const = AN.stack([inst])
    idx = np.zeros(20, dtype=int)
    seeds = [AN.seed_of(1, r) for r in range(20)]
    u = AN.skala_u(inst.A, inst.g)
    a = AN.sa_batch(A, g, const, idx, seeds, 400, 1.0 * u, 0.1 * u)["best"]
    b = AN.sa_batch(A, g, const, idx, seeds, 400, 1.0 * u, 0.1 * u)["best"]
    assert np.array_equal(a, b)
    assert np.all(a == -5.0)  # Prisma: bei 6 Knoten keine Falle


def test_sa_bei_temperatur_null_steigt_nie_auf_der_endstufe():
    """Temperatur 1e-9 gibt reinen Abstieg: der Endwert ist ein schwaches lokales Minimum (kein Flip senkt F)."""
    inst = IN.get_instances(IN.ROLE_TUNE, "qubo", 10, 0.8, 1)[0]
    A, g, const = AN.stack([inst])
    idx = np.zeros(6, dtype=int)
    res = AN.sa_batch(A, g, const, idx, [AN.seed_of(2, r) for r in range(6)], 800, 1e-9, 1e-9)
    for r in range(6):
        s = res["S"][r]
        assert all(AN.delta_flip(inst.A, inst.g, s, i) >= -1e-9 for i in range(10))


def test_run_sa_grid_gleich_einzelnen_laeufen():
    insts = IN.get_instances(IN.ROLE_TUNE, "maxcut", 10, 0.5, 2)
    grid = [(1.0, 0.1), (0.3, 0.01)]
    gb, _ = AN.run_sa_grid(insts, 100, grid, 3, tag=7)
    assert gb.shape == (2, 2, 3)
    assert np.all(gb >= np.array([EX.enumerate_min(i)[0] for i in insts])[None, :, None] - 1e-6)


def test_success_zaehlt_laeufe_beim_bezugswert():
    best = np.array([[-5.0, -5.0, -3.0, -5.0], [-1.0, -2.0, -2.0, -2.0]])
    assert list(AN.success(best, np.array([-5.0, -2.0]))) == [0.75, 0.75]


# ------------------------------------------------------------------ exakt
@pytest.mark.parametrize("fam,dens", [("maxcut", 0.1), ("maxcut", 0.9), ("qubo", 0.5), ("qubo", 1.0)])
def test_milp_gleich_aufzaehlung_in_allen_vier_zellen(fam, dens):
    for inst in IN.get_instances(IN.ROLE_TUNE, fam, 12, dens, 3):
        r = EX.solve_milp(inst, time_limit=30, checker=lambda s, F, i=inst: CK.check_value(i, s, F))
        emin, _ = EX.enumerate_min(inst)
        assert r["optimal"] and r["F_ok"]
        assert r["F"] == pytest.approx(emin, abs=1e-6)


def test_milp_k3_lp_schranke_ohne_und_mit_festem_spin():
    from scipy.optimize import linprog

    inst = maxcut_inst(3, [(0, 1), (1, 2), (0, 2)])
    r = EX.solve_milp(inst)
    assert r["optimal"] and r["F"] == -1.0  # F = 3 - 2 * 2
    # Handbeispiel: LP-Schranke F = -3 (Schnitt 3), MILP-Optimum F = -1 (Schnitt 2); in der QUBO-Energie E = -Schnitt sind es -3 und -2
    cost = np.array([-2, -2, -2, 2, 2, 2.0])
    Aub = np.zeros((3, 6))
    for k, (i, j) in enumerate([(0, 1), (1, 2), (0, 2)]):
        Aub[k, i] = Aub[k, j] = 1
        Aub[k, 3 + k] = -1
    lp = linprog(cost, A_ub=Aub, b_ub=np.ones(3), bounds=[(0, 1)] * 6, method="highs")
    assert lp.fun == pytest.approx(-3.0)
    fest = linprog(cost, A_ub=Aub, b_ub=np.ones(3), bounds=[(0, 0)] + [(0, 1)] * 5, method="highs")  # x_0 = 0 wie in solve_milp bei h = 0
    assert fest.fun == pytest.approx(-2.0)  # E = -2, also F = -1 = Optimum


def test_milp_randfaelle_ohne_kanten_und_ein_knoten():
    leer = maxcut_inst(5, [])
    r = EX.solve_milp(leer)
    assert r["optimal"] and r["F"] == 0.0
    ein = IN.Inst("ising", 1, np.zeros((1, 1)), np.array([2.0]), 1.0, {})
    r1 = EX.solve_milp(ein)
    assert r1["optimal"] and r1["F"] == -1.0 and EX.enumerate_min(ein) == (-1.0, 1)


def test_milp_mit_feld_findet_beide_vorzeichen():
    inst = IN.Inst("ising", 2, np.array([[0, -2.0], [-2.0, 0]]), np.array([-1.0, 0.5]), 0.0, {})
    r = EX.solve_milp(inst)
    assert r["F"] == pytest.approx(EX.enumerate_min(inst)[0])


def test_node_limit_liefert_status_und_weniger_knoten():
    inst = IN.get_instances(IN.ROLE_EVAL, "maxcut", 20, 0.9, 1)[0]
    r = EX.solve_milp(inst, node_limit=1)
    assert r["nodes"] <= 5 or not r["optimal"]
    r2 = EX.solve_milp(inst, node_limit=None, time_limit=30)
    assert r2["optimal"] and r2["F_ok"]


# ------------------------------------------------------------------ Erzeuger
def test_erzeuger_wiederholbar_und_kantenzahlen():
    a = IN.make_grid(5, 77)
    b = IN.make_grid(5, 77)
    assert np.array_equal(a.A, b.A) and a.m == 2 * 5 * 4 and set(np.unique(a.A)) == {-1.0, 0.0, 1.0}
    r = IN.make_randpm(25, 40, 5)
    assert r.m == 40
    ring = IN.make_ring(25, 40, 5)
    assert ring.m == 40 and (np.abs(ring.A) > 0).sum(axis=1).min() >= 2


def test_qubo_erzeuger_diagonale_nie_null_und_F_gleich_4E():
    inst = IN.make_beasley(8, 0.5, 4)
    assert np.all(inst.meta["diag"] != 0) and np.all(np.abs(inst.meta["diag"]) <= 100)
    rng = np.random.default_rng(1)
    for _ in range(10):
        x = rng.integers(0, 2, 8)
        s = 2.0 * x - 1
        assert inst.F(s[None, :])[0] == pytest.approx(4 * CK.qubo_E_direct(inst.meta["diag"], inst.meta["a"], list(x)))


@pytest.mark.parametrize("cls", ["A", "B", "C", "D"])
def test_frustrationsklassen_F_gleich_direkter_energie(cls):
    inst = IN.make_frust(cls, 12, 99)
    rng = np.random.default_rng(2)
    for _ in range(5):
        s = rng.choice([-1.0, 1.0], size=12)
        assert CK.check_value(inst, s, float(inst.F(s[None, :])[0]))
    if cls == "C":  # Eichung: Grundzustand −Σ|J|
        assert EX.enumerate_min(inst)[0] == -sum(abs(j) for j in inst.meta["J"])
