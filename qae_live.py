"""Live-Rechnungen der App (klein, höchstens etwa 10 s je Klick auf diesem Rechner; die Cloud ist zwei- bis dreimal langsamer, darum gibt es feste Obergrenzen).

Nichts hier hängt an einer Zeitgrenze: HiGHS läuft mit `node_limit` (Knoten), die Heuristiken mit festem Budget. Alle Funktionen sind rein (Zufalls-Seed rein, Ergebnis raus).
"""

from __future__ import annotations

import numpy as np

import qae_anneal as AN
import qae_checker as CK
import qae_exact as EX
import qae_flow as FL
import qae_instances as IN
import qae_planar as PL

NODE_LIMIT = 1000  # Live-Grenze statt Zeitgrenze (gemessen: gleiche Zahl bewiesener Instanzen wie 10 s in den Live-Zellen, siehe data/qae_beweis.json)
LIVE_RUNS = 40
LIVE_MAX_BUDGET = 40000  # c·n Δ-Bewertungen je Lauf höchstens (n ≤ 40 bei c ≤ 1000)
ROLE_LIVE = 7007  # eigene Rolle für die Instanzen der Live-Läufe (weder Abstimm- noch Mess-Seeds)

# Zellen, in denen die Live-Beweisprobe in der Messung (data/qae_beweis.json) schnell genug war: (Familie, Dichte, n)
LIVE_PROOF_CELLS = {("maxcut", 0.1, 20), ("maxcut", 0.1, 30), ("maxcut", 0.9, 20), ("qubo", 0.5, 20), ("qubo", 0.5, 30), ("qubo", 1.0, 20)}


def instance_for(fam: str, dens: float, n: int, seed: int) -> IN.Inst:
    sd = AN.seed_of(ROLE_LIVE, IN.FAM_CODE[fam], n, int(round(dens * 100)), int(seed))
    return IN.make_maxcut(n, dens, sd) if fam == "maxcut" else IN.make_beasley(n, dens, sd)


def can_live_proof(fam, dens, n) -> bool:
    return (fam, float(dens), int(n)) in LIVE_PROOF_CELLS


def can_live_race(n: int, c: int) -> bool:
    return n * c <= LIVE_MAX_BUDGET


def live_proof(fam, dens, n, seed):
    """HiGHS mit node_limit auf einer Instanz: Rückgabe bewiesen?, Knoten, Wandzeit (nur dieser Rechner), Zielwert (vom Prüfer bestätigt), Zahl der Kanten bzw. Koeffizienten."""
    inst = instance_for(fam, dens, n, seed)
    r = EX.solve_milp(inst, node_limit=NODE_LIMIT, checker=lambda s, F: CK.check_value(inst, s, F))
    return {"optimal": bool(r["optimal"]), "nodes": int(r["nodes"]), "wall": float(r["wall"]), "F": float(r["F"]), "F_ok": bool(r["F_ok"]), "pairs": int(inst.m)}


def live_race(fam, dens, n, c, seed, tuned_sa, tuned_tabu, runs=LIVE_RUNS):
    """Ein Rennen auf einer Instanz: SA Standard, SA mit der eingefrorenen Einstellung, Tabu Standard und Tabu mit dem eingefrorenen Faktor, je `runs` Läufe.
    Bezugswert: bewiesenes Optimum (HiGHS, node_limit, vom Prüfer nachgerechnet), sonst bester gefundener Wert aller Läufe (zirkulär)."""
    inst = instance_for(fam, dens, n, seed)
    insts = [inst]
    tag = AN.seed_of(ROLE_LIVE, c, n, int(seed))
    res = {"SA Standard": AN.run_sa(insts, c, AN.STANDARD_SA, runs, tag)[0][0], "SA mit eingefrorener Einstellung": AN.run_sa(insts, c, tuple(tuned_sa), runs, tag)[0][0],
           "Tabu Standard": AN.run_tabu(insts, c, AN.STANDARD_TABU, runs, tag)[0][0], "Tabu mit eingefrorenem Faktor": AN.run_tabu(insts, c, float(tuned_tabu), runs, tag)[0][0]}
    proof = None
    if can_live_proof(fam, dens, n):
        proof = EX.solve_milp(inst, node_limit=NODE_LIMIT, checker=lambda s, F: CK.check_value(inst, s, F))
    best = min(float(v.min()) for v in res.values())
    if proof is not None and proof["optimal"] and proof["F_ok"]:
        ref, kind = float(proof["F"]), "bewiesenes Optimum (HiGHS, " + str(NODE_LIMIT) + " Knoten)"
        assert best >= ref - 1e-6, "Heuristik unter dem bewiesenen Optimum"
    else:
        ref, kind = best, "bester gefundener Wert (zirkulär, kein Beweis)"
    return {"ref": ref, "ref_kind": kind, "runs": runs, "u": AN.skala_u(inst.A, inst.g),
            "success": {k: float(np.mean(v <= ref + 1e-6)) for k, v in res.items()}, "hits": {k: int(np.sum(v <= ref + 1e-6)) for k, v in res.items()}}


def live_grid_nodes(L, other, seed):
    """HiGHS-Knoten (node_limit) auf je 6 Instanzen: ±J-Gitter gegen Vergleichsgraph gleicher Knoten- und Kantenzahl (nur kleines L)."""
    out = {}
    for cls in ("grid", other):
        nodes, proven = [], 0
        for k in range(6):
            sd = AN.seed_of(ROLE_LIVE, 31, L, int(seed), k)
            n, m = L * L, 2 * L * (L - 1)
            inst = IN.make_grid(L, sd) if cls == "grid" else IN.make_randpm(n, m, sd) if cls == "rand" else IN.make_ring(n, m, sd)
            r = EX.solve_milp(inst, node_limit=NODE_LIMIT, checker=lambda s, F, i=inst: CK.check_value(i, s, F))
            nodes.append(int(r["nodes"]))
            proven += int(r["optimal"])
            if cls == "grid":
                dp = PL.grid_ground_energy(inst.A, L)
                assert r["F"] >= dp - 1e-6 and (not r["optimal"] or abs(r["F"] - dp) < 1e-6), "MILP gegen Profil-Dynamik"
        out[cls] = {"nodes_med": float(np.median(nodes)), "nodes": nodes, "proven": proven}
    return out


def live_frust(cls, n, c, seed, runs=LIVE_RUNS):
    """Eine Instanz der Klasse A bis D (n ≤ 40): exakter Wert (A Min-Cut, C analytisch, B und D HiGHS mit node_limit), SA Standard mit `runs` Läufen."""
    inst = IN.make_frust(cls, n, AN.seed_of(ROLE_LIVE, 90, n, int(seed), ord(cls)))
    exact_kind, exact = None, None
    if cls == "A":
        exact, exact_kind = FL.flow_min_ferro(n, inst.meta["edges"], inst.meta["J"], inst.meta["h"]), "Min-Cut (exakt, polynomial)"
    elif cls == "C":
        exact, exact_kind = -float(sum(abs(j) for j in inst.meta["J"])), "−Σ|J| (Eichung, exakt)"
    r = EX.solve_milp(inst, node_limit=NODE_LIMIT, checker=lambda s, F: CK.check_value(inst, s, F))
    best_sa = AN.run_sa([inst], c, AN.STANDARD_SA, runs, AN.seed_of(ROLE_LIVE, 91, c, int(seed)))[0][0]
    if exact is None:
        if r["optimal"]:
            exact, exact_kind = float(r["F"]), f"HiGHS bewiesen ({NODE_LIMIT} Knoten)"
        else:
            exact, exact_kind = min(float(r["F"]), float(best_sa.min())), "bester gefundener (HiGHS nicht bewiesen, zirkulär)"
    else:
        assert float(r["F"]) >= exact - 1e-6 and (not r["optimal"] or abs(r["F"] - exact) < 1e-6), "HiGHS gegen exakten Wert"
        assert float(best_sa.min()) >= exact - 1e-6
    return {"exact": float(exact), "exact_kind": exact_kind, "milp_optimal": bool(r["optimal"]), "milp_nodes": int(r["nodes"]), "sa_success": float(np.mean(best_sa <= exact + 1e-6)),
            "runs": runs, "edges": len(inst.meta["edges"])}


def live_persist(fam, dens, n, seed):
    """Aufzählung aller 2^n Belegungen (n ≤ 20) und Roof Duality: starke und schwache Menge gegen die Grundzustände geprüft."""
    sd = AN.seed_of(ROLE_LIVE, 95, IN.FAM_CODE[fam], n, int(round(dens * 100)), int(seed))
    inst = IN.make_maxcut(n, dens, sd) if fam == "maxcut" else IN.make_beasley(n, dens, sd)
    Q, c = FL.qubo_of(inst)
    L, strong, weak = FL.roof_duality(Q, c)
    E = FL.to_E(inst, EX.enumerate_energies(inst))
    emin = float(E.min())
    gs = np.flatnonzero(E <= emin + 1e-9)
    strong_ok = all(bool(np.all(((gs >> i) & 1) == 1 - v)) for i, v in strong.items())
    ok = np.ones(len(gs), dtype=bool)
    for i, v in weak.items():
        ok &= ((gs >> i) & 1) == 1 - v
    return {"n": n, "bound": float(L), "emin": emin, "ground_states": int(len(gs)), "strong": {int(i): int(v) for i, v in strong.items()}, "weak": {int(i): int(v) for i, v in weak.items()},
            "strong_ok": bool(strong_ok), "weak_ok": bool(ok.any())}
