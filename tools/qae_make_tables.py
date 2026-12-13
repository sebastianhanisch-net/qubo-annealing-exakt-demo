"""Erzeugerskript der eingefrorenen Messtabellen (data/qae_*.json) der Demo „Annealing gegen exakt“.

Aufruf (Ordner der Demo, eigenes Python des Test-venv, `< /dev/null`):
    <PY> -X utf8 -B tools/qae_make_tables.py <Abschnitt>            # rechnet neu und schreibt data/qae_<Abschnitt>.json
    <PY> -X utf8 -B tools/qae_make_tables.py <Abschnitt> --check    # rechnet eine kleine Stichprobe neu und vergleicht sie mit der Datei (Band, kein Neubau)
    <PY> -X utf8 -B tools/qae_make_tables.py --check                # alle Abschnitte
Abschnitte (Reihenfolge): beweis, tabelle (braucht beweis), zwischen (braucht beweis, tabelle), skala, gitter, frust, persistenz, landschaft.
Ein Rechenprozess, OMP_NUM_THREADS=1; HiGHS in scipy.optimize.milp (Standardeinstellung, ein Faden, mip_rel_gap = 0).

VOR DEM LAUF FESTGELEGTE REGELN (nicht nach dem Ergebnis geändert)
 * Seeds: Abstimmung ab 9000 (ROLE_TUNE = 9001), Messung ab 100000 (ROLE_EVAL = 100001), nie dieselben. 6 Messinstanzen je Zelle, 8 Abstimminstanzen.
 * Bezugswert: von HiGHS als optimal gemeldetes Optimum (Status optimal; Zielwert vom eigenen Prüfer nachgerechnet), sonst „bester gefundener“ aller Läufe und der Zwischenlösung (zirkulär, so benannt).
   Beim Gitter ist der Bezugswert die Profil-Dynamik (beweisbar, unabhängig vom MILP).
 * Verdikt je Differenz: t-Regel mit t = 2,571 (6 Instanzen): besser / schlechter / gleich / unentschieden (qae_evaluation.verdict_diff).
 * Erfolg = Anteil der Läufe je Instanz, die den Bezugswert erreichen; Mittel ± Standardfehler über die 6 Instanzen.
 * Prüfungen (jede Abweichung bricht den Lauf ab): MILP-Wert gleich unabhängigem Prüfer; kein Heuristik-Lauf unter dem bewiesenen Optimum; Profil-Dynamik gleich Aufzählung (L = 4, 5);
   Min-Cut gleich Aufzählung (n = 16); feste Variablen der Persistenz gleich Aufzählung.
 * Zähleinheiten: Δ-Bewertungen (SA: Vorschläge; Tabu: n je Iteration), Knoten (MILP). Wandzeiten nur „diese Implementierung auf diesem Rechner“, als Band.
 * Raster: 36 SA-Paare (qae_anneal.SA_GRID), Tabu-Faktoren {0,03; 0,1; 0,2; 0,3; 0,5}; Standard SA (1,0; 0,1), Standard Tabu 0,2.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import qae_anneal as AN  # noqa: E402
import qae_checker as CK  # noqa: E402
import qae_evaluation as EV  # noqa: E402
import qae_exact as EX  # noqa: E402
import qae_flow as FL  # noqa: E402
import qae_instances as IN  # noqa: E402
import qae_planar as PL  # noqa: E402
import qae_tune as TU  # noqa: E402

DATA = ROOT / "data"
CELLS = [("maxcut", 0.1), ("maxcut", 0.9), ("qubo", 0.5), ("qubo", 1.0)]
NS = {("maxcut", 0.1): [20, 30, 40, 60], ("maxcut", 0.9): [20, 24, 27, 30, 40, 60], ("qubo", 0.5): [20, 30, 40, 60], ("qubo", 1.0): [20, 30, 40, 60]}
HEUR_NS = [30, 20, 40, 60]  # n = 30 zuerst: von dort werden die Einstellungen übertragen
K_E, RUNS_E = 6, 40
K_T, RUNS_T = 8, 12
TL_E, TL_T = 10.0, 3.0
NODE_LIMIT = 1000
LIVE_CELLS = [("maxcut", 0.1, 20), ("maxcut", 0.1, 30), ("maxcut", 0.9, 20), ("qubo", 0.5, 20), ("qubo", 0.5, 30), ("qubo", 1.0, 20)]
C_LIST = AN.C_LIST


def key_of(fam, dens, n):
    return f"{fam}|{dens}|{n}"


def jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def meta():
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.system(),
            "erzeugt": time.strftime("%Y-%m-%d"), "OMP_NUM_THREADS": "1"}


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    obj["meta"] = meta()
    (DATA / f"qae_{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=jd), encoding="utf-8")


def load(name):
    return json.loads((DATA / f"qae_{name}.json").read_text(encoding="utf-8"))


def log(*a):
    print(*a, flush=True)


class Counter:
    def __init__(self):
        self.n = 0
        self.bad = 0

    def check(self, ok, text):
        self.n += 1
        if not ok:
            self.bad += 1
            log("FEHLER:", text)
            raise SystemExit(f"Prüfung verletzt: {text}")


def milp_row(inst, ck, **kw):
    r = EX.solve_milp(inst, checker=lambda s, F: CK.check_value(inst, s, F), **kw)
    ck.check(r["F_ok"], f"MILP-Wert gleich Prüfer ({inst.fam} n={inst.n})")
    return {"F": r["F"], "optimal": bool(r["optimal"]), "nodes": r["nodes"], "wall": r["wall"], "status": r["status"]}


# ------------------------------------------------------------------------------------------------------------------------------ beweis
def section_beweis():
    ck = Counter()
    out = {"K": K_E, "time_limit": TL_E, "node_limit": NODE_LIMIT, "cells": {}, "live": {}}
    for fam, dens in CELLS:
        for n in NS[(fam, dens)]:
            insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
            rows = [milp_row(i, ck, time_limit=TL_E) for i in insts]
            w = np.array([r["wall"] for r in rows])
            nd = np.array([r["nodes"] for r in rows])
            k = int(sum(r["optimal"] for r in rows))
            out["cells"][key_of(fam, dens, n)] = {"proven": k, "wall_med": float(np.median(w)), "wall_min": float(w.min()), "wall_max": float(w.max()),
                                                  "nodes_med": int(np.median(nd)), "nodes_max_proven": int(max([r["nodes"] for r in rows if r["optimal"]], default=0)), "inst": rows}
            log(f"{key_of(fam, dens, n)}: bewiesen {k}/{K_E}; Median {np.median(w):.2f} s; Knoten {nd.tolist()}")
            save("beweis", out)
    for fam, dens, n in LIVE_CELLS:
        insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
        rows = [milp_row(i, ck, node_limit=NODE_LIMIT) for i in insts]
        ref = out["cells"][key_of(fam, dens, n)]
        k = int(sum(r["optimal"] for r in rows))
        out["live"][key_of(fam, dens, n)] = {"proven_node_limit": k, "proven_time_limit": ref["proven"], "wall_max": float(max(r["wall"] for r in rows)),
                                            "wall_med": float(np.median([r["wall"] for r in rows])), "nodes_max": int(max(r["nodes"] for r in rows))}
        log(f"live {key_of(fam, dens, n)}: node_limit {NODE_LIMIT}: bewiesen {k}/{K_E} (10 s: {ref['proven']})")
        save("beweis", out)
    out["checks"] = ck.n
    save("beweis", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ tabelle
def ms(v):
    m, s = EV.mean_se(v)
    return [m, s]


def section_tabelle(only=None):
    bw = load("beweis")
    ck = Counter()
    out = {"K": K_E, "runs": RUNS_E, "K_tune": K_T, "runs_tune": RUNS_T, "cs": C_LIST, "grid_size": len(AN.SA_GRID), "cells": {}}
    for fam, dens in CELLS:
        transfer = None
        for n in HEUR_NS:
            if only and (fam, dens, n) not in only:
                continue
            t_start = time.perf_counter()
            tinsts = IN.get_instances(IN.ROLE_TUNE, fam, n, dens, K_T)
            tex = [milp_row(i, ck, time_limit=TL_T) for i in tinsts]
            fref0 = np.array([e["F"] for e in tex])
            tuned = TU.tune_cell(tinsts, fref0, C_LIST, AN.SA_GRID, AN.TABU_F, RUNS_T, IN.ROLE_TUNE, n * 1000 + int(round(dens * 100)))
            if n == 30:
                transfer = tuned
            insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
            bc = bw["cells"][key_of(fam, dens, n)]
            fm = np.array([r["F"] for r in bc["inst"]])
            proven = np.array([r["optimal"] for r in bc["inst"]])
            runs = {}
            for c in C_LIST:
                tag = AN.seed_of(IN.ROLE_EVAL, c, n, int(round(dens * 100)), 7)
                runs[("sa_std", c)] = AN.run_sa(insts, c, AN.STANDARD_SA, RUNS_E, tag)[0]
                runs[("sa_tun", c)] = AN.run_sa(insts, c, tuned[c]["sa"], RUNS_E, tag)[0]
                if n != 30 and transfer is not None:
                    runs[("sa_tra", c)] = AN.run_sa(insts, c, transfer[c]["sa"], RUNS_E, tag)[0]
                runs[("tb_tun", c)] = AN.run_tabu(insts, c, tuned[c]["tabu"], RUNS_E, tag)[0]
                runs[("tb_std", c)] = AN.run_tabu(insts, c, AN.STANDARD_TABU, RUNS_E, tag)[0]
            fbest = fm.copy()
            for v in runs.values():
                fbest = np.minimum(fbest, v.min(axis=1))
            ref = np.where(proven, fm, fbest)
            for v in runs.values():
                ck.check(bool(np.all(v >= np.where(proven, fm, -np.inf)[:, None] - 1e-6)), f"{key_of(fam, dens, n)}: Lauf unter bewiesenem Optimum")
            improved = int(np.sum((~proven) & (fbest < fm - 1e-6)))
            cell = {"proven": int(proven.sum()), "improved_unproven": improved, "unproven": int((~proven).sum()),
                    "tune": {str(c): {"sa": list(tuned[c]["sa"]), "sa_p": tuned[c]["sa_p"], "sa_edge": list(tuned[c]["sa_edge"]), "tabu": tuned[c]["tabu"], "tabu_p": tuned[c]["tabu_p"]} for c in C_LIST},
                    "rows": {}, "tts": {}}
            if n != 30:
                cell["transfer_from_30"] = {str(c): list(transfer[c]["sa"]) for c in C_LIST}
            for c in C_LIST:
                row = {}
                succ = {}
                for name in ("sa_std", "sa_tun", "sa_tra", "tb_tun", "tb_std"):
                    if (name, c) in runs:
                        succ[name] = AN.success(runs[(name, c)], ref)
                        row[name] = ms(succ[name])
                        row[name + "_inst"] = succ[name].tolist()
                d = ms(succ["sa_tun"] - succ["sa_std"])
                row["diff_tun_std"] = d + [EV.verdict_diff(*d)]
                if "sa_tra" in succ:
                    d2 = ms(succ["sa_tra"] - succ["sa_std"])
                    row["diff_tra_std"] = d2 + [EV.verdict_diff(*d2)]
                    d3 = ms(succ["sa_tun"] - succ["sa_tra"])
                    row["diff_tun_tra"] = d3 + [EV.verdict_diff(*d3)]
                dt = ms(succ["tb_tun"] - succ["tb_std"])
                row["diff_tabu_tun_std"] = dt + [EV.verdict_diff(*dt)]
                cell["rows"][str(c)] = row
            for name in ("sa_tun", "tb_tun"):
                tt = []
                for r in range(K_E):
                    best = math.inf
                    for c in C_LIST:
                        p = float(AN.success(runs[(name, c)], ref)[r])
                        best = min(best, AN.tts99(p, c * n))
                    tt.append(best)
                cell["tts"][name] = float(np.median(tt))
            out["cells"][key_of(fam, dens, n)] = cell
            save("tabelle", out)
            log(f"{key_of(fam, dens, n)}: bewiesen {cell['proven']}/{K_E}; SA c=300 Standard {cell['rows']['300']['sa_std'][0]:.3f} abgestimmt {cell['rows']['300']['sa_tun'][0]:.3f} "
                f"Tabu {cell['rows']['300']['tb_tun'][0]:.3f}; {time.perf_counter() - t_start:.0f} s")
    out["checks"] = ck.n
    save("tabelle", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ zwischen
def section_zwischen():
    """Anteil EINZELNER Läufe (c = 300), die strikt besser sind als die Zwischenlösung von HiGHS nach 10 s (nur Zellen mit mindestens einer unbewiesenen Instanz)."""
    bw = load("beweis")
    tb = load("tabelle")
    ck = Counter()
    out = {"c": 300, "runs": RUNS_E, "cells": {}}
    for fam, dens in CELLS:
        for n in HEUR_NS:
            kk = key_of(fam, dens, n)
            bc = bw["cells"][kk]
            if bc["proven"] == K_E:
                continue
            insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
            fm = np.array([r["F"] for r in bc["inst"]])
            pv = np.array([r["optimal"] for r in bc["inst"]])
            tun = tb["cells"][kk]["tune"]["300"]
            tag = AN.seed_of(IN.ROLE_EVAL, 300, n, int(round(dens * 100)), 9)
            res = {"SA Standard": AN.run_sa(insts, 300, AN.STANDARD_SA, RUNS_E, tag)[0], "SA abgestimmt": AN.run_sa(insts, 300, tuple(tun["sa"]), RUNS_E, tag)[0],
                   "Tabu abgestimmt": AN.run_tabu(insts, 300, tun["tabu"], RUNS_E, tag)[0]}
            cell = {"proven": bc["proven"], "rows": {}}
            for name, v in res.items():
                for k in range(K_E):
                    if pv[k]:
                        ck.check(bool(np.all(v[k] >= fm[k] - 1e-6)), f"{kk}: Lauf unter bewiesenem Optimum")
                better = np.mean(v < fm[:, None] - 1e-6, axis=1)
                equal = np.mean(np.abs(v - fm[:, None]) <= 1e-6, axis=1)
                cell["rows"][name] = {"strict_better_inst": better.tolist(), "min": float(better.min()), "mean": float(better.mean()), "equal_mean": float(equal.mean()),
                                      "inst_proven": pv.tolist()}
            out["cells"][kk] = cell
            log(f"{kk}: bewiesen {bc['proven']}/{K_E}; " + "; ".join(f"{k}: Minimum {v['min']:.3f}" for k, v in cell["rows"].items()))
            save("zwischen", out)
    out["checks"] = ck.n
    save("zwischen", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ skala
def section_skala():
    out = {"maxcut": {}, "deg": {}}
    for dens in (0.1, 0.9):
        for n in (30, 60):
            insts = IN.get_instances(IN.ROLE_EVAL, "maxcut", n, dens, K_E)
            u = float(np.mean([AN.skala_u(i.A, i.g) for i in insts]))
            out["maxcut"][f"{dens}|{n}"] = {"u": u, "p_acc_T0": math.exp(-2 / (1.0 * u)), "p_acc_Tend": math.exp(-2 / (0.1 * u))}
            log(f"Max-Cut {dens} n={n}: u {u:.2f}, Annahme von ΔF = +2 bei Tend {math.exp(-2 / (0.1 * u)):.5f}")
    share = []
    for k in range(200):
        inst = IN.make_randpm(100, 180, AN.seed_of(IN.ROLE_EVAL, 77, k))
        deg = (np.abs(inst.A) > 0).sum(axis=1)
        assert deg.sum() == 360
        share.append(float(np.mean(deg <= 1)))
    out["deg"] = {"share_deg_le1_mean": float(np.mean(share)), "min": min(share), "max": max(share), "poisson": math.exp(-3.6) * (1 + 3.6), "instances": 200}
    log(f"Zufallsgraph 100 Knoten, 180 Kanten: Anteil Grad ≤ 1: {np.mean(share):.3f}")
    save("skala", out)


# ------------------------------------------------------------------------------------------------------------------------------ gitter
def section_gitter():
    ck = Counter()
    for k in range(4):
        g = IN.make_grid(4, AN.seed_of(98, k))
        ck.check(abs(PL.grid_ground_energy(g.A, 4) - EX.enumerate_min(g)[0]) < 1e-9, "Profil-Dynamik gleich Aufzählung (L = 4)")
    for k in range(3):
        g = IN.make_grid(5, AN.seed_of(97, k))
        ck.check(abs(PL.grid_ground_energy(g.A, 5) - EX.enumerate_min(g)[0]) < 1e-9, "Profil-Dynamik gleich Aufzählung (L = 5)")
    out = {"K": K_E, "runs": RUNS_E, "cs": C_LIST, "cells": {}}
    for L in (6, 8, 10, 12):
        for cls in ("grid", "rand", "ring"):
            insts = IN.get_graph_instances(IN.ROLE_EVAL, cls, L, K_E)
            n, m = L * L, 2 * L * (L - 1)
            for i in insts:
                ck.check(i.m == m, f"{cls} L={L}: {m} Kanten")
            deg = np.array([(np.abs(i.A) > 0).sum(axis=1) for i in insts])
            ex = [milp_row(i, ck, time_limit=TL_E) for i in insts]
            fm = np.array([e["F"] for e in ex])
            pv = np.array([e["optimal"] for e in ex])
            runs = {}
            for c in C_LIST:
                tag = AN.seed_of(IN.ROLE_EVAL, 32, c, {"grid": 1, "rand": 2, "ring": 3}[cls], L)
                runs[("SA", c)] = AN.run_sa(insts, c, AN.STANDARD_SA, RUNS_E, tag)[0]
                runs[("Tabu", c)] = AN.run_tabu(insts, c, AN.STANDARD_TABU, RUNS_E, tag)[0]
            if cls == "grid":
                ref = np.array([PL.grid_ground_energy(i.A, L) for i in insts])
                for k in range(K_E):
                    ck.check(fm[k] >= ref[k] - 1e-6, f"Gitter L={L}: MILP nie unter Profil-Dynamik")
                    if pv[k]:
                        ck.check(abs(fm[k] - ref[k]) < 1e-6, f"Gitter L={L}: bewiesener MILP-Wert gleich Profil-Dynamik")
                kind = "Profil-Dynamik"
            else:
                fb = fm.copy()
                for v in runs.values():
                    fb = np.minimum(fb, v.min(axis=1))
                for k in range(K_E):
                    if pv[k]:
                        ck.check(abs(fb[k] - fm[k]) < 1e-6, f"{cls} L={L}: Heuristik besser als bewiesen")
                ref = np.where(pv, fm, fb)
                kind = "bewiesen, sonst bester gefundener"
            for key, v in runs.items():
                ck.check(bool(np.all(v >= ref[:, None] - 1e-6)) or cls != "grid", f"{cls} L={L} {key}: Lauf unter dem Bezugswert")
            nd = np.array([e["nodes"] for e in ex])
            cell = {"n": n, "m": m, "deg_mean": float(deg.mean()), "deg_le1": float(np.mean(deg <= 1)), "deg_min": int(deg.min()), "proven": int(pv.sum()), "nodes_med": int(np.median(nd)),
                    "nodes": nd.tolist(), "wall_med": float(np.median([e["wall"] for e in ex])), "ref_kind": kind, "rows": {}}
            for (meth, c), v in runs.items():
                s = AN.success(v, ref)
                cell["rows"][f"{meth}|{c}"] = ms(s) + [s.tolist()]
            out["cells"][f"{cls}|{L}"] = cell
            log(f"{cls} L={L}: bewiesen {cell['proven']}/{K_E}, Median Knoten {cell['nodes_med']}; SA c=3000 {cell['rows']['SA|3000'][0]:.3f}")
            save("gitter", out)
    # Verdikte Gitter minus Klasse (t-Regel)
    out["verdicts"] = {}
    for L in (6, 8, 10, 12):
        for other in ("rand", "ring"):
            for meth in ("SA", "Tabu"):
                for c in C_LIST:
                    g = np.array(out["cells"][f"grid|{L}"]["rows"][f"{meth}|{c}"][2])
                    o = np.array(out["cells"][f"{other}|{L}"]["rows"][f"{meth}|{c}"][2])
                    d, s = EV.diff_se(g, o)
                    out["verdicts"][f"{L}|{other}|{meth}|{c}"] = [d, s, EV.verdict_grid(d, s)]
    out["checks"] = ck.n
    save("gitter", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ frust
FR_CODE = {"A": 1, "B": 2, "C": 3, "D": 4}


def frust_exact(inst):
    cls = inst.meta["cls"]
    if cls == "A":
        reps = []
        v = None
        for _ in range(5):
            t0 = time.perf_counter()
            v = FL.flow_min_ferro(inst.n, inst.meta["edges"], inst.meta["J"], inst.meta["h"])
            reps.append(time.perf_counter() - t0)
        return v, float(np.median(reps))
    if cls == "C":
        return -float(sum(abs(j) for j in inst.meta["J"])), 0.0
    return None, 0.0


def section_frust():
    ck = Counter()
    for cls in "ABCD":
        for k in range(4):
            inst = IN.make_frust(cls, 16, AN.seed_of(77, FR_CODE[cls], k))
            emin = EX.enumerate_min(inst)[0]
            v, _ = frust_exact(inst)
            if v is not None:
                ck.check(abs(v - emin) < 1e-9, f"{cls}: exakter Wert gleich Aufzählung")
            r = EX.solve_milp(inst, time_limit=10)
            ck.check(r["optimal"] and abs(r["F"] - emin) < 1e-9, f"{cls}: MILP gleich Aufzählung")
    out = {"K": K_E, "runs": RUNS_E, "cs": C_LIST, "cells": {}}
    for n in (40, 64):
        for cls in "ABCD":
            insts = [IN.make_frust(cls, n, AN.seed_of(IN.ROLE_EVAL, FR_CODE[cls], n, k)) for k in range(K_E)]
            ex = [milp_row(i, ck, time_limit=TL_E) for i in insts]
            fm = np.array([e["F"] for e in ex])
            pv = np.array([e["optimal"] for e in ex])
            exact, tcut = [], []
            for i in insts:
                v, t = frust_exact(i)
                exact.append(v)
                tcut.append(t)
            runs = {c: AN.run_sa(insts, c, AN.STANDARD_SA, RUNS_E, AN.seed_of(IN.ROLE_EVAL, c, n, FR_CODE[cls], 3))[0] for c in C_LIST}
            if cls in "AC":
                ref = np.array(exact)
                kind = "Min-Cut" if cls == "A" else "analytisch −Σ|J|"
                for k in range(K_E):
                    ck.check(fm[k] >= ref[k] - 1e-6, f"{cls} n={n}: MILP nie unter dem exakten Wert")
                    if pv[k]:
                        ck.check(abs(fm[k] - ref[k]) < 1e-6, f"{cls} n={n}: exakter Wert gleich bewiesenem MILP-Wert")
            else:
                fb = fm.copy()
                for v in runs.values():
                    fb = np.minimum(fb, v.min(axis=1))
                ck.check(int(np.sum(pv & (fb < fm - 1e-6))) == 0, f"{cls} n={n}: Heuristik besser als bewiesen")
                ref = np.where(pv, fm, fb)
                kind = "bewiesen (MILP), sonst bester gefundener"
            for v in runs.values():
                ck.check(bool(np.all(v >= ref[:, None] - 1e-6)) or cls in "BD", f"{cls} n={n}: SA nie unter dem exakten Wert")
            cell = {"kind": kind, "proven": int(pv.sum()), "milp_wall_med_ms": float(np.median([e["wall"] for e in ex]) * 1000), "cut_ms_med": float(np.median(tcut) * 1000) if cls == "A" else None, "rows": {}}
            for c in C_LIST:
                s = AN.success(runs[c], ref)
                cell["rows"][str(c)] = ms(s) + [s.tolist()]
            out["cells"][f"{cls}|{n}"] = cell
            log(f"{cls} n={n}: {kind}; MILP bewiesen {cell['proven']}/{K_E}; SA Standard c=3000 {cell['rows']['3000'][0]:.3f}; Min-Cut {cell['cut_ms_med']} ms, MILP {cell['milp_wall_med_ms']:.1f} ms")
            save("frust", out)
    out["checks"] = ck.n
    save("frust", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ persistenz
def make_beasley_diagprob(n, d, seed):
    """Zufalls-QUBO aus Stück 1 (`qae_model.zufalls_qubo`): auch die Diagonale ist nur mit Wahrscheinlichkeit d besetzt (kann also 0 sein), Beträge 1 bis 100."""
    import qae_model as M
    from qae_rng import SplitMix64

    return IN.inst_from_qubo(M.zufalls_qubo(SplitMix64(seed), n, d, 100), seed)


def persist_cell(insts, ck, n):
    fr_s, fr_w, sharp, strong_ok, weak_ok = [], [], 0, 0, 0
    for inst in insts:
        Q, c = FL.qubo_of(inst)
        L, strong, weak = FL.roof_duality(Q, c)
        E = FL.to_E(inst, EX.enumerate_energies(inst))
        emin = float(E.min())
        gs = np.flatnonzero(E <= emin + 1e-9)
        ck.check(L <= emin + 1e-9, f"Schranke {L} ≤ Minimum {emin}")
        sharp += int(abs(L - emin) < 1e-9)
        for i, v in strong.items():
            ck.check(bool(np.all(((gs >> i) & 1) == 1 - v)), "starke Menge: feste Variable in allen Grundzuständen gleich")
        ck.check(set(strong.items()) <= set(weak.items()), "starke Menge in schwacher enthalten")
        ok = np.ones(len(gs), dtype=bool)
        for i, v in weak.items():
            ok &= ((gs >> i) & 1) == 1 - v
        ck.check(bool(ok.any()), "schwache Menge: mindestens ein Grundzustand stimmt mit allen festen Werten überein")
        strong_ok += 1
        fr_s.append(len(strong) / n)
        fr_w.append(len(weak) / n)
    return fr_s, fr_w, sharp


def section_persistenz():
    ck = Counter()
    out = {"n": 20, "instances": 20, "cells": {}, "generator": {}}
    cells = [("qubo", 0.1), ("qubo", 0.3), ("qubo", 0.5), ("qubo", 1.0), ("maxcut", 0.1), ("maxcut", 0.5), ("maxcut", 0.9)]
    for fam, dens in cells:
        insts = IN.get_instances(IN.ROLE_EVAL, fam, 20, dens, 20, start=700)
        fs, fw, sharp = persist_cell(insts, ck, 20)
        out["cells"][f"{fam}|{dens}"] = {"strong": ms(fs), "weak": ms(fw), "strong_inst": fs, "weak_inst": fw, "no_strong": int(sum(1 for v in fs if v == 0)),
                                         "no_weak": int(sum(1 for v in fw if v == 0)), "sharp": sharp}
        log(f"{fam} {dens}: stark {np.mean(fs):.3f}, schwach {np.mean(fw):.3f}")
        save("persistenz", out)
    for dens in (0.1, 0.3):
        a = IN.get_instances(IN.ROLE_EVAL, "qubo", 20, dens, 40, start=900)
        b = [make_beasley_diagprob(20, dens, AN.seed_of(IN.ROLE_EVAL, 55, int(round(dens * 100)), k)) for k in range(40)]
        sa_, _, _ = persist_cell(a, ck, 20)
        sb_, _, _ = persist_cell(b, ck, 20)
        out["generator"][str(dens)] = {"diag_nonzero": ms(sa_), "diag_prob": ms(sb_), "instances": 40}
        log(f"Erzeuger-Vergleich Dichte {dens}: Diagonale ≠ 0: {np.mean(sa_):.3f}; Diagonale mit Wahrscheinlichkeit d: {np.mean(sb_):.3f}")
        save("persistenz", out)
    out["checks"] = ck.n
    save("persistenz", out)
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


# ------------------------------------------------------------------------------------------------------------------------------ landschaft
def section_landschaft():
    from scipy.stats import spearmanr

    import qae_landscape as LS

    ck = Counter()
    NK = {12: 10, 16: 8, 20: 4}
    HEUR_C = [30, 100]
    out = {"nk": NK, "heur_c": HEUR_C, "rows": [], "spearman": {}}
    data = []
    for fam, dens in CELLS:
        tinsts = IN.get_instances(IN.ROLE_TUNE, fam, 16, dens, 4)
        fref = np.array([EX.enumerate_energies(i).min() for i in tinsts])
        tuned = {c: TU.tune_cell(tinsts, fref, [c], AN.SA_GRID, AN.TABU_F, 12, IN.ROLE_TUNE, 16000 + int(round(dens * 100)) + 77)[c] for c in HEUR_C}
        for n, K in NK.items():
            insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K, start=500)
            rows = []
            for inst in insts:
                E = EX.enumerate_energies(inst)
                R = LS.landscape(E, n)
                ck.check(abs(R["p_end_min"] - 1.0) < 1e-6, f"{fam} {dens} n={n}: Abstiegsmasse summiert sich zu 1")
                if fam == "maxcut":
                    R["strict_min_classes"], R["n_ground_classes"] = R["strict_min"] // 2, R["n_ground"] // 2
                else:
                    R["strict_min_classes"], R["n_ground_classes"] = R["strict_min"], R["n_ground"]
                R["emin"] = float(E.min())
                if n <= 16:
                    r = EX.solve_milp(inst, time_limit=10)
                    ck.check(r["optimal"] and abs(r["F"] - R["emin"]) < 1e-6, f"{fam} n={n}: MILP gleich Aufzählung")
                rows.append(R)
            fr = np.array([r["emin"] for r in rows])
            for c in HEUR_C:
                tag = AN.seed_of(IN.ROLE_EVAL, c, n, int(round(dens * 100)), 9)
                sa = AN.run_sa(insts, c, tuned[c]["sa"], 40, tag)[0]
                tb = AN.run_tabu(insts, c, tuned[c]["tabu"], 40, tag)[0]
                for r, a, b in zip(rows, AN.success(sa, fr), AN.success(tb, fr)):
                    r[f"sa_p_c{c}"], r[f"tabu_p_c{c}"] = float(a), float(b)
            for r in rows:
                r.update({"fam": fam, "dens": dens, "n": n})
                data.append(r)
            log(f"{fam} {dens} n={n}: strikte Minima {np.mean([r['strict_min_classes'] for r in rows]):.1f}, P(Abstieg im Optimum) {np.mean([r['p_ground'] for r in rows]):.4f}, SA c=30 {np.mean([r['sa_p_c30'] for r in rows]):.3f}")
            out["rows"] = data
            save("landschaft", out)
    rho_p, rho_m, cells_rho = [], [], {}
    for fam, dens in CELLS:
        for n in NK:
            rr = [r for r in data if r["fam"] == fam and r["dens"] == dens and r["n"] == n]
            y = np.array([r["sa_p_c30"] for r in rr])
            if len(rr) < 4 or np.ptp(y) < 1e-12:
                cells_rho[f"{fam}|{dens}|{n}"] = None
                continue
            xp = np.array([r["p_ground"] for r in rr])
            xm = np.array([r["strict_min_classes"] for r in rr])
            a = float(spearmanr(xp, y).statistic) if np.ptp(xp) > 1e-12 else None
            b = float(spearmanr(xm, y).statistic) if np.ptp(xm) > 1e-12 else None
            cells_rho[f"{fam}|{dens}|{n}"] = {"rho_p": a, "rho_strict": b}
            if a is not None:
                rho_p.append(a)
            if b is not None:
                rho_m.append(b)
    out["spearman"] = {"cells": cells_rho, "median_p": float(np.median(rho_p)) if rho_p else None, "n_p": len(rho_p), "pos_p": int(sum(r > 0 for r in rho_p)),
                       "median_strict": float(np.median(rho_m)) if rho_m else None}
    out["checks"] = ck.n
    save("landschaft", out)
    log(f"Spearman: Median {out['spearman']['median_p']}, positiv {out['spearman']['pos_p']} von {len(rho_p)}")
    log(f"GESAMT: {ck.n} Prüfungen, {ck.bad} Fehler")


SECTIONS = {"beweis": section_beweis, "tabelle": section_tabelle, "zwischen": section_zwischen, "skala": section_skala, "gitter": section_gitter,
            "frust": section_frust, "persistenz": section_persistenz, "landschaft": section_landschaft}


# ------------------------------------------------------------------------------------------------------------------------------ --check
def check_sections(names):
    """Rechnet kleine Stichproben neu und vergleicht sie mit data/*.json (Band, kein Neubau). Gibt die Zahl der Abweichungen zurück."""
    bad = 0
    ck = Counter()
    for name in names:
        js = load(name)
        if name == "beweis":
            for fam, dens, n in [("maxcut", 0.1, 20), ("qubo", 0.5, 20)]:
                insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
                for inst, row in zip(insts, js["cells"][key_of(fam, dens, n)]["inst"]):
                    r = milp_row(inst, ck, time_limit=TL_E)
                    if not (abs(r["F"] - row["F"]) < 1e-6 and r["optimal"] == row["optimal"]):
                        bad += 1
                        log(f"ABWEICHUNG beweis {fam} {dens} {n}")
        elif name == "tabelle":
            for fam, dens, n in [("maxcut", 0.9, 20), ("qubo", 0.5, 20)]:
                cell = js["cells"][key_of(fam, dens, n)]
                insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, K_E)
                bw = load("beweis")["cells"][key_of(fam, dens, n)]
                fm = np.array([r["F"] for r in bw["inst"]])
                pv = np.array([r["optimal"] for r in bw["inst"]])
                c = 300
                tag = AN.seed_of(IN.ROLE_EVAL, c, n, int(round(dens * 100)), 7)
                v = AN.run_sa(insts, c, AN.STANDARD_SA, RUNS_E, tag)[0]
                # Bezugswert: bewiesen, sonst bester Wert der gespeicherten Erfolge ist nicht rekonstruierbar: hier nur bewiesene Instanzen vergleichen
                if pv.all():
                    new = float(AN.success(v, fm).mean())
                    old = cell["rows"][str(c)]["sa_std"][0]
                    if abs(new - old) > 0.06:
                        bad += 1
                        log(f"ABWEICHUNG tabelle {fam} {dens} {n}: neu {new:.3f}, Datei {old:.3f}")
        elif name == "gitter":
            for L in (6,):
                insts = IN.get_graph_instances(IN.ROLE_EVAL, "grid", L, K_E)
                ref = np.array([PL.grid_ground_energy(i.A, L) for i in insts])
                tag = AN.seed_of(IN.ROLE_EVAL, 32, 300, 1, L)
                v = AN.run_sa(insts, 300, AN.STANDARD_SA, RUNS_E, tag)[0]
                new = float(AN.success(v, ref).mean())
                old = js["cells"][f"grid|{L}"]["rows"]["SA|300"][0]
                if abs(new - old) > 0.06:
                    bad += 1
                    log(f"ABWEICHUNG gitter L={L}: neu {new:.3f}, Datei {old:.3f}")
        elif name == "frust":
            insts = [IN.make_frust("A", 40, AN.seed_of(IN.ROLE_EVAL, FR_CODE["A"], 40, k)) for k in range(K_E)]
            ref = np.array([frust_exact(i)[0] for i in insts])
            v = AN.run_sa(insts, 300, AN.STANDARD_SA, RUNS_E, AN.seed_of(IN.ROLE_EVAL, 300, 40, FR_CODE["A"], 3))[0]
            new, old = float(AN.success(v, ref).mean()), js["cells"]["A|40"]["rows"]["300"][0]
            if abs(new - old) > 0.06:
                bad += 1
                log(f"ABWEICHUNG frust A n=40: neu {new:.3f}, Datei {old:.3f}")
        elif name == "persistenz":
            insts = IN.get_instances(IN.ROLE_EVAL, "qubo", 20, 0.1, 4, start=700)
            fs, fw, _ = persist_cell(insts, ck, 20)
            if not (np.allclose(fs, js["cells"]["qubo|0.1"]["strong_inst"][:4]) and np.allclose(fw, js["cells"]["qubo|0.1"]["weak_inst"][:4])):
                bad += 1
                log("ABWEICHUNG persistenz qubo 0.1")
        elif name == "skala":
            inst = IN.get_instances(IN.ROLE_EVAL, "maxcut", 30, 0.9, K_E)
            u = float(np.mean([AN.skala_u(i.A, i.g) for i in inst]))
            if abs(u - js["maxcut"]["0.9|30"]["u"]) > 1e-9:
                bad += 1
                log("ABWEICHUNG skala")
        elif name in ("zwischen", "landschaft"):
            n_rows = len(js["rows"]) if name == "landschaft" else len(js["cells"])
            if n_rows == 0:
                bad += 1
                log(f"ABWEICHUNG {name}: leer")
        log(f"{name}: geprüft")
    log(f"GESAMT: {ck.n + len(names)} Prüfungen, {bad} Abweichungen")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("abschnitt", nargs="?", choices=list(SECTIONS) + ["alle"])
    ap.add_argument("--check", action="store_true", help="kleine Stichprobe neu rechnen und mit data/*.json vergleichen")
    a = ap.parse_args()
    if a.check:
        names = list(SECTIONS) if not a.abschnitt or a.abschnitt == "alle" else [a.abschnitt]
        sys.exit(1 if check_sections(names) else 0)
    if not a.abschnitt:
        ap.error("Abschnitt oder --check angeben")
    for name in (list(SECTIONS) if a.abschnitt == "alle" else [a.abschnitt]):
        log(f"=== {name}")
        t0 = time.perf_counter()
        SECTIONS[name]()
        log(f"({name}: {time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
