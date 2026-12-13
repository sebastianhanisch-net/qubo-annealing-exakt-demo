"""Exakte Verfahren (Besitzer: Stück 3 der Linie „Ising und QUBO“; Stück 2, 4 und 5 kopieren diese Datei bis auf das Präfix).

Eingabe: ein Objekt `inst` mit `n`, `A` (symmetrisch, Nulldiagonale), `g`, `const`; F(s) = const + g·s + ½ sᵀAs, s in {−1, +1}, minimiert.

* `solve_milp`: einseitige Linearisierung der Produkte x_i x_j (je Vorzeichen des Koeffizienten nur die nötigen Ungleichungen), gelöst von HiGHS in
  `scipy.optimize.milp` (Standardeinstellung, ein Faden, `mip_rel_gap = 0`). Zähleinheit: Knoten des Suchbaums (`nodes`); Wandzeit nur „diese Implementierung auf diesem Rechner“.
  „Status optimal“ ist kein Beweis für die Zahl: der Zielwert wird mit einem eigenen Prüfer aus der Definition neu berechnet (`F_ok`).
* `enumerate_min`, `enumerate_energies`: Aufzählung aller 2^n Belegungen (n ≤ 24), die Wahrheit für kleine Instanzen.
"""

from __future__ import annotations

import math
import time

import numpy as np


def F_direct(inst, s) -> float:
    """Unabhängiger Prüfer: F aus der Definition mit Schleifen über die Paare (nicht über Matrixprodukte)."""
    s = [float(v) for v in s]
    n = len(s)
    tot = float(inst.const)
    for i in range(n):
        tot += float(inst.g[i]) * s[i]
        for j in range(i + 1, n):
            a = float(inst.A[i, j])
            if a != 0.0:
                tot += a * s[i] * s[j]
    return tot


def F_batch(inst, S) -> np.ndarray:
    """F für viele Belegungen S (Form (m, n), Einträge ±1)."""
    S = np.asarray(S, dtype=np.float64)
    A = np.asarray(inst.A, dtype=np.float64)
    return float(inst.const) + S @ np.asarray(inst.g, dtype=np.float64) + 0.5 * np.einsum("ij,ij->i", S @ A, S)


def to_binary_form(inst):
    """F in den Binärvariablen x = (1 + s)/2: lin_i, Konstante, Paare (iu, ju) und Koeffizienten quad der Produkte x_i x_j."""
    A = np.asarray(inst.A, dtype=np.float64)
    g = np.asarray(inst.g, dtype=np.float64)
    lin = 2 * g - 2 * A.sum(axis=1)
    c0 = float(inst.const) - g.sum() + np.triu(A, 1).sum()
    iu, ju = np.nonzero(np.triu(A, 1))
    quad = 4 * A[iu, ju]
    return lin, c0, iu, ju, quad


def solve_milp(inst, time_limit=None, node_limit=None, checker=None):
    """MILP über scipy.optimize.milp (HiGHS). Rückgabe: status, optimal, wall, nodes, F, s, F_ok (+ c0).

    Ohne Feld wird die Spiegelung fixiert (s_0 = −1): zwei Belegungen mit gleichem F zählen dann als eine.
    `checker(s, F)` (optional) prüft den Zielwert zusätzlich gegen eine familienspezifische Definition (Schnitt aus der Kantenliste, QUBO-Energie)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    n = int(inst.n)
    fix_sym = bool(np.all(np.asarray(inst.g) == 0))
    lin, c0, iu, ju, quad = to_binary_form(inst)
    me = len(iu)
    ncol = n + me
    rows, cols, vals, ub = [], [], [], []
    r = 0
    for e in range(me):
        i, j, q = int(iu[e]), int(ju[e]), quad[e]
        y = n + e
        if q > 0:
            rows += [r, r, r]
            cols += [i, j, y]
            vals += [1.0, 1.0, -1.0]
            ub.append(1.0)
            r += 1
        else:
            for k in (i, j):
                rows += [r, r]
                cols += [y, k]
                vals += [1.0, -1.0]
                ub.append(0.0)
                r += 1
    lo = np.zeros(ncol)
    up = np.ones(ncol)
    if fix_sym:
        up[0] = 0.0
    integrality = np.concatenate([np.ones(n), np.zeros(me)])
    opts = {"mip_rel_gap": 0.0, "disp": False}
    if time_limit is not None:
        opts["time_limit"] = float(time_limit)
    if node_limit is not None:
        opts["node_limit"] = int(node_limit)
    cons = None
    if r > 0:
        cons = LinearConstraint(coo_matrix((vals, (rows, cols)), shape=(r, ncol)).tocsr(), -np.inf, np.array(ub))
    t0 = time.perf_counter()
    res = milp(np.concatenate([lin, quad]), constraints=cons if cons is not None else (), integrality=integrality, bounds=Bounds(lo, up), options=opts)
    wall = time.perf_counter() - t0
    out = {"status": int(res.status), "optimal": int(res.status) == 0, "wall": wall, "nodes": int(getattr(res, "mip_node_count", -1) or 0), "c0": c0}
    if res.x is not None:
        s = 2 * np.round(res.x[:n]) - 1
        out["s"] = s
        out["F"] = float(F_batch(inst, s[None, :])[0])
        ok = abs(out["F"] - F_direct(inst, s)) < 1e-6
        if checker is not None:
            ok = ok and bool(checker(s, out["F"]))
        out["F_ok"] = bool(ok)
    else:
        out["s"] = None
        out["F"] = math.nan
        out["F_ok"] = False
    return out


def _states_chunk(n, lo, hi):
    z = np.arange(lo, hi, dtype=np.int64)
    bits = (z[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1
    return (1 - 2 * bits).astype(np.float64)


def enumerate_min(inst, chunk=1 << 16):
    """(Minimum, Zahl der Belegungen mit Minimum) über alle 2^n Belegungen. Bei n = 0 ist F = const."""
    n = int(inst.n)
    best, cnt = math.inf, 0
    for lo in range(0, 1 << n, chunk):
        hi = min(lo + chunk, 1 << n)
        e = F_batch(inst, _states_chunk(n, lo, hi))
        m = float(e.min())
        if m < best - 1e-9:
            best, cnt = m, int(np.sum(e <= m + 1e-9))
        elif abs(m - best) <= 1e-9:
            cnt += int(np.sum(e <= best + 1e-9))
    return best, cnt


def enumerate_energies(inst, chunk=1 << 16):
    """Alle 2^n Werte F in der Reihenfolge der Belegungsnummer z (Bit i von z gleich 1: s_i = −1)."""
    n = int(inst.n)
    out = np.empty(1 << n, dtype=np.float64)
    for lo in range(0, 1 << n, chunk):
        hi = min(lo + chunk, 1 << n)
        out[lo:hi] = F_batch(inst, _states_chunk(n, lo, hi))
    return out
