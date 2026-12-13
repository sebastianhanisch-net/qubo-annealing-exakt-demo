"""Unabhängige Prüfer: Zielwerte aus der Definition der Familie, aus den Roh-Daten der Instanz (Kantenliste, Diagonale), nicht aus der Matrix A.

Eine Prüfung „Status optimal“ allein beweist nichts: jeder von einem Löser oder einer Heuristik gemeldete Wert wird hier neu berechnet.
"""

from __future__ import annotations

import numpy as np


def cut_direct(edges, x) -> int:
    """Schnittgröße direkt aus der Kantenliste: Zahl der Kanten mit verschiedenen Endpunkten (x in {0, 1})."""
    return sum(1 for (i, j) in edges if x[i] != x[j])


def qubo_E_direct(diag, a, x) -> float:
    """QUBO-Energie E(x) = Σ aᵢᵢ xᵢ + Σ_{i<j} aᵢⱼ xᵢ xⱼ aus Diagonale und oberer Dreiecksmatrix."""
    n = len(x)
    e = float(sum(float(diag[i]) * x[i] for i in range(n)))
    for i in range(n):
        for j in range(i + 1, n):
            if a[i][j] != 0:
                e += float(a[i][j]) * x[i] * x[j]
    return e


def ising_direct(edges, weights, g, const, s) -> float:
    """F = const + Σ gᵢ sᵢ + Σ_{Kanten} w s_u s_v direkt aus der Kantenliste."""
    tot = float(const) + float(sum(float(g[i]) * s[i] for i in range(len(s))))
    for (u, v), w in zip(edges, weights):
        tot += float(w) * s[u] * s[v]
    return tot


def check_value(inst, s, F, tol=1e-6) -> bool:
    """Stimmt der gemeldete Zielwert F der Belegung s (±1) mit der Definition der Familie überein?"""
    s = [int(round(v)) for v in np.asarray(s)]
    x = [(1 + v) // 2 for v in s]
    if inst.fam == "maxcut":
        return abs(F - (len(inst.meta["edges"]) - 2 * cut_direct(inst.meta["edges"], x))) < tol
    if inst.fam == "qubo":
        return abs(F - 4 * qubo_E_direct(inst.meta["diag"], inst.meta["a"], x)) < tol
    if inst.fam == "ising":  # E = −Σ J s s − Σ h s
        e = -sum(J * s[i] * s[j] for (i, j), J in zip(inst.meta["edges"], inst.meta["J"])) - sum(h * v for h, v in zip(inst.meta["h"], s))
        return abs(F - e) < tol
    return abs(F - ising_direct(inst.meta["edges"], inst.meta["w"], inst.g, inst.const, s)) < tol
