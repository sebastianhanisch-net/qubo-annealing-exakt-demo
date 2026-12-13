"""Profil-Dynamik für das ±J-Gitter L × L (offener Rand, kein Feld): eine zweite, vom MILP unabhängige exakte Rechnung (Breite L, 2^L Zustände).

Das ist ausdrücklich **nicht** das polynomiale Verfahren für planare Graphen (Matching, Pfaffian); es ist ein einfacher Dynamikplan über Zeilen und Plätze,
Rechenaufwand 2^L · L² Schritte, und dient hier nur als Bezugswert (beweisbar) für das Gitter.
"""

from __future__ import annotations

import numpy as np


def grid_ground_energy(A, L: int) -> float:
    """Minimum von F = ½ sᵀAs für das Gitter mit Knotennummer r·L + c (A nur zwischen Nachbarn)."""
    N = 1 << L
    idx = np.arange(N, dtype=np.int64)
    F = np.zeros(N)
    for r in range(L):
        for c in range(L):
            v = r * L + c
            a_left = A[v, v - 1] if c > 0 else 0.0
            a_up = A[v, v - L] if r > 0 else 0.0
            newF = np.full(N, np.inf)
            sleft = 1 - 2 * ((idx >> (c - 1)) & 1) if c > 0 else np.zeros(N)
            for oldbit in (0, 1):
                src = idx[((idx >> c) & 1) == oldbit]
                s_up = 1 - 2 * oldbit
                for newbit in (0, 1):
                    s_new = 1 - 2 * newbit
                    cost = a_left * s_new * sleft[src] + (a_up * s_new * s_up if r > 0 else 0.0)
                    dst = src ^ ((oldbit ^ newbit) << c)
                    np.minimum.at(newF, dst, F[src] + cost)
            F = newF
    return float(F.min())
