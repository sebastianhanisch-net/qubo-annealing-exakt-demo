"""Landschaft kleiner Instanzen durch Aufzählung aller 2^n Belegungen (n ≤ 20): nur für das Erzeugerskript der eingefrorenen Tabelle, nicht in der App berechnet.

Kennzahlen je Instanz: Zahl der strikten und schwachen 1-Flip-Minima, Zahl der Grundzustände, exakte Wahrscheinlichkeit, dass ein **Zufalls-Abstieg** (aus gleichverteilter
Startbelegung wird jeweils ein zufälliger verbessernder Flip gewählt, bis keiner mehr verbessert) in einem Grundzustand endet, und die mittlere Schrittzahl.
Bei Max-Cut gibt es jede Belegung doppelt (Spiegelung): Zahlen „je Klasse“ sind halbiert.
"""

from __future__ import annotations

import numpy as np


def landscape(E, n):
    """E: alle 2^n Werte (Belegungsnummer z, Bit i = 1 heißt Spin i = −1). Rückgabe: Kennzahlen als Wörterbuch."""
    N = 1 << n
    idx = np.arange(N, dtype=np.int64)
    perms = [idx ^ (1 << i) for i in range(n)]
    dE = np.empty((n, N), dtype=np.float32)
    for i in range(n):
        dE[i] = (E[perms[i]] - E).astype(np.float32)
    strict_min = int(np.sum(np.all(dE > 0, axis=0)))
    weak_min = int(np.sum(np.all(dE >= 0, axis=0)))
    emin = E.min()
    ground = E <= emin + 1e-9
    imp = dE < 0
    cnt = imp.sum(axis=0)
    w = np.where(imp, 1.0 / np.maximum(cnt, 1)[None, :], 0.0).astype(np.float64)
    stuck = cnt == 0
    p = np.full(N, 1.0 / N)
    absorbed = np.zeros(N)
    steps = 0.0
    it = 0
    while True:
        a = p * stuck
        absorbed += a
        p = p - a
        mass = p.sum()
        if mass < 1e-13 or it > 400:
            break
        steps += mass
        newp = np.zeros(N)
        for i in range(n):
            newp += (p * w[i])[perms[i]]
        p = newp
        it += 1
    return {"strict_min": strict_min, "weak_min": weak_min, "n_ground": int(ground.sum()), "p_ground": float(absorbed[ground].sum()), "steps": float(steps),
            "p_end_min": float(absorbed.sum())}
