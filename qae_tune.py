"""Abstimmung der Annealing- und Tabu-Einstellungen auf getrennten Zufalls-Seeds (Abstimm-Seeds ab 9000; die Messung nutzt Seeds ab 100000).

Auswahlregel (vor dem Lauf festgelegt): je Budget c die Einstellung mit dem höchsten Erfolg auf den Abstimm-Instanzen (auf 6 Stellen gerundet);
bei Gleichstand die kleinere mittlere Abweichung vom Bezugswert, gemessen in Einheiten der Skala u. Bezugswert der Abstimmung: bester Wert aller Abstimmläufe
und der MILP-Zwischenlösung. „Rand“ heißt: die gewählte Einstellung liegt an der unteren oder oberen Kante des Rasters; dann ist der abgestimmte Wert eine Untergrenze
dessen, was Abstimmen erreichen könnte.
"""

from __future__ import annotations

import numpy as np

import qae_anneal as AN


def best_key(rows):
    """Schlüssel mit höchstem (gerundetem) Erfolg, bei Gleichstand kleinster mittlerer Abweichung. rows: {Schlüssel: (Erfolg, Abweichung)}."""
    return max(rows, key=lambda k: (round(rows[k][0], 6), -rows[k][1]))


def grid_edge(grid, par):
    """(untere Kante, obere Kante): liegt das Paar an der kleinsten oder größten T0- oder Tend-Stufe des Rasters?"""
    t0s = sorted({a for a, _ in grid})
    tes = sorted({b for _, b in grid})
    return bool(par[0] == t0s[0] or par[1] == tes[0]), bool(par[0] == t0s[-1] or par[1] == tes[-1])


def _stats(b, fref, sc):
    return float(np.mean(b <= fref[:, None] + 1e-6)), float(np.mean((b - fref[:, None]) / sc[:, None]))


def tune_cell(insts, fref0, cs, grid, tabu_fs, runs, role, n_key, with_tabu=True):
    """Stimmt SA (alle Paare des Rasters) und Tabu (alle Dauer-Faktoren) je Budget c ab.

    insts: Abstimm-Instanzen (gleiches n); fref0: Bezugswerte (MILP-Zwischenlösung oder Wahrheit); n_key: Ganzzahl für die Seeds (z. B. n·1000 + Dichte·100).
    Rückgabe {c: {"sa": (T0f, Tendf), "sa_p": Erfolg, "sa_edge": (lo, hi), "tabu": Faktor, "tabu_p": Erfolg}}."""
    n = insts[0].n
    sc = np.array([AN.skala_u(i.A, i.g) for i in insts])
    fref = np.array(fref0, dtype=np.float64).copy()
    allres = {}
    for c in cs:
        gb, _ = AN.run_sa_grid(insts, c, grid, runs, tag=AN.seed_of(role, c, n_key))
        sb = {grid[q]: gb[q] for q in range(len(grid))}
        tb = {}
        if with_tabu:
            for f in tabu_fs:
                tb[f] = AN.run_tabu(insts, c, f, runs, tag=AN.seed_of(role, c, int(round(f * 100)), n_key))[0]
        allres[c] = (sb, tb)
        for v in list(sb.values()) + list(tb.values()):
            fref = np.minimum(fref, v.min(axis=1))
    tuned = {}
    for c in cs:
        sb, tb = allres[c]
        rows = {k: _stats(v, fref, sc) for k, v in sb.items()}
        bsa = best_key(rows)
        entry = {"sa": bsa, "sa_p": rows[bsa][0], "sa_edge": grid_edge(grid, bsa)}
        if with_tabu:
            trows = {k: _stats(v, fref, sc) for k, v in tb.items()}
            bt = best_key(trows)
            entry.update({"tabu": bt, "tabu_p": trows[bt][0]})
        tuned[c] = entry
    return tuned
