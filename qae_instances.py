"""Erfundene Instanzen dieser Demo: Max-Cut G(n, p), Zufalls-QUBO, ±J-Gitter, Zufallsgraph mit ±J, Ring plus Zufallskanten und die vier Frustrations-Klassen A bis D.

Modell: F(s) = const + g·s + ½ sᵀAs, s in {−1, +1}, minimiert (Ising model). Max-Cut: A_ij = 1 je Kante, F = m − 2 · Schnitt (ein Schnitt weniger heißt ΔF = +2).
Zufalls-QUBO: ganzzahlige Koeffizienten ±1 bis ±100 (Null ausgeschlossen), Diagonale immer ≠ 0, F = 4E mit E(x) = Σ aᵢᵢ xᵢ + Σ_{i<j} aᵢⱼ xᵢ xⱼ, x = (1 + s)/2.
Alle Instanzen sind erfunden; die Roh-Daten (Kantenliste mit Gewichten, Diagonale) stehen in `meta`, damit `qae_checker` die Zielwerte unabhängig von A nachrechnen kann.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qae_anneal import seed_of
from qae_rng import SplitMix64

ROLE_TUNE = 9001  # Abstimm-Seeds ab 9000
ROLE_EVAL = 100001  # Mess-Seeds ab 100000
FAM_CODE = {"maxcut": 1, "qubo": 2, "grid": 3, "randpm": 4}


@dataclass
class Inst:
    fam: str
    n: int
    A: np.ndarray
    g: np.ndarray
    const: float
    meta: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        """Zahl der Kanten (Paare mit A_ij ≠ 0)."""
        return int(np.count_nonzero(np.triu(self.A, 1)))

    def F(self, S):
        S = np.asarray(S, dtype=np.float64)
        return self.const + S @ self.g + 0.5 * np.einsum("ij,ij->i", S @ self.A, S)


def _rand_int_nonzero(rng: SplitMix64, amp: int = 100) -> int:
    k = rng.below(2 * amp)
    return k - amp if k < amp else k - amp + 1


def make_maxcut(n: int, p: float, seed: int) -> Inst:
    """Zufallsgraph G(n, p): jede der n(n−1)/2 Kanten unabhängig mit Wahrscheinlichkeit p."""
    rng = SplitMix64(seed)
    A = np.zeros((n, n))
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
                edges.append((i, j))
    return Inst("maxcut", n, A, np.zeros(n), 0.0, {"p": p, "seed": seed, "edges": edges, "w": [1.0] * len(edges)})


def make_beasley(n: int, d: float, seed: int, amp: int = 100) -> Inst:
    """Zufalls-QUBO nach Art der Beasley-Instanzen (Diagonale immer ≠ 0, Nebendiagonalen mit Wahrscheinlichkeit d)."""
    rng = SplitMix64(seed)
    diag = np.array([_rand_int_nonzero(rng, amp) for _ in range(n)], dtype=np.float64)
    a = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < d:
                a[i, j] = a[j, i] = _rand_int_nonzero(rng, amp)
    g = 2 * diag + a.sum(axis=1)
    const = 2 * diag.sum() + np.triu(a, 1).sum()
    return Inst("qubo", n, a, g, float(const), {"d": d, "seed": seed, "diag": diag, "a": a})


def _pm(rng: SplitMix64) -> float:
    return -1.0 if rng.below(2) == 0 else 1.0  # A_uv = −J mit J = ±1


def _from_edges(fam: str, n: int, edges, w, meta=None) -> Inst:
    A = np.zeros((n, n))
    for (u, v), x in zip(edges, w):
        A[u, v] = A[v, u] = x
    m = dict(meta or {})
    m.update({"edges": list(edges), "w": [float(x) for x in w]})
    return Inst(fam, n, A, np.zeros(n), 0.0, m)


def make_grid(L: int, seed: int) -> Inst:
    """±J-Gitter L × L, offener Rand, kein Feld; Kanten rechts, dann unten, je Knoten zeilenweise; n = L²."""
    rng = SplitMix64(seed)
    edges, w = [], []
    for r in range(L):
        for c in range(L):
            v = r * L + c
            if c + 1 < L:
                edges.append((v, v + 1))
                w.append(_pm(rng))
            if r + 1 < L:
                edges.append((v, v + L))
                w.append(_pm(rng))
    return _from_edges("grid", L * L, edges, w, {"L": L, "seed": seed})


def make_randpm(n: int, m: int, seed: int) -> Inst:
    """Zufallsgraph mit genau m Kanten (gemischte Paare, die ersten m) und ±J-Gewichten, kein Feld."""
    rng = SplitMix64(seed)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng.shuffle(pairs)
    edges = pairs[:m]
    w = [_pm(rng) for _ in edges]
    return _from_edges("randpm", n, edges, w, {"seed": seed})


def make_ring(n: int, m: int, seed: int) -> Inst:
    """Zufallsring (zufällige Reihenfolge aller n Knoten, n Ringkanten) plus m − n weitere Zufallskanten: Mindestgrad 2, ±J, kein Feld."""
    rng = SplitMix64(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    edges, w = [], []
    used = set()
    for k in range(n):
        u, v = perm[k], perm[(k + 1) % n]
        edges.append((min(u, v), max(u, v)))
        used.add(edges[-1])
        w.append(_pm(rng))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in used]
    rng.shuffle(pairs)
    for u, v in pairs[: m - n]:
        edges.append((u, v))
        w.append(_pm(rng))
    return _from_edges("ring", n, edges, w, {"seed": seed})


def make_frust(cls: str, n: int, seed: int) -> Inst:
    """Frustrations-Klassen auf einem Zufallsgraphen mit n Knoten und m = 2n Kanten (Energie E = −Σ J s s − Σ h s, also A = −J, g = −h):
    A Ferromagnet (J = +2) mit Zufallsfeld h ∈ {−2..2}; B ±2 ohne Feld; C Eichung von A ohne Feld (J_ij = 2 γ_i γ_j); D ±2 mit demselben Feld wie A."""
    rng = SplitMix64(seed)
    m = 2 * n
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng.shuffle(pairs)
    edges = pairs[:m]
    field_h = [rng.below(5) - 2 for _ in range(n)]
    signs = [1 if rng.below(2) else -1 for _ in range(m)]
    gauge = [1 if rng.below(2) else -1 for _ in range(n)]
    if cls == "A":
        Jv, h = [2] * m, field_h
    elif cls == "B":
        Jv, h = [2 * s for s in signs], [0] * n
    elif cls == "C":
        Jv, h = [2 * gauge[i] * gauge[j] for i, j in edges], [0] * n
    elif cls == "D":
        Jv, h = [2 * s for s in signs], field_h
    else:
        raise ValueError(cls)
    A = np.zeros((n, n))
    for (i, j), J in zip(edges, Jv):
        A[i, j] = A[j, i] = -float(J)
    return Inst("ising", n, A, -np.array(h, dtype=np.float64), 0.0, {"cls": cls, "edges": edges, "J": Jv, "h": h, "seed": seed})


def get_instances(role: int, fam: str, n: int, dens: float, K: int, start: int = 0):
    """K Instanzen einer Zelle (Familie maxcut oder qubo, n, Dichte), Zufalls-Seed aus (Rolle, Familie, n, Dichte, Nummer)."""
    out = []
    for k in range(start, start + K):
        sd = seed_of(role, FAM_CODE[fam], n, int(round(dens * 100)), k)
        out.append(make_maxcut(n, dens, sd) if fam == "maxcut" else make_beasley(n, dens, sd))
    return out


def get_graph_instances(role: int, cls: str, L: int, K: int):
    """K Instanzen der Gitter-Vergleichsklassen bei L: grid, rand (Zufallsgraph gleicher Knoten- und Kantenzahl), ring (Mindestgrad 2). Gleicher Zufalls-Seed je Nummer."""
    n, m = L * L, 2 * L * (L - 1)
    out = []
    for k in range(K):
        sd = seed_of(role, 31, L, k)
        if cls == "grid":
            out.append(make_grid(L, sd))
        elif cls == "rand":
            out.append(make_randpm(n, m, sd))
        elif cls == "ring":
            out.append(make_ring(n, m, sd))
        else:
            raise ValueError(cls)
    return out


def inst_from_qubo(Q, seed=None) -> Inst:
    """Zufalls-QUBO aus Stück 1 (`qae_model.zufalls_qubo`: auch die Diagonale ist nur mit Wahrscheinlichkeit d besetzt) als Instanz dieser Demo; F = 4E."""
    Q = np.asarray(Q, dtype=np.float64)
    n = Q.shape[0]
    diag = np.diag(Q).copy()
    a = np.triu(Q, 1) + np.triu(Q, 1).T
    g = 2 * diag + a.sum(axis=1)
    const = 2 * diag.sum() + np.triu(a, 1).sum()
    return Inst("qubo", n, a, g, float(const), {"seed": seed, "diag": diag, "a": a})
