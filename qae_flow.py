"""Netzwerkfluss-Verfahren: Min-Cut für den Ferromagneten mit Feld (polynomial) und Persistenz durch Roof Duality (starke und schwache Menge).

* `flow_min_ferro`: Ising-Modell E = −Σ J s s − Σ h s mit allen J > 0 und beliebigem Feld h ist submodular und per Min-Cut exakt lösbar
  (Quelle = Spin +1, Senke = Spin −1). Mit einer einzigen antiferromagnetischen Kante (J < 0) gilt das nicht mehr.
* `roof_duality`: Persistenz nach Boros und Hammer (eigener Bau: Posiform, Implikationsnetz mit 2n + 2 Knoten, `scipy.sparse.csgraph.maximum_flow`, Fluss symmetrisiert).
  **Starke Menge** (`strong`): Variablen, die in *allen* Grundzuständen denselben Wert haben (in jeder optimalen Lösung der Roof-Duality-LP gleich).
  **Schwache Menge** (`weak`): Werte, die mit *mindestens einem* Grundzustand vereinbar sind (Komponentenmarkierung im Restnetz, Rother u. a. 2007; Reihenfolge „klein“).
  Beides sind Sätze über den Aufbau; die Tests prüfen sie gegen Aufzählung (n ≤ 16).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, maximum_flow


def flow_min_ferro(n, edges, J, h) -> float:
    """Exakte Minimalenergie E = −Σ J s s − Σ h s für alle J > 0 per Min-Cut. Skalierung: Kanten 2J, Feld 2|h| (ganzzahlig)."""
    if not all(j > 0 for j in J):
        raise ValueError("Min-Cut braucht ausschließlich ferromagnetische Kanten (J > 0)")
    src, snk = n, n + 1
    rows, cols, caps = [], [], []
    for (i, j), Jv in zip(edges, J):
        rows += [i, j]
        cols += [j, i]
        caps += [int(2 * Jv), int(2 * Jv)]
    for i in range(n):
        if h[i] > 0:
            rows.append(src)
            cols.append(i)
            caps.append(int(2 * h[i]))
        elif h[i] < 0:
            rows.append(i)
            cols.append(snk)
            caps.append(int(-2 * h[i]))
    gr = sp.csr_matrix((np.array(caps, dtype=np.int32), (rows, cols)), shape=(n + 2, n + 2))
    val = int(maximum_flow(gr, src, snk).flow_value)
    return float(val - sum(J) - sum(abs(x) for x in h))


# ------------------------------------------------------------------------------------------ QUBO-Form aus den Roh-Daten
def qubo_of(inst):
    """(Q, c) mit E(x) = c + Σ Qᵢᵢ xᵢ + Σ_{i<j} Qᵢⱼ xᵢ xⱼ, aus der Definition der Familie (nicht aus der Ising-Form).
    Max-Cut: E = −Schnitt = −Σ_Kanten (xᵢ + xⱼ − 2 xᵢ xⱼ)."""
    n = inst.n
    Q = np.zeros((n, n))
    if inst.fam == "qubo":
        Q[np.arange(n), np.arange(n)] = inst.meta["diag"]
        Q += np.triu(inst.meta["a"], 1)
        return Q, 0.0
    for i, j in inst.meta["edges"]:
        Q[i, i] -= 1
        Q[j, j] -= 1
        Q[i, j] += 2
    return Q, 0.0


def to_E(inst, F):
    """Umrechnung F → E der QUBO-Form (QUBO: F = 4E; Max-Cut: F = m − 2 Schnitt = m + 2E)."""
    return F / 4.0 if inst.fam == "qubo" else (F - inst.m) / 2.0


def posiform(Q, c):
    """Posiform: alle Koeffizienten ≥ 0 auf den Literalen xᵢ (Index i) und ¬xᵢ (Index n + i)."""
    n = Q.shape[0]
    const = float(c)
    a = np.zeros(n)
    b = np.zeros(n)
    pairs = {}
    for i in range(n):
        q = Q[i, i]
        if q >= 0:
            a[i] += q
        else:
            const += q
            b[i] += -q
    for i in range(n):
        for j in range(i + 1, n):
            q = Q[i, j] + Q[j, i]
            if q == 0:
                continue
            if q > 0:
                pairs[(i, j)] = pairs.get((i, j), 0) + q
            else:
                const += q
                b[i] += -q
                pairs[(i, n + j)] = pairs.get((i, n + j), 0) - q
    return const, a, b, pairs


def roof_duality(Q, c=0.0):
    """Roof Duality: Rückgabe (L, strong, weak) mit Schranke L ≤ Minimum, strong und weak als {Variable: Wert in {0, 1}}.
    Ganzzahlige Koeffizienten vorausgesetzt (Kapazitäten int32)."""
    n = Q.shape[0]
    const, a, b, pairs = posiform(Q, c)
    N = 2 * n + 2
    s, t = 2 * n, 2 * n + 1

    def bar(lit):
        return (lit + n) % (2 * n)

    assert float(a.sum() + b.sum() + sum(pairs.values())) * 2 < 2**31, "Kapazitäten zu groß für int32"
    CAP = np.zeros((N, N), dtype=np.int64)
    for i in range(n):
        if a[i]:
            CAP[i, t] += int(a[i])
            CAP[s, bar(i)] += int(a[i])
        if b[i]:
            CAP[n + i, t] += int(b[i])
            CAP[s, bar(n + i)] += int(b[i])
    for (u, v), cc in pairs.items():
        CAP[u, bar(v)] += int(cc)
        CAP[v, bar(u)] += int(cc)
    perm = np.array([bar(lit) for lit in range(2 * n)] + [t, s])
    assert np.array_equal(CAP, CAP[np.ix_(perm, perm)].T), "Netz nicht spiegelsymmetrisch"
    res = maximum_flow(sp.csr_matrix(CAP.astype(np.int32)), s, t)
    fv = int(res.flow_value)
    Fl = res.flow.toarray().astype(np.int64)
    R2 = 2 * CAP - (Fl + Fl[np.ix_(perm, perm)].T)
    assert R2.min() >= 0, "Restkapazität negativ"
    L = const + fv / 2.0
    adj = R2 > 0
    reach = np.zeros(N, dtype=bool)
    reach[s] = True
    stack = [s]
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u] & ~reach):
            reach[v] = True
            stack.append(int(v))
    assert not reach[t], "t erreichbar trotz Max-Flow"
    strong = {}
    for i in range(n):
        assert not (reach[i] and reach[n + i]), "xᵢ und ¬xᵢ beide erreichbar"
        if reach[i]:
            strong[i] = 1
        elif reach[n + i]:
            strong[i] = 0
    # schwache Menge über starke Zusammenhangskomponenten des Restnetzes
    ncomp, comp = connected_components(sp.csr_matrix(adj), directed=True, connection="strong")
    mir = -np.ones(ncomp, dtype=np.int64)
    for v in range(N):
        cm = comp[perm[v]]
        if mir[comp[v]] == -1:
            mir[comp[v]] = cm
        else:
            assert mir[comp[v]] == cm, "Spiegel der Komponenten nicht eindeutig"
    cadj = [set() for _ in range(ncomp)]
    indeg = np.zeros(ncomp, dtype=np.int64)
    us, vs = np.nonzero(adj)
    for u, v in zip(us.tolist(), vs.tolist()):
        cu, cv = int(comp[u]), int(comp[v])
        if cu != cv and cv not in cadj[cu]:
            cadj[cu].add(cv)
            indeg[cv] += 1
    deg = indeg.copy()
    avail = sorted(int(x) for x in np.flatnonzero(deg == 0))
    topo = []
    while avail:
        cidx = avail.pop(0)
        topo.append(cidx)
        for d in cadj[cidx]:
            deg[d] -= 1
            if deg[d] == 0:
                avail.append(d)
                avail.sort()
    assert len(topo) == ncomp, "Kondensation nicht azyklisch"
    lab = -np.ones(ncomp, dtype=np.int64)
    for v in np.flatnonzero(reach):
        lab[comp[v]] = 1
    for cidx in range(ncomp):
        if lab[cidx] == 1 and mir[cidx] != cidx:
            lab[mir[cidx]] = 0
    for cidx in reversed(topo):
        if lab[cidx] == -1:
            lab[cidx] = 1
            m = int(mir[cidx])
            if m != cidx:
                assert lab[m] == -1, "Spiegelkomponente schon markiert"
                lab[m] = 0
    S = lab[comp] == 1
    assert S[s] and not S[t]
    assert not (adj & S[:, None] & ~S[None, :]).any(), "Restkante verlässt die Quellseite"
    assert int((CAP * (S[:, None] & ~S[None, :])).sum()) == fv, "Schnittkapazität ≠ Flusswert"
    weak = {}
    for i in range(n):
        lx, lb = S[i], S[n + i]
        if lx and not lb:
            weak[i] = 1
        elif lb and not lx:
            weak[i] = 0
    return L, strong, weak
