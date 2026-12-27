"""Die Zahlen der Befunde in der README, der App-Texte und der Preset-Namen, nachgerechnet aus den eingefrorenen Tabellen (data/qae_*.json).

Wo die Tabelle Einzelwerte je Instanz enthält, werden Mittel, Standardfehler und Verdikte NEU aus ihnen berechnet (nicht aus den gespeicherten Kennzahlen gelesen).
Plattformabhängiges (Wandzeiten) steht nur als Band; Knotenzahlen von HiGHS als Band, wo sie von der Version abhängen. Das Erzeugerskript hat dieselbe Probe in `--check`."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import qae_anneal as AN  # noqa: E402
import qae_constants as C  # noqa: E402
import qae_data as D  # noqa: E402
import qae_evaluation as EV  # noqa: E402
import qae_instances as IN  # noqa: E402
import qae_live as LV  # noqa: E402

CELLS = [("maxcut", 0.1), ("maxcut", 0.9), ("qubo", 0.5), ("qubo", 1.0)]
CS = ("100", "300", "1000", "3000")


def tab():
    return D.load("tabelle")["cells"]


# ------------------------------------------------------------------ Beweisgrenze (Befund 1)
BEWEIS = {("maxcut", 0.1): {20: 6, 30: 6, 40: 6, 60: 6}, ("maxcut", 0.9): {20: 6, 24: 6, 27: 0, 30: 0, 40: 0, 60: 0},
          ("qubo", 0.5): {20: 6, 30: 6, 40: 6, 60: 0}, ("qubo", 1.0): {20: 6, 30: 6, 40: 0, 60: 0}}


@pytest.mark.parametrize("cell", CELLS)
def test_beweisgrenze_je_zelle_aus_den_einzelinstanzen(cell):
    fam, dens = cell
    for n, k in BEWEIS[cell].items():
        p = D.proof(fam, dens, n)
        assert sum(1 for r in p["inst"] if r["optimal"]) == p["proven"] == k, (cell, n)
        assert len(p["inst"]) == 6


def test_beweiszeiten_nur_als_band():
    """Wandzeiten hängen an Rechner und Last: Median bei dichtem Max-Cut n = 24 zwischen 1 und 20 s (Befund: 4,6 s), bei QUBO 1,0 n = 30 zwischen 1 und 20 s (5,2 s)."""
    assert 1.0 < D.proof("maxcut", 0.9, 24)["wall_med"] < 20.0
    assert 1.0 < D.proof("qubo", 1.0, 30)["wall_med"] < 20.0
    for fam, dens in CELLS:
        for n, k in BEWEIS[(fam, dens)].items():
            if k == 0:
                assert D.proof(fam, dens, n)["wall_med"] >= 9.9   # Zeitgrenze erreicht


def test_live_node_limit_beweist_so_viele_wie_zehn_sekunden():
    live = D.load("beweis")["live"]
    assert len(live) == 6
    for key, v in live.items():
        assert v["proven_node_limit"] == v["proven_time_limit"] == 6, key
        fam, dens, n = key.split("|")
        assert (fam, float(dens), int(n)) in LV.LIVE_PROOF_CELLS


def test_beweiszeiten_naehe_zeitgrenze_und_live_knoten():
    """Die README nennt die langsamste bewiesene Instanz der Grenzfälle (Max-Cut dicht n = 24: 7,0 s; QUBO 1,0 n = 30: 6,4 s; QUBO 0,5 n = 40: 5,0 s) und 788 von 1000 Knoten."""
    for (fam, dens, n), wmax in {("maxcut", 0.9, 24): 7.0, ("qubo", 1.0, 30): 6.4, ("qubo", 0.5, 40): 5.0}.items():
        p = D.proof(fam, dens, n)
        assert max(r["wall"] for r in p["inst"]) == p["wall_max"] and round(p["wall_max"], 1) == wmax and p["wall_max"] < 10.0
    assert D.proof("maxcut", 0.9, 27) is not None and D.proof("maxcut", 0.9, 25) is None and D.proof("maxcut", 0.9, 26) is None
    assert max(v["nodes_max"] for v in D.load("beweis")["live"].values()) == 788 < LV.NODE_LIMIT


def test_gemessene_heuristiken_nie_unter_dem_bewiesenen_optimum():
    """Die Erzeugerläufe brechen bei einer Verletzung ab; die Zahl der Prüfungen steht in den Dateien. Zusammensetzung der 432 der Haupttabelle:
    16 Zellen × 8 Abstimm-Instanzen = 128 Wertprüfungen („MILP-Wert gleich Prüfer“) und 304 Lauf-Prüfungen (je Zelle, Verfahren und Budget), davon 188 in Zellen mit bewiesenen Instanzen
    (in den 116 anderen steht die Untergrenze −∞, die Prüfung ist leer). Die 144 der Beweis-Datei sind ausschließlich Wertprüfungen (18 Zellen × 6 + 6 Live-Zellen × 6)."""
    assert D.load("tabelle")["checks"] == 432
    assert D.load("beweis")["checks"] == 144
    assert D.load("gitter")["checks"] == 343 and D.load("frust")["checks"] == 156 and D.load("persistenz")["checks"] == 4489 and D.load("landschaft")["checks"] == 160
    cells = tab()
    lauf = sum(1 for c in cells.values() for r in c["rows"].values() for name in ("sa_std", "sa_tun", "sa_tra", "tb_tun", "tb_std") if name in r)
    nicht_leer = sum(1 for c in cells.values() if c["proven"] > 0 for r in c["rows"].values() for name in ("sa_std", "sa_tun", "sa_tra", "tb_tun", "tb_std") if name in r)
    werte = len(cells) * D.load("tabelle")["K_tune"]
    assert (werte, lauf, nicht_leer) == (128, 304, 188) and werte + lauf == D.load("tabelle")["checks"]
    assert all(c["proven"] in (0, 6) for c in cells.values())   # keine Zelle mit teilweisem Beweis: leer heißt hier proven = 0
    bw = D.load("beweis")
    assert sum(len(c["inst"]) for c in bw["cells"].values()) + 6 * len(bw["live"]) == bw["checks"] == 144


# ------------------------------------------------------------------ Zwischenlösung (Befund 2)
def test_zwischenloesung_aus_den_einzelinstanzen():
    z = D.load("zwischen")["cells"]
    assert sorted(z) == ["maxcut|0.9|30", "maxcut|0.9|40", "maxcut|0.9|60", "qubo|0.5|60", "qubo|1.0|40", "qubo|1.0|60"]
    for key, cell in z.items():
        assert cell["proven"] == 0
        for name, r in cell["rows"].items():
            v = np.array(r["strict_better_inst"])
            assert float(v.min()) == pytest.approx(r["min"]) and float(v.mean()) == pytest.approx(r["mean"])
    for key in ("qubo|0.5|60", "qubo|1.0|40", "qubo|1.0|60"):
        for name in ("SA Standard", "SA abgestimmt", "Tabu abgestimmt"):
            assert z[key]["rows"][name]["min"] == 1.0, (key, name)
    mins = {n: {nm: round(z[f"maxcut|0.9|{n}"]["rows"][nm]["min"], 3) for nm in ("SA Standard", "SA abgestimmt", "Tabu abgestimmt")} for n in (30, 40, 60)}
    assert mins[30] == {"SA Standard": 0.025, "SA abgestimmt": 0.825, "Tabu abgestimmt": 0.975}
    assert mins[40] == {"SA Standard": 0.475, "SA abgestimmt": 1.0, "Tabu abgestimmt": 1.0}
    assert mins[60] == {"SA Standard": 0.125, "SA abgestimmt": 1.0, "Tabu abgestimmt": 1.0}


def test_zwischenloesung_anzeige_mit_drei_stellen_wie_in_der_readme():
    """README und App zeigen dieselben Werte: drei Stellen (0,825 würde mit zwei Stellen in f-Format als 0,82 erscheinen, in der README als 0,83)."""
    z = D.load("zwischen")
    labels = {f"{f}|{d}": lab for lab, (f, d) in C.CELLS.items()}
    table = EV.zwischen_table(z, labels)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for s in ("0,025", "0,475", "0,125", "0,825", "0,975"):
        assert s in table and s in readme, s
    for s in ("0,82 ", "0,97 ", "0,47 ", "0,12 "):
        assert s not in table
    t = EV.text_zwischen(z, "maxcut", 0.9, 30)
    assert "0,025, 0,825 und 0,975" in t


# ------------------------------------------------------------------ Zählung der Verdikte (Befund 3)
def _verdict(cell, c):
    r = cell["rows"][c]
    d = np.array(r["sa_tun_inst"]) - np.array(r["sa_std_inst"])
    m, s = EV.mean_se(d)
    return EV.verdict_diff(m, s)


def test_verdikte_neu_aus_den_einzelwerten_und_zaehlung():
    from collections import Counter

    cnt = Counter()
    by_proof = {True: Counter(), False: Counter()}
    by_cell = {}
    for key, cell in tab().items():
        for c in CS:
            v = _verdict(cell, c)
            assert v == cell["rows"][c]["diff_tun_std"][2], (key, c)
            cnt[v] += 1
            by_proof[cell["proven"] == 6][v] += 1
            by_cell.setdefault(key.rsplit("|", 1)[0], Counter())[v] += 1
    assert dict(cnt) == {"besser": 24, "unentschieden": 25, "gleich": 15} and sum(cnt.values()) == 64 and cnt["schlechter"] == 0
    assert dict(by_proof[True]) == {"unentschieden": 21, "gleich": 14, "besser": 5} and dict(by_proof[False]) == {"besser": 19, "unentschieden": 4, "gleich": 1}
    assert dict(by_cell["maxcut|0.9"]) == {"besser": 13, "unentschieden": 3} and dict(by_cell["maxcut|0.1"]) == {"unentschieden": 8, "gleich": 6, "besser": 2}
    assert dict(by_cell["qubo|0.5"]) == {"unentschieden": 9, "gleich": 4, "besser": 3} and dict(by_cell["qubo|1.0"]) == {"besser": 6, "unentschieden": 5, "gleich": 5}


def test_dichter_maxcut_ab_n30_standard_scheitert_bei_jedem_budget():
    for n in (30, 40, 60):
        cell = tab()[f"maxcut|0.9|{n}"]
        for c in CS:
            assert cell["rows"][c]["diff_tun_std"][2] == "besser", (n, c)
            assert cell["rows"][c]["sa_std"][0] < 0.2 and cell["rows"][c]["sa_tun"][0] > 0.3, (n, c)
    r = tab()["maxcut|0.9|30"]["rows"]
    assert [round(r[c]["sa_std"][0], 2) for c in CS] == [0.00, 0.01, 0.10, 0.19]
    assert [round(r[c]["sa_tun"][0], 2) for c in CS] == [0.69, 0.88, 0.98, 0.94]
    assert [round(r[c]["tb_tun"][0], 2) for c in CS] == [0.83, 0.99, 0.99, 1.00]
    for c in CS:
        assert tab()["maxcut|0.9|40"]["rows"][c]["sa_std"][0] < 0.005


def test_duenner_maxcut_abstimmung_nur_bei_n60_und_kleinem_budget_gesichert():
    """Kernbotschaft: bis n = 40 kaum nötig (kein gesicherter Vorteil), bei n = 60 und kleinem Budget bringt sie etwas (c = 100: 0,36 gegen 0,51)."""
    for n in (20, 30, 40):
        assert all(tab()[f"maxcut|0.1|{n}"]["rows"][c]["diff_tun_std"][2] in ("gleich", "unentschieden") for c in CS), n
    r = tab()["maxcut|0.1|60"]["rows"]
    assert [r[c]["diff_tun_std"][2] for c in CS] == ["besser", "besser", "unentschieden", "unentschieden"]
    assert (round(r["100"]["sa_std"][0], 2), round(r["100"]["sa_tun"][0], 2)) == (0.36, 0.51)
    assert all(r[c]["sa_tun"][0] > r[c]["sa_std"][0] for c in CS)   # bei n = 60 bei allen vier Budgets höher


def test_skala_und_endtemperatur_von_hand():
    z = D.load("skala")["maxcut"]
    for key, (u, tend) in {"0.1|30": (2.88, 0.001), "0.1|60": (5.93, 0.034), "0.9|30": (26.12, 0.465), "0.9|60": (52.74, 0.684)}.items():
        dens, n = key.split("|")
        insts = IN.get_instances(IN.ROLE_EVAL, "maxcut", int(n), float(dens), 6)
        u_new = float(np.mean([AN.skala_u(i.A, i.g) for i in insts]))
        assert u_new == pytest.approx(z[key]["u"]) and round(u_new, 2) == u
        assert math.exp(-2 / (0.1 * u_new)) == pytest.approx(z[key]["p_acc_Tend"]) and round(z[key]["p_acc_Tend"], 3) == tend


def test_grad_kleiner_gleich_eins_im_zufallsgraphen():
    g = D.load("skala")["deg"]
    share = []
    for k in range(200):
        inst = IN.make_randpm(100, 180, AN.seed_of(IN.ROLE_EVAL, 77, k))
        share.append(float(np.mean((np.abs(inst.A) > 0).sum(axis=1) <= 1)))
    assert float(np.mean(share)) == pytest.approx(g["share_deg_le1_mean"]) and round(float(np.mean(share)), 3) == 0.122
    assert round(g["poisson"], 3) == 0.126


def test_raster_rand_und_uebertragung():
    n_edge = sum(any(c["tune"][x]["sa_edge"]) for c in tab().values() for x in CS)
    assert n_edge == 31
    from collections import Counter

    a, b = Counter(), Counter()
    for key, cell in tab().items():
        for c in CS:
            r = cell["rows"][c]
            if "sa_tra" in r:
                a[r["diff_tra_std"][2]] += 1
                b[r["diff_tun_tra"][2]] += 1
    assert dict(a) == {"besser": 18, "schlechter": 2, "gleich": 11, "unentschieden": 17} and sum(a.values()) == 48
    assert dict(b) == {"besser": 5, "gleich": 18, "unentschieden": 25} and sum(b.values()) == 48


# ------------------------------------------------------------------ Tabu gegen SA (Befund 4)
def test_tts_verhaeltnis_und_zaehlung():
    t = tab()
    ratio = {k: t[k]["tts"]["sa_tun"] / t[k]["tts"]["tb_tun"] for k in t}
    assert [round(ratio[f"maxcut|0.9|{n}"], 2) for n in (20, 30, 40, 60)] == [1.61, 1.53, 1.73, 2.11]
    assert round(ratio["maxcut|0.1|60"], 2) == 0.67
    weniger = sum(1 for r in ratio.values() if r > 1.001)
    gleich = sum(1 for r in ratio.values() if abs(r - 1) <= 0.001)
    mehr = sum(1 for r in ratio.values() if r < 0.999)
    assert (weniger, gleich, mehr) == (8, 5, 3)
    assert [round(ratio[f"maxcut|0.1|{n}"], 2) for n in (20, 30, 40)] == [1.12, 1.92, 1.80]   # dünner Max-Cut: Tabu günstiger, nur n = 60 kehrt um
    assert round(ratio["qubo|0.5|60"], 2) == 1.06 and round(ratio["qubo|1.0|60"], 2) == 0.97   # nahe 1, in der Zählung 8 / 3 enthalten
    assert sum(1 for k in t if EV.tts_at_floor(t[k], int(k.split("|")[2]))) == 4   # beide am kleinsten möglichen Wert (c = 100)
    assert sorted(k for k in t if abs(ratio[k] - 1) <= 0.001 and not EV.tts_at_floor(t[k], int(k.split("|")[2]))) == ["qubo|0.5|40"]
    for k in t:   # kleinster möglicher Wert ist B = 100 n: darunter kann nichts liegen
        n = int(k.split("|")[2])
        assert t[k]["tts"]["sa_tun"] >= 100 * n - 1e-6 and t[k]["tts"]["tb_tun"] >= 100 * n - 1e-6


# ------------------------------------------------------------------ Gitter (Befund 5)
def test_gitter_verdikte_und_knoten():
    from collections import Counter

    g = D.load("gitter")
    cnt = Counter()
    for key, (d, s, lab) in g["verdicts"].items():
        L, other, meth, c = key.split("|")
        a = np.array(g["cells"][f"grid|{L}"]["rows"][f"{meth}|{c}"][2])
        b = np.array(g["cells"][f"{other}|{L}"]["rows"][f"{meth}|{c}"][2])
        dd, ss = EV.diff_se(a, b)
        assert dd == pytest.approx(d) and ss == pytest.approx(s) and EV.verdict_grid(dd, ss) == lab, key
        cnt[lab] += 1
    assert dict(cnt) == {"Gitter schwerer": 10, "unentschieden": 54} and sum(cnt.values()) == 64

    def n_schwerer(L, other, meth):
        return sum(1 for c in CS if g["verdicts"][f"{L}|{other}|{meth}|{c}"][2] == "Gitter schwerer")

    assert [n_schwerer(10, "rand", "SA"), n_schwerer(10, "ring", "SA"), n_schwerer(10, "rand", "Tabu"), n_schwerer(10, "ring", "Tabu")] == [4, 3, 1, 0]
    assert [n_schwerer(12, "rand", "SA"), n_schwerer(12, "ring", "SA"), n_schwerer(12, "rand", "Tabu"), n_schwerer(12, "ring", "Tabu")] == [1, 1, 0, 0]
    assert sum(n_schwerer(L, o, m) for L in (6, 8) for o in ("rand", "ring") for m in ("SA", "Tabu")) == 0
    for L, (a, b, c) in {10: (2, 25, 27), 12: (7, 272, 321)}.items():
        assert [g["cells"][f"{k}|{L}"]["nodes_med"] for k in ("grid", "rand", "ring")] == [a, b, c]
    for cell in g["cells"].values():
        assert cell["proven"] == 6 and len(cell["nodes"]) == 6
    sa = {k: round(g["cells"][f"{k}|10"]["rows"]["SA|3000"][0], 2) for k in ("grid", "rand", "ring")}
    assert sa == {"grid": 0.71, "rand": 0.98, "ring": 0.95}
    assert all(0.10 <= g["cells"][f"rand|{L}"]["deg_le1"] <= 0.12 for L in (6, 8, 10, 12))
    assert round(g["cells"]["rand|10"]["deg_le1"], 2) == 0.11 and g["cells"]["grid|10"]["deg_le1"] == 0.0 and g["cells"]["ring|10"]["deg_le1"] == 0.0


# ------------------------------------------------------------------ Frustration (Befund 6)
def test_frustration_und_min_cut():
    f = D.load("frust")["cells"]
    assert [round(f[f"A|{n}"]["rows"]["3000"][0], 2) for n in (40, 64)] == [0.94, 0.78]
    assert [round(f[f"B|{n}"]["rows"]["3000"][0], 2) for n in (40, 64)] == [1.00, 0.95]
    assert [round(f[f"C|{n}"]["rows"]["3000"][0], 2) for n in (40, 64)] == [1.00, 1.00]
    assert [round(f[f"D|{n}"]["rows"]["3000"][0], 2) for n in (40, 64)] == [1.00, 0.90]
    for cell in f.values():
        assert cell["proven"] == 6
    for n in (40, 64):
        a = f[f"A|{n}"]
        ratio = a["milp_wall_med_ms"] / a["cut_ms_med"]
        assert 5 < ratio < 40, ratio      # Band; Befund: etwa 13 (Zeiten hängen an Rechner und Last)
        assert 0.1 < a["cut_ms_med"] < 1.0 and 3.0 < a["milp_wall_med_ms"] < 8.0    # Band: etwa 0,3 ms und 4 bis 5 ms
    assert 20 < f["B|40"]["milp_wall_med_ms"] < 400 and 80 < f["B|64"]["milp_wall_med_ms"] < 1000   # Band: etwa 80 und 240 ms
    # README: B und D etwa 7- bis 56-mal langsamer als A und C (Median der Wandzeit, beide n)
    ratios = [f[f"{a}|{n}"]["milp_wall_med_ms"] / f[f"{b}|{n}"]["milp_wall_med_ms"] for n in (40, 64) for a in "BD" for b in "AC"]
    assert round(min(ratios)) == 7 and round(max(ratios)) == 56


# ------------------------------------------------------------------ Persistenz (Befund 7)
def test_persistenz_aus_den_einzelwerten():
    p = D.load("persistenz")
    exp = {"qubo|0.1": (0.99, 1.00), "qubo|0.3": (0.82, 0.82), "qubo|0.5": (0.36, 0.37), "qubo|1.0": (0.0, 0.0),   # auf zwei Stellen gerundet, wie in der README
           "maxcut|0.1": (0.0, 0.52), "maxcut|0.5": (0.0, 0.0), "maxcut|0.9": (0.0, 0.0)}
    for key, (s, w) in exp.items():
        cell = p["cells"][key]
        ms, ss = EV.mean_se(cell["strong_inst"])
        mw, sw = EV.mean_se(cell["weak_inst"])
        assert len(cell["strong_inst"]) == 20
        assert abs(ms - s) < 0.0051 and abs(mw - w) < 0.0051, key
        assert all(a <= b + 1e-12 for a, b in zip(cell["strong_inst"], cell["weak_inst"]))   # starke Menge liegt in der schwachen
    assert p["cells"]["qubo|0.5"]["no_strong"] == 8 and p["cells"]["maxcut|0.1"]["sharp"] == 8
    g = p["generator"]
    assert [round(g[d]["diag_nonzero"][0], 3) for d in ("0.1", "0.3")] == [0.997, 0.894]
    assert [round(g[d]["diag_prob"][0], 3) for d in ("0.1", "0.3")] == [0.756, 0.751]
    # d = 0,3: Differenz 0,14 ± 0,07, etwa 2 Standardfehler (nur knapp gesichert); d = 0,1: deutlich
    for d, (diff, se, z_lo, z_hi) in {"0.1": (0.24, 0.03, 8.0, 10.0), "0.3": (0.14, 0.07, 1.8, 2.2)}.items():
        a, b = g[d]["diag_nonzero"], g[d]["diag_prob"]
        dd, ss = a[0] - b[0], math.sqrt(a[1] ** 2 + b[1] ** 2)
        assert abs(dd - diff) < 0.006 and z_lo < dd / ss < z_hi, d
    assert round(math.sqrt(g["0.3"]["diag_nonzero"][1] ** 2 + g["0.3"]["diag_prob"][1] ** 2), 2) == 0.07
    assert round(float(np.mean(p["cells"]["qubo|0.3"]["strong_inst"])), 2) == 0.82   # die 20 Hauptinstanzen


# ------------------------------------------------------------------ Landschaft (Befund 8)
def test_landschaft_spearman_neu_gerechnet():
    from scipy.stats import spearmanr

    ls = D.load("landschaft")
    rows = ls["rows"]
    rho_p, rho_s = {}, {}
    for fam, dens in CELLS:
        for n in (12, 16, 20):
            rr = [r for r in rows if (r["fam"], r["dens"], r["n"]) == (fam, dens, n)]
            y = [r["sa_p_c30"] for r in rr]
            if len(rr) < 4 or np.ptp(y) < 1e-12:
                continue
            xp = [r["p_ground"] for r in rr]
            xs = [r["strict_min_classes"] for r in rr]
            if np.ptp(xp) > 1e-12:
                rho_p[(fam, dens, n)] = float(spearmanr(xp, y).statistic)
            if np.ptp(xs) > 1e-12:
                rho_s[(fam, dens, n)] = float(spearmanr(xs, y).statistic)
    assert len(rho_p) == 12 and sum(1 for v in rho_p.values() if v > 0) == 12
    assert round(float(np.median(list(rho_p.values()))), 2) == 0.58
    assert round(float(np.median(list(rho_s.values()))), 2) == -0.28
    q = [v for k, v in rho_s.items() if k[0] == "qubo"]
    m = [v for k, v in rho_s.items() if k[1] == 0.9]
    assert len(q) == 6 and all(v < 0 for v in q) and len(m) == 3 and all(v > 0 for v in m) and not [k for k in rho_s if k[:2] == ("maxcut", 0.1)]
    assert round(min(m), 2) == 0.09 and round(max(m), 2) == 1.0
    assert ls["spearman"]["n_p"] == 12 and ls["spearman"]["pos_p"] == 12
    assert all(r["strict_min_classes"] == 0 for r in rows if (r["fam"], r["dens"]) == ("maxcut", 0.1))
    assert {n: len([r for r in rows if r["n"] == n and r["fam"] == "qubo" and r["dens"] == 0.5]) for n in (12, 16, 20)} == {12: 10, 16: 8, 20: 4}


def test_landschaft_text_nennt_nur_gemessenes():
    t = EV.text_landscape(D.load("landschaft"))
    assert "0,58 über 12 auswertbare Zellen, 12 davon positiv" in t and "-0,28" in t or "−0,28" in t
    assert "+0,09 bis +1,0" in t and "in allen sechs Zellen unter null (in einer davon praktisch null" in t
    rho = D.load("landschaft")["spearman"]["cells"]
    q = [v["rho_strict"] for k, v in rho.items() if k.startswith("qubo")]
    assert len(q) == 6 and all(v < 0 for v in q) and sum(1 for v in q if abs(v) < 0.01) == 1 and round(max(q), 2) == -0.01   # „eine davon praktisch null: −0,01“


# ------------------------------------------------------------------ Presets: Name und Hilfe stimmen (Befund 9)
def _preset(name):
    p = C.PRESETS[name]
    fam, dens = C.CELLS[p["cell"]]
    return p, fam, dens, tab()[f"{fam}|{dens}|{p['n']}"], D.proof(fam, dens, p["n"])


def test_preset_beweis_gelingt_und_scheitert():
    for name in ("Beweis gelingt: dünner Max-Cut, n = 60", "Beweis gelingt: dichter Max-Cut, n = 20"):
        assert _preset(name)[4]["proven"] == 6, name
    assert _preset("Beweis scheitert: dichtes Zufalls-QUBO, n = 40")[4]["proven"] == 0
    assert _preset("Standardfall: dichter Max-Cut, n = 30")[4]["proven"] == 0
    for name in ("Beweis gelingt: dünner Max-Cut, n = 60", "Beweis gelingt: dichter Max-Cut, n = 20"):
        assert "10 s" in C.PRESET_HELP[name] and "alle 6" in C.PRESET_HELP[name]


def test_preset_standardfall_und_strohmann_verdikt_besser():
    p, fam, dens, t, pr = _preset("Standardfall: dichter Max-Cut, n = 30")
    r = t["rows"][str(p["c"])]
    assert r["diff_tun_std"][2] == "besser" and r["sa_std"][0] < 0.02 and r["sa_tun"][0] > 0.8
    p, fam, dens, t, pr = _preset("Strohmann: dichtes Zufalls-QUBO, n = 60, c = 100")
    r = t["rows"][str(p["c"])]
    assert p["c"] == 100 and r["diff_tun_std"][2] == "besser" and r["sa_std"][0] < 0.1 and r["sa_tun"][0] > 0.9


def test_preset_standard_reicht():
    p, fam, dens, t, pr = _preset("Standard reicht: dünner Max-Cut, n = 30")
    r = t["rows"][str(p["c"])]
    assert r["diff_tun_std"][2] == "gleich" and r["sa_std"][0] == r["sa_tun"][0] and r["sa_std_inst"] == r["sa_tun_inst"]
    assert p["einst"] == "Standard"


def test_preset_alles_am_deckel():
    p, fam, dens, t, pr = _preset("Alles am Deckel: dichtes Zufalls-QUBO, n = 20, c = 1000")
    r = t["rows"][str(p["c"])]
    assert p["c"] == 1000
    for k in ("sa_std", "sa_tun", "tb_tun", "tb_std"):
        assert r[k][0] >= 0.99, k
    kind, text = EV.text_strohmann("x", p["n"], p["c"], r, p["einst"])
    assert "Deckeneffekt" in text   # Standard = 1,000 ist nicht mehr zu überbieten


def test_preset_gitter():
    g = D.load("gitter")["verdicts"]
    p = C.PRESETS["Gitter schwerer: L = 10, c = 1000"]
    code = C.GCLASS_CODE[p["gclass"]]
    assert (p["L"], p["gc"], code) == (10, 1000, "rand")
    assert g["10|rand|SA|1000"][2] == "Gitter schwerer" and g["10|rand|Tabu|1000"][2] == "Gitter schwerer"
    p = C.PRESETS["Gitter ohne gesicherten Unterschied: L = 12, c = 3000"]
    assert (p["L"], p["gc"]) == (12, 3000)
    assert g["12|rand|SA|3000"][2] == "unentschieden" and g["12|rand|Tabu|3000"][2] == "unentschieden"


def test_preset_klasse_a():
    p = C.PRESETS["Klasse A: exakt per Min-Cut, n = 64"]
    f = D.load("frust")["cells"]["A|64"]
    assert p["frust"].startswith("A") and p["frust_n"] == 64 and p["c"] == 3000
    assert f["rows"]["3000"][0] < 1.0 and f["cut_ms_med"] is not None and f["proven"] == 6


# ------------------------------------------------------------------ Erzeugerskript und Rechenprobe
def test_erzeugerskript_check_ist_gruen():
    import qae_make_tables as T

    assert T.check_sections(["beweis", "tabelle", "zwischen", "skala", "gitter", "frust", "persistenz", "landschaft"]) == 0


def test_meta_und_laufbedingungen():
    for name in ("beweis", "tabelle", "gitter", "frust", "persistenz", "landschaft"):
        m = D.load(name)["meta"]
        assert m["OMP_NUM_THREADS"] == "1" and m["python"].startswith("3.14")
    assert D.load("tabelle")["grid_size"] == 36 and D.load("tabelle")["cs"] == [100, 300, 1000, 3000]
    assert D.load("tabelle")["K"] == 6 and D.load("tabelle")["runs"] == 40 and D.load("tabelle")["K_tune"] == 8 and D.load("tabelle")["runs_tune"] == 12


def test_kernbotschaft_gleich_in_readme_und_app_und_jede_zahl():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- BEGIN kernbotschaft -->")[1].split("<!-- END kernbotschaft -->")[0].strip()
    assert block == C.KERNBOTSCHAFT
    assert "C.KERNBOTSCHAFT" in (ROOT / "app.py").read_text(encoding="utf-8")
    g = D.load("gitter")
    # n = 60 dünn, n = 24 dicht: Beweisgrenze (siehe oben); Gitter L = 10: 2 gegen 25 Knoten
    assert g["cells"]["grid|10"]["nodes_med"] == 2 and g["cells"]["rand|10"]["nodes_med"] == 25
    assert sum(1 for c in CS if g["verdicts"][f"10|rand|SA|{c}"][2] == "Gitter schwerer") == 4
    assert sum(1 for c in CS if g["verdicts"][f"10|rand|Tabu|{c}"][2] == "Gitter schwerer") == 1
    assert sum(1 for c in CS if g["verdicts"][f"10|ring|SA|{c}"][2] == "Gitter schwerer") == 3   # gegen den Graphen mit Mindestgrad 2
    assert all(cell["proven"] == 6 for k, cell in g["cells"].items() if k.endswith("|10"))   # beide bewiesen
    assert "bei n = 27 keine" in C.KERNBOTSCHAFT and "7,0 s von 10 s" in C.KERNBOTSCHAFT
    assert round(D.proof("maxcut", 0.9, 24)["wall_max"], 1) == 7.0 and D.proof("maxcut", 0.9, 27)["proven"] == 0


def test_readme_testzahl_und_footer():
    import re
    import subprocess

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"(\d+) Tests, ohne Netz", readme)
    assert m, "Testzahl fehlt in der README"
    out = subprocess.run([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True, timeout=120).stdout
    assert f"{m.group(1)} tests collected" in out
    assert readme.rstrip().endswith("Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).")


def test_groessen_und_feste_temperatur_wie_in_den_texten():
    g = D.load("gitter")
    assert max(cell["n"] for k, cell in g["cells"].items() if k.startswith("grid|")) == 144
    assert max(cell["n"] for cell in g["cells"].values()) == 144
    assert "Gitter bis L = 12 (144 Spins)" in C.KERNBOTSCHAFT
    fest = [(key, c) for key, cell in tab().items() for c, t in cell["tune"].items() if t["sa"][0] == t["sa"][1]]
    dicht = [(key, c) for key, c in fest if key.startswith("maxcut|0.9|") and int(key.split("|")[2]) >= 30]
    assert (len(fest), len(dicht), len(tab()) * len(CS)) == (21, 9, 64)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for text in (readme, app):
        assert "n ≤ 60, 6 je Zelle" not in text and "Mehrfachtests ist nicht korrigiert" in text
    assert "21 der 64 abgestimmten Einstellungen" in readme and "9 von 12" in readme
