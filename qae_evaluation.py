"""Kennzahlen und Verdikte (reine Funktionen). Die Verdikte der App sind Funktionen der eingefrorenen Messtabellen (data/*.json) und hängen nur an den Zahlen,
nie an einer Reglerstellung allein; jeder Satz ist in jeder Reglerstellung wahr (Ränder, Fall ohne Effekt, Gleichstand).

t-Regel (6 Instanzen je Zelle, 5 Freiheitsgrade, t = 2,571): Differenz d mit Standardfehler s heißt
  „besser“ wenn d − t·s > 0, „schlechter“ wenn d + t·s < 0, „gleich“ wenn d = 0 und s = 0 (auf allen Instanzen gleich), sonst „unentschieden“ (kein gesicherter Unterschied).
Beweiszahl k von K = 6 Instanzen: K bewiesen, 0 nicht bewiesen, sonst entscheidet die Zeitgrenze.
"""

from __future__ import annotations

import math

import numpy as np

T5 = 2.571  # t-Quantil 0,975 bei 5 Freiheitsgraden
K_INST = 6


def mean_se(v):
    """Mittel und Standardfehler des Mittels (ddof = 1) über die Instanzen."""
    v = np.asarray(v, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0)


def verdict_diff(d, s, t=T5):
    """besser / schlechter / gleich / unentschieden für eine gepaarte Differenz d mit Standardfehler s."""
    if d == 0 and s == 0:
        return "gleich"
    if d - t * s > 0:
        return "besser"
    if d + t * s < 0:
        return "schlechter"
    return "unentschieden"


def verdict_beweis(k, K=K_INST):
    """„bewiesen“ bei k = K, „nicht bewiesen“ bei k = 0, sonst „die Zeitgrenze entscheidet“."""
    if k == K:
        return "bewiesen"
    if k == 0:
        return "nicht bewiesen"
    return "die Zeitgrenze entscheidet"


def verdict_grid(d, s, t=T5):
    """Gitter minus Vergleichsklasse (Differenz der Erfolge d, Standardfehler s der Differenz): Gitter schwerer / leichter / unentschieden."""
    if d + t * s < 0:
        return "Gitter schwerer"
    if d - t * s > 0:
        return "Gitter leichter"
    return "unentschieden"


def diff_se(a, b):
    """Differenz zweier unabhängiger Mittel (Gruppe a minus Gruppe b) mit Standardfehler sqrt(se_a² + se_b²)."""
    ma, sa = mean_se(a)
    mb, sb = mean_se(b)
    return ma - mb, math.sqrt(sa**2 + sb**2)


# ------------------------------------------------------------------------------------------------------------------------------ Texte der App
def de(x, nd=3):
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def sde(x, nd=3):
    """Zahl mit Vorzeichen (echtes Minuszeichen) und Dezimalkomma."""
    return f"{x:+.{nd}f}".replace(".", ",").replace("-", "−")


def gde(x):
    """Faktor ohne überflüssige Nullen, Dezimalkomma (0,03; 0,0001)."""
    return f"{x:g}".replace(".", ",")


def tts_text(x):
    """TTS99 für die Anzeige: unendlich (nie erfolgreich) oder ganze Zahl mit Punkt als Tausendertrenner."""
    if math.isinf(x):
        return "unendlich (nie erfolgreich)"
    return f"{round(x):,}".replace(",", ".")


def ratio_text(a, b):
    if math.isinf(a) or math.isinf(b) or b == 0:
        return "nicht berechenbar (mindestens ein Verfahren nie erfolgreich)"
    return de(a / b, 2)


def tts_at_floor(tab, n):
    """Liegen die TTS99 von SA und Tabu beide am kleinsten möglichen Wert (Budget c = 100, B = 100 n)? Dann heißt „gleich“ nur Auflösung des Rasters."""
    floor = 100.0 * n
    return all(abs(tab["tts"][k] - floor) / floor < 0.01 for k in ("sa_tun", "tb_tun"))


def text_proof(cell, n, prf, K=K_INST):
    k = prf["proven"]
    w = de(prf["wall_med"], 2)
    if k == K:
        slow = prf.get("wall_max")
        near = (f" Die langsamste Instanz brauchte {de(slow, 1)} s von 10 s: Unter Last kann die Zeitgrenze einzelne Instanzen kippen." if slow is not None and slow >= 5.0 else "")
        return "success", (f"**{cell}, n = {n}: bewiesen** ({k} von {K} Instanzen). HiGHS liefert hier das Optimum samt Beweis; Median der Wandzeit {w} s "
                           f"(nur diese Implementierung auf diesem Rechner).{near} Ein Heuristik-Rennen um den besseren Wert gibt es hier nicht: bewiesen ist bewiesen.")
    if k == 0:
        return "warning", (f"**{cell}, n = {n}: nicht bewiesen** (0 von {K} Instanzen in 10 s). HiGHS liefert hier nur eine Zwischenlösung; das Optimum ist offen. "
                           f"Der Bezugswert der Heuristiken ist der beste gefundene Wert (zirkulär, kein Beweis).")
    return "info", (f"**{cell}, n = {n}: {k} von {K} Instanzen bewiesen.** Die Zeitgrenze entscheidet: Bei längerer Zeit oder auf einem anderen Rechner kann die Zahl abweichen "
                    f"(Median der Wandzeit {w} s, nur dieser Rechner).")


def text_strohmann(cell, n, c, row, einst):
    d, s, v = row["diff_tun_std"]
    std, tun = row["sa_std"][0], row["sa_tun"][0]
    head = f"**Abgestimmt gegen Standard ({cell}, n = {n}, c = {c}): {v}.** Standard {de(std)}, abgestimmt {de(tun)}, gepaarte Differenz {sde(d)} ± {de(s)} (Standardfehler, 6 Instanzen, t-Regel)."
    if v == "besser":
        kind, tail = "success", " Hier ist die Abstimmung nachweisbar besser als die Standardwerte dieser Demo."
    elif v == "schlechter":
        kind, tail = "warning", " Hier liegt die abgestimmte Einstellung nachweisbar unter dem Standard (auf den Abstimm-Instanzen war die gewählte Einstellung mindestens so gut wie der Standard, auf diesen 6 Mess-Instanzen nicht)."
    elif v == "gleich":
        kind, tail = "info", " Beide Einstellungen erreichen auf allen 6 Instanzen genau denselben Erfolg."
    else:
        kind, tail = "info", " Mit 6 Instanzen ist kein Unterschied gesichert."
        if std >= 0.9995:
            tail += " Der Standard erreicht schon 1,000, mehr ist nicht möglich (Deckeneffekt)."
    extra = ""
    if einst == "von n = 30 übertragen":
        if "diff_tra_std" in row:
            dt, st_, vt = row["diff_tra_std"]
            du, su, vu = row["diff_tun_tra"]
            extra = (f" **Übertragen von n = 30 gegen Standard: {vt}** (Differenz {sde(dt)} ± {de(st_)}); neu abgestimmt gegen übertragen: {vu} (Differenz {sde(du)} ± {de(su)}).")
        else:
            extra = " Bei n = 30 ist die übertragene Einstellung die abgestimmte."
    return kind, head + tail + extra


def text_core(cell, n, c, prf, tab):
    k = prf["proven"]
    row = tab["rows"][str(c)]
    a = f"HiGHS beweist hier {k} von {K_INST} Instanzen in 10 s" + (" (Median %s s)" % de(prf["wall_med"], 2) if k == K_INST else "") + "."
    b = (f" Bei Budget c = {c} erreichen abgestimmtes SA {de(row['sa_tun'][0])}, Tabu abgestimmt {de(row['tb_tun'][0])} und SA Standard {de(row['sa_std'][0])} der Läufe den Bezugswert.")
    if k == K_INST:
        return "info", a + " Der Bezugswert ist von HiGHS als optimal gemeldet: keine Heuristik kann ihn unterbieten (kein Lauf der Messung tat es)." + b
    if k == 0:
        return "warning", a + " Der Bezugswert ist der beste gefundene Wert (zirkulär): Die Heuristiken liefern hier Werte ohne Beweis, und ihr Erfolg ist relativ zu dem, was gefunden wurde." + b
    return "info", a + " Wo nichts bewiesen ist, ist der Bezugswert der beste gefundene (zirkulär)." + b


def text_grid(gj, L, c, other_label, other_code):
    cells = gj["cells"]
    g, o = cells[f"grid|{L}"], cells[f"{other_code}|{L}"]
    parts = []
    for meth in ("SA", "Tabu"):
        d, s, lab = gj["verdicts"][f"{L}|{other_code}|{meth}|{c}"]
        mg, mo = g["rows"][f"{meth}|{c}"][0], o["rows"][f"{meth}|{c}"][0]
        txt = {"Gitter schwerer": "auf dem Gitter ist der Erfolg gesichert niedriger", "Gitter leichter": "auf dem Gitter ist der Erfolg gesichert höher",
               "unentschieden": "kein gesicherter Unterschied (6 Instanzen)"}[lab]
        parts.append(f"**{meth} Standard, c = {c}:** Gitter {de(mg)}, {other_label} {de(mo)}: **{lab}** ({txt}; Differenz {sde(d)} ± {de(s)}).")
    nodes = (f" HiGHS (Knoten, Median über 6 Instanzen): Gitter {g['nodes_med']} ({g['proven']} von 6 bewiesen), {other_label} {o['nodes_med']} ({o['proven']} von 6 bewiesen).")
    return "info", f"L = {L} (n = {L * L}). " + " ".join(parts) + nodes


def text_frust(fj, cls, n, c):
    cell = fj["cells"][f"{cls}|{n}"]
    m, se = cell["rows"][str(c)][0], cell["rows"][str(c)][1]
    if cls == "A":
        ratio = cell["milp_wall_med_ms"] / cell["cut_ms_med"] if cell["cut_ms_med"] else float("nan")
        head = (f"**Klasse A ist mit Min-Cut exakt in polynomialer Zeit lösbar** (Median {de(cell['cut_ms_med'], 2)} ms; HiGHS {de(cell['milp_wall_med_ms'], 1)} ms, "
                f"{cell['proven']} von 6 bewiesen; Verhältnis HiGHS ÷ Min-Cut {de(ratio, 0)}, verschiedene Verfahren auf gleichen Instanzen, nur dieser Rechner).")
    elif cls == "C":
        head = "**Klasse C ist eine Eichung von A ohne Feld:** ohne Frustration, der Grundzustand ist $-\\sum|J|$ bekannt."
    else:
        head = f"**Klasse {cls}:** HiGHS beweist {cell['proven']} von 6 Instanzen in 10 s; Bezugswert: {cell['kind']}."
    if m < 0.95 and cls == "A":
        tail = f" SA Standard erreicht bei c = {c} den Bezugswert in {de(m)} ± {de(se)} der Läufe: polynomial lösbar heißt nicht, dass Annealing es immer findet."
    else:
        tail = f" SA Standard erreicht bei c = {c} den Bezugswert in {de(m)} ± {de(se)} der Läufe."
    return "info", head + tail


def text_persist(pj, fam, dens):
    cell = pj["cells"][f"{fam}|{dens}"]
    st_, wk = cell["strong"], cell["weak"]
    head = (f"**{'Max-Cut' if fam == 'maxcut' else 'Zufalls-QUBO'} {de(dens, 1)}, n = 20, 20 Instanzen:** starke Menge {de(st_[0])} ± {de(st_[1])} der Variablen fest "
            f"({cell['no_strong']} von 20 Instanzen ohne feste Variable), schwache Menge {de(wk[0])} ± {de(wk[1])} ({cell['no_weak']} von 20 ohne).")
    if fam == "maxcut":
        head += " Bei Max-Cut ist die starke Menge immer leer: Jede Belegung und ihr Spiegelbild haben dieselbe Energie, also ist keine Variable in allen Grundzuständen gleich (ein Satz der Spiegelung, kein Messergebnis)."
    return "info", head


def text_landscape(lj):
    rows = lj["rows"]
    lines = ["Aufzählung aller $2^n$ Belegungen (n = 12, 16, 20; 10, 8 und 4 Instanzen je Zelle). **Strikte Minima** sind Belegungen, deren sämtliche Nachbarn (ein Spin umgelegt) strikt schlechter sind; "
             "Spiegelbilder zählen bei Max-Cut einfach. Ohne strikte Minima (dünner Max-Cut) gibt es Plateaus gleich guter Nachbarn. **Zufalls-Abstieg:** aus einer zufälligen Startbelegung wird immer ein zufälliger verbessernder Spin "
             "umgelegt, bis keiner mehr verbessert. SA mit der bei n = 16 abgestimmten Einstellung, Budget c = 30. Mittel über die Instanzen.", "",
             "| Familie | n | strikte Minima | P(Abstieg endet im Optimum) | SA-Erfolg (c = 30) |", "|---|---|---|---|---|"]
    for fam, dens in (("maxcut", 0.1), ("maxcut", 0.9), ("qubo", 0.5), ("qubo", 1.0)):
        for n in (12, 16, 20):
            rr = [r for r in rows if r["fam"] == fam and r["dens"] == dens and r["n"] == n]
            if rr:
                lines.append(f"| {'Max-Cut' if fam == 'maxcut' else 'QUBO'} {de(dens, 1)} | {n} | {de(sum(r['strict_min_classes'] for r in rr) / len(rr), 1)} | "
                             f"{de(sum(r['p_ground'] for r in rr) / len(rr), 3)} | {de(sum(r['sa_p_c30'] for r in rr) / len(rr), 3)} |")
    sp = lj["spearman"]
    lines += ["", f"**Rangkorrelation (Spearman) innerhalb der Zellen** zwischen dem SA-Erfolg und der Wahrscheinlichkeit des Zufalls-Abstiegs, im Optimum zu enden: Median {de(sp['median_p'], 2)} über {sp['n_p']} auswertbare Zellen, "
              f"{sp['pos_p']} davon positiv. Mit 4 bis 10 Instanzen je Zelle ist ein einzelner Wert (bei 4 Instanzen auch ±1,0) kein Beleg, die Richtung über alle Zellen ist ein Hinweis. "
              f"Die Zahl strikter Minima allein ordnet die Instanzen nicht einheitlich: Bei Max-Cut dicht liegt die Rangkorrelation im Bereich +0,09 bis +1,0, bei Zufalls-QUBO in allen sechs Zellen unter null (in einer davon praktisch null; "
              f"Median über alle auswertbaren Zellen {de(sp['median_strict'], 2)})."]
    return "\n".join(lines)


def zwischen_table(zj, cell_labels):
    """Markdown-Tabelle: Anteil der Läufe (c = 300), die die Zwischenlösung von HiGHS nach 10 s strikt unterbieten; je Zelle der Mittelwert und das Minimum über die 6 Instanzen.
    cell_labels: {Schlüssel „fam|dens“: Anzeigename}."""
    lines = ["| Zelle | n | SA Standard (Mittel / schlechteste Instanz) | SA abgestimmt | Tabu abgestimmt |", "|---|---|---|---|---|"]
    for key, cell in zj["cells"].items():
        fam, dens, n = key.split("|")
        r = cell["rows"]
        fmt = lambda name: f"{de(r[name]['mean'], 3)} / {de(r[name]['min'], 3)}"  # noqa: E731  (drei Stellen: 0,825 wird sonst als 0,82 gerundet)
        lines.append(f"| {cell_labels[fam + '|' + dens]} | {n} | {fmt('SA Standard')} | {fmt('SA abgestimmt')} | {fmt('Tabu abgestimmt')} |")
    return "\n".join(lines)


def text_zwischen(zj, fam, dens, n):
    """Ein Satz zur gewählten Zelle oder None, wenn dort alles bewiesen ist (kein Vergleich mit einer Zwischenlösung nötig)."""
    cell = zj["cells"].get(f"{fam}|{dens}|{n}")
    if cell is None:
        return None
    r = cell["rows"]
    return (f"**Gegen die Zwischenlösung von HiGHS nach 10 s** (Budget c = 300, 40 Läufe je Instanz): Im Mittel unterbieten {de(r['SA Standard']['mean'], 3)} der Läufe von SA Standard, "
            f"{de(r['SA abgestimmt']['mean'], 3)} von SA abgestimmt und {de(r['Tabu abgestimmt']['mean'], 3)} von Tabu abgestimmt sie strikt; auf der schlechtesten der 6 Instanzen sind es "
            f"{de(r['SA Standard']['min'], 3)}, {de(r['SA abgestimmt']['min'], 3)} und {de(r['Tabu abgestimmt']['min'], 3)}.")
