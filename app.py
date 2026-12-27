"""Annealing gegen exakt – wann gewinnt die Heuristik? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Messungen sind eingefroren (data/*.json, Erzeuger tools/qae_make_tables.py); live gerechnet wird nur Kleines (höchstens etwa 10 s je Klick).
Lauffähig mit: streamlit run app.py
"""

import math

import streamlit as st

import qae_anneal as AN
import qae_constants as C
import qae_data as D
import qae_evaluation as EV
import qae_instances as IN
import qae_live as LV
import qae_visualization as V
from qae_layout import dunkles_design, kopf_css
from qae_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    options,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Annealing gegen exakt – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _proof_live(fam, dens, n, seed):
    return LV.live_proof(fam, dens, n, seed)


@st.cache_data(show_spinner=False)
def _race_live(fam, dens, n, c, seed, sa, tabu):
    return LV.live_race(fam, dens, n, c, seed, sa, tabu)


@st.cache_data(show_spinner=False)
def _grid_live(L, other, seed):
    return LV.live_grid_nodes(L, other, seed)


@st.cache_data(show_spinner=False)
def _frust_live(cls, n, c, seed):
    return LV.live_frust(cls, n, c, seed)


@st.cache_data(show_spinner=False)
def _persist_live(fam, dens, n, seed):
    return LV.live_persist(fam, dens, n, seed)


@st.cache_data(show_spinner=False)
def _skala(fam, dens, n):
    insts = IN.get_instances(IN.ROLE_EVAL, fam, n, dens, EV.K_INST)
    return sum(AN.skala_u(i.A, i.g) for i in insts) / len(insts)


def fmt(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in qae_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Annealing gegen exakt – wann gewinnt die Heuristik?")
st.markdown(
    """
**Annealing** (Simulated Annealing, SA) und **Tabu-Suche** sind Heuristiken: Sie finden schnell gute Lösungen, beweisen aber nichts. Ein **exakter Löser** (hier HiGHS über `scipy`)
liefert dagegen den Beweis, solange die Instanz nicht zu groß oder zu dicht ist. Die Demo misst auf **erfundenen Instanzen** (bis n = 60, je Zelle 6 Instanzen), **wann** die Heuristik
einen Wert liefert, den der Löser in 10 s nicht beweist, und **wann nur ihre Voreinstellung** verliert. Im Mittelpunkt stehen drei Fragen: Größe und Dichte, Einstellung, Familie der Instanz.

**Kernbotschaft.** @@KERN@@

Weiter unten: **🔬 Experiment 1 bis 3**, zwei Reiter, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
""".replace("@@KERN@@", C.KERNBOTSCHAFT)
)

with st.expander("So funktionieren die drei Verfahren", expanded=True):
    st.markdown(
        """
Alle Verfahren minimieren dieselbe Größe, die Energie $F(s)$ eines Ising-Modells mit Spins $s_i \\in \\{-1,+1\\}$. Bei **Max-Cut** (einen Graphen in zwei Hälften teilen, möglichst viele Kanten
zwischen den Hälften) gilt $F = m - 2\\cdot\\text{Schnitt}$: **ein Schnitt weniger heißt $\\Delta F = +2$.**

| Verfahren | Was es tut | Was es liefert |
|---|---|---|
| **Simulated Annealing** (SA) | Schlägt einen zufälligen Spin-Flip vor und nimmt ihn an, wenn er $F$ senkt, sonst mit Wahrscheinlichkeit $e^{-\\Delta F / T}$ (Metropolis-Regel). Die Temperatur $T$ sinkt geometrisch von $T_0$ auf $T_\\text{end}$. | Einen guten Wert, ohne Beweis. |
| **Tabu-Suche** | Legt in jeder Runde den besten erlaubten Spin um, auch wenn $F$ steigt; ein eben umgelegter Spin ist für einige Runden gesperrt (Tabu). | Einen guten Wert, ohne Beweis. |
| **HiGHS** (`scipy.optimize.milp`) | Löst das Problem als gemischt-ganzzahliges Programm (Branch and Bound), die Produkte $x_i x_j$ ersetzt durch eine Hilfsvariable mit Ungleichungen. | Den Wert **und** den Beweis, wenn er fertig wird. |

**Standard** heißt hier: $T_0 = 1{,}0\\,u$ und $T_\\text{end} = 0{,}1\\,u$ (Festlegung dieser Demo, nicht aus der Literatur; $u$ ist die mittlere Betragssumme einer Zeile der Kopplungen, bei Max-Cut der
mittlere Grad), Tabu-Dauer $0{,}2\\,n$ (gerundet, plus eine Zufallszahl von 0 bis 3 je Zug). **Abgestimmt** heißt: aus 36 Paaren $(T_0, T_\\text{end})$ je Budget das beste, gewählt auf anderen Instanzen als die Messung. Das **Budget** $c$ zählt $\\Delta$-Bewertungen:
$B = c\\cdot n$. **Erfolg** ist der Anteil der Läufe, die den Bezugswert erreichen (von HiGHS als optimal gemeldetes Optimum, sonst „bester gefundener“).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Zelle und Verfahren (Ergebnis, Experiment 1 und 2)**")
    cell = st.selectbox("Familie und Dichte", options("cell_sel"), key="cell_sel", help="Max-Cut: Graph mit Kantenwahrscheinlichkeit p. Zufalls-QUBO: ganzzahlige Koeffizienten ±1 bis ±100, Anteil d der Nebendiagonalen besetzt.")
    n = st.select_slider("Knotenzahl n", options("n_sel"), key="n_sel", help="Zahl der Spins beziehungsweise Variablen.")
    c = st.select_slider("Budget c (B = c · n Δ-Bewertungen)", options("c_sel"), key="c_sel", help="Je größer c, desto länger sucht die Heuristik.")
    einst = st.radio("Einstellung des Annealings", options("einst_sel"), key="einst_sel",
                     help="Standard: T0 = 1,0 u und Tend = 0,1 u. Abgestimmt: das beste von 36 Paaren auf getrennten Instanzen. Übertragen: die bei n = 30 gewählte Einstellung, unverändert bei diesem n.")
    st.markdown("**Live-Instanz**")
    seed = st.number_input("Zufalls-Seed der Live-Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.markdown("**Gitter (Experiment 3)**")
    L = st.slider("Gitterseite L (n = L²)", C.L_MIN, C.L_MAX, step=C.L_STEP, key="L_sel", help="L × L Spins mit ±J-Kopplungen, offener Rand.")
    gclass = st.selectbox("Vergleichsgraph", options("gclass_sel"), key="gclass_sel", help="Gleiche Knoten- und Kantenzahl wie das Gitter, ±J-Kopplungen.")
    gc = st.select_slider("Budget c im Experiment 3", options("gc_sel"), key="gc_sel")
    st.markdown("**Reiter (Experiment 4 und 5)**")
    frust = st.selectbox("Klasse (Frustration)", options("frust_sel"), key="frust_sel")
    frust_n = st.select_slider("Spins im Reiter 4", options("frust_n_sel"), key="frust_n_sel", help="Live gerechnet wird nur n = 40.")
    pers_n = st.slider("Variablen im Reiter 5 (Aufzählung 2^n)", C.PERS_N_MIN, C.PERS_N_MAX, step=C.PERS_N_STEP, key="pers_n_sel")

sync_query_params({"cell_sel": cell, "n_sel": int(n), "c_sel": int(c), "einst_sel": einst, "seed_input": int(seed), "L_sel": int(L), "gclass_sel": gclass, "gc_sel": int(gc),
                   "frust_sel": frust, "frust_n_sel": int(frust_n), "pers_n_sel": int(pers_n)})

fam, dens = C.CELLS[cell]
tab = D.table(fam, dens, n)
prf = D.proof(fam, dens, n)
row = tab["rows"][str(c)]
tune = tab["tune"][str(c)]
shown = {"Standard": "sa_std", "abgestimmt": "sa_tun", "von n = 30 übertragen": "sa_tra"}[einst]
if shown not in row:  # bei n = 30 gibt es keine Übertragung: abgestimmt und übertragen sind dasselbe
    shown = "sa_tun"

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.caption(f"{cell}, n = {n}, Budget c = {c} (B = {f'{c * n:,}'.replace(',', '.')} Δ-Bewertungen je Lauf), 6 Instanzen, 40 Läufe je Instanz. Eingefroren gemessen.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("HiGHS: bewiesen", f"{prf['proven']} von {EV.K_INST}", delta=f"Median {fmt(prf['wall_med'], 2)} s (nur dieser Rechner)", delta_color="off")
m2.metric("SA Standard: Erfolg", fmt(row["sa_std"][0]), delta="Referenz", delta_color="off")
m3_key = shown if shown != "sa_std" else "sa_tun"   # bei Einstellung „Standard“ steht hier zum Vergleich das abgestimmte SA
m3.metric(f"{C.VARIANTS[m3_key]}: Erfolg", fmt(row[m3_key][0]), delta=f"{EV.sde(row[m3_key][0] - row['sa_std'][0])} gegen SA Standard", delta_color="normal")
m4.metric("Tabu abgestimmt: Erfolg", fmt(row["tb_tun"][0]), delta=f"{EV.sde(row['tb_tun'][0] - row['sa_std'][0])} gegen SA Standard", delta_color="normal")
st.plotly_chart(V.build_success({k: row[k] for k in C.VARIANTS if k in row}, shown), width="stretch", key="main_chart")
ref_txt = ("von HiGHS als optimal gemeldetes Optimum (10 s; Zielwert vom eigenen Prüfer nachgerechnet)" if prf["proven"] == EV.K_INST else
           f"von HiGHS als optimal gemeldetes Optimum bei {prf['proven']} von {EV.K_INST} Instanzen, sonst bester gefundener Wert (zirkulär, kein Beweis)" if prf["proven"] else
           "bester gefundener Wert aller Läufe und der HiGHS-Zwischenlösung (zirkulär, kein Beweis)")
st.caption(f"Bezugswert: {ref_txt}. Balken: Mittel über 6 Instanzen, Striche: Standardfehler; Umrandung: die gewählte Einstellung. "
           f"Abgestimmte Einstellung bei diesem c: ($T_0$-Faktor, $T_\\text{{end}}$-Faktor) = ({EV.gde(tune['sa'][0])}; {EV.gde(tune['sa'][1])}), Tabu-Dauer {EV.gde(tune['tabu'])} · n"
           + ("; beide Faktoren gleich heißt feste Temperatur, ohne Abkühlen" if tune["sa"][0] == tune["sa"][1] else "")
           + ("; liegt am Rand des Rasters (Untergrenze dessen, was Abstimmen erreichen könnte)." if any(tune["sa_edge"]) else "."))

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Gewinnt hier das Annealing?")
kind, text = EV.text_core(cell, n, c, prf, tab)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wo endet der Beweis?")
st.caption("HiGHS (scipy, Standardeinstellung, ein Faden, Zeitgrenze 10 s, `mip_rel_gap = 0`) auf 6 erfundenen Instanzen je Zelle. Eingefroren; die Grenze hängt an Zeitgrenze und Rechner.")
ns = D.proof_ns(fam, dens)
ks = [D.proof(fam, dens, x)["proven"] for x in ns]
st.plotly_chart(V.build_proof(ns, ks, n), width="stretch", key="proof_chart")
head = "| Zelle | " + " | ".join(f"n = {x}" for x in (20, 24, 27, 30, 40, 60)) + " |\n|---|" + "---|" * 6 + "\n"
body = ""
for label, (f_, d_) in C.CELLS.items():
    cols = []
    for x in (20, 24, 27, 30, 40, 60):
        p = D.proof(f_, d_, x)
        cols.append(f"{p['proven']}/{EV.K_INST}" if p else "–")
    body += f"| {label} | " + " | ".join(cols) + " |\n"
st.markdown(head + body)
st.caption("Bewiesene Instanzen von 6 (– = nicht gemessen). Bei dichtem Max-Cut liegt die Grenze im gemessenen Lauf zwischen n = 24 und n = 27 (n = 25 und 26 nicht gemessen; unter Last kann die Zeitgrenze einzelne Instanzen kippen), bei dünnem erst über n = 60.")
kind, text = EV.text_proof(cell, n, prf)
getattr(st, kind)(text)
zj = D.load("zwischen")
zt = EV.text_zwischen(zj, fam, dens, n)
if zt:
    st.markdown(zt)
with st.expander("Alle Zellen ohne Beweis: Läufe gegen die Zwischenlösung von HiGHS"):
    st.markdown(EV.zwischen_table(zj, {f"{f_}|{d_}": label for label, (f_, d_) in C.CELLS.items()}))
    st.caption("Anteil der Läufe, die den Wert, den HiGHS nach 10 s als beste Lösung hat, strikt unterbieten (Mittel über 6 Instanzen / schlechteste Instanz). "
               "Gilt für dieses HiGHS in scipy mit Standardeinstellung, einem Faden und 10 s; ein anderer Löser oder mehr Zeit ändert die Zwischenlösung.")
if LV.can_live_proof(fam, dens, n):
    if st.button(f"▶ Live: HiGHS mit {LV.NODE_LIMIT} Knoten auf der Instanz mit Zufalls-Seed {int(seed)}", key="live_proof_btn"):
        with st.spinner("HiGHS rechnet (meist unter 3 s) …"):
            st.session_state["live_proof"] = (fam, dens, n, int(seed), _proof_live(fam, dens, n, int(seed)))
    lp = st.session_state.get("live_proof")
    if lp and lp[:4] == (fam, dens, n, int(seed)):
        r = lp[4]
        st.success(f"Live: in **{r['nodes']} Knoten** " + ("**bewiesen**" if r["optimal"] else "**nicht bewiesen** (Knotengrenze erreicht)") + f"; Zielwert F = {r['F']:.0f} (vom eigenen Prüfer bestätigt: {'ja' if r['F_ok'] else 'NEIN'}). "
                   f"{r['pairs']} Paare mit Kopplung. Wandzeit {r['wall']:.2f} s (nur dieser Rechner).")
else:
    st.caption("Live nur in kleinen Zellen (Familie, Dichte, n), in denen die Probe mit 1000 Knoten schnell genug bleibt: Max-Cut dünn n = 20 und 30, Max-Cut dicht n = 20, QUBO halb n = 20 und 30, QUBO dicht n = 20. Hier: nur eingefroren.")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Standard gegen abgestimmt (die Voreinstellung als Strohmann)")
st.caption("Ein Vergleich ist nur fair, wenn beide Verfahren abgestimmt sind. Hier steht die Standardeinstellung neben der abgestimmten (getrennte Zufalls-Seeds) und neben Tabu.")
rows_by_c = {str(x): {k: tab["rows"][str(x)][k] for k in C.VARIANTS if k in tab["rows"][str(x)]} for x in C.C_OPTIONS}
st.plotly_chart(V.build_success_vs_c(rows_by_c, C.C_OPTIONS, c), width="stretch", key="c_chart")
kind, text = EV.text_strohmann(cell, n, c, row, einst)
getattr(st, kind)(text)
u = _skala(fam, dens, n)
um = fmt(u, 2 if fam == "maxcut" else 1).replace(",", "{,}")   # in Formeln: Dezimalkomma ohne Zwischenraum
if fam == "maxcut":
    p_end = math.exp(-2 / (0.1 * u))
    ende = "Das Annealing bleibt bis zum Schluss heiß." if p_end > 0.1 else "Am Ende ist das Annealing praktisch eingefroren."
    st.markdown(f"**Die Skala $u$ und die Standard-Endtemperatur.** Hier ist $u = {um}$ (mittlerer Grad), die Standard-Endtemperatur $T_\\text{{end}} = 0{{,}}1\\,u = {fmt(0.1 * u, 2).replace(',', '{,}')}$. "
                f"Ein Schritt, der einen Schnitt kostet ($\\Delta F = +2$), wird am Ende noch mit Wahrscheinlichkeit $e^{{-2/T_\\text{{end}}}} = {fmt(p_end, 3).replace(',', '{,}')}$ angenommen. {ende}")
else:
    st.markdown(f"**Skala.** Hier ist $u = {um}$ (mittlere Betragssumme einer Zeile der Kopplungen und des Feldes); alle Temperaturen sind Faktoren dieser Größe. Es gilt $F = 4E$, $\\Delta F$ hat also die Einheit der vierfachen Koeffizienten.")
tts = tab["tts"]
st.caption(f"Δ-Bewertungen bis 99 % Erfolg mit Neustarts (TTS99, Median über 6 Instanzen, bestes c je Instanz, stetige Näherung, Median ohne Streuung): SA abgestimmt {EV.tts_text(tts['sa_tun'])}, Tabu abgestimmt {EV.tts_text(tts['tb_tun'])}; "
           f"Verhältnis SA ÷ Tabu = {EV.ratio_text(tts['sa_tun'], tts['tb_tun'])}."
           + (" Beide liegen am kleinsten möglichen Wert (c = 100): „gleich“ heißt hier nur Auflösung des Rasters." if EV.tts_at_floor(tab, n) else ""))
if LV.can_live_race(n, c):
    if st.button(f"▶ Live: je 40 Läufe auf der Instanz mit Zufalls-Seed {int(seed)}", key="live_race_btn"):
        with st.spinner(f"Vier Verfahren mal 40 Läufe (n = {n}, c = {c}) …"):
            st.session_state["live_race"] = (fam, dens, n, c, int(seed), _race_live(fam, dens, n, c, int(seed), tuple(tune["sa"]), float(tune["tabu"])))
    lr = st.session_state.get("live_race")
    if lr and lr[:5] == (fam, dens, n, c, int(seed)):
        r = lr[5]
        st.plotly_chart(V.build_live(r["success"], r["runs"]), width="stretch", key="live_chart")
        st.caption(f"Bezugswert dieser Instanz: {r['ref_kind']}, F = {r['ref']:.0f}. Eine Instanz ist kein Beleg; das Verdikt oben stammt aus 6 Instanzen. Eingefrorene Einstellung: SA ({EV.gde(tune['sa'][0])}; {EV.gde(tune['sa'][1])}), Tabu-Dauer {EV.gde(tune['tabu'])} · n.")
else:
    st.caption(f"Live nur bei c · n ≤ {LV.LIVE_MAX_BUDGET:,}".replace(",", ".") + " (sonst zu lang für die Cloud); hier eingefroren.")

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Planar gegen allgemein")
st.caption("±J-Gitter (offener Rand, kein Feld, „planar“ im Sinne: Gitter ohne Randverbindung) gegen einen Zufallsgraphen gleicher Knoten- und Kantenzahl, SA und Tabu mit Standardeinstellung. Eingefroren.")
gcode = C.GCLASS_CODE[gclass]
gj = D.load("gitter")
Ls = [x for x in range(C.L_MIN, C.L_MAX + 1, C.L_STEP)]
st.plotly_chart(V.build_grid(gj["cells"], Ls, gc, gclass, gcode), width="stretch", key="grid_chart")
kind, text = EV.text_grid(gj, L, gc, gclass, gcode)
getattr(st, kind)(text)
if L <= 8:
    if st.button(f"▶ Live: HiGHS-Knoten auf 6 Instanzen je Klasse (L = {L})", key="live_grid_btn"):
        with st.spinner("HiGHS rechnet auf 12 Instanzen …"):
            st.session_state["live_grid"] = (L, gcode, int(seed), _grid_live(L, gcode, int(seed)))
    lg = st.session_state.get("live_grid")
    if lg and lg[:3] == (L, gcode, int(seed)):
        r = lg[3]
        st.success(f"Live (Zähleinheit Knoten, Grenze {LV.NODE_LIMIT}): Gitter Median {r['grid']['nodes_med']:.0f} Knoten ({r['grid']['proven']} von 6 bewiesen), {gclass} Median {r[gcode]['nodes_med']:.1f} Knoten "
                   f"({r[gcode]['proven']} von 6 bewiesen). Bei so kleinem L ist der Unterschied klein oder gar keiner.")
else:
    st.caption("Live nur für L ≤ 8 (größere Gitter brauchen für den Vergleichsgraphen zu lange); hier eingefroren.")

st.markdown("---")

# --- Reiter --------------------------------------------------------------------------------------------------------------------------------

st.subheader("📑 Weitere Experimente")
tab4, tab5, tab6 = st.tabs(["Frustration und Min-Cut", "Persistenz (Roof Duality)", "Landschaft (eingefroren)"])

with tab4:
    st.markdown("Vier Klassen auf Zufallsgraphen mit $m = 2n$ Kanten: **A** Ferromagnet mit Zufallsfeld (per Min-Cut exakt, polynomial), **B** ±J ohne Feld, **C** eine Eichung von A ohne Feld (sieht aus wie B, ist aber nicht frustriert), **D** ±J mit Feld.")
    fj = D.load("frust")
    cls = C.FRUST_CODE[frust]
    st.plotly_chart(V.build_frust(fj["cells"], frust_n, "ABCD"), width="stretch", key="frust_chart")
    kind, text = EV.text_frust(fj, cls, frust_n, c)
    getattr(st, kind)(text)
    if frust_n == 40:
        if st.button(f"▶ Live: Klasse {cls}, n = 40, 40 Läufe SA Standard (c = {c})", key="live_frust_btn"):
            with st.spinner("Exakter Wert und 40 SA-Läufe …"):
                st.session_state["live_frust"] = (cls, c, int(seed), _frust_live(cls, 40, c, int(seed)))
        lf = st.session_state.get("live_frust")
        if lf and lf[:3] == (cls, c, int(seed)):
            r = lf[3]
            st.success(f"Live: exakter Wert F = {r['exact']:.0f} (Quelle: {r['exact_kind']}); HiGHS in {r['milp_nodes']} Knoten " + ("bewiesen" if r["milp_optimal"] else "nicht bewiesen")
                       + f"; SA Standard erreicht ihn in {r['sa_success'] * r['runs']:.0f} von {r['runs']} Läufen.")
    else:
        st.caption("Live nur für n = 40; n = 64 ist eingefroren.")

with tab5:
    st.markdown("**Roof Duality** (Hammer, Hansen und Simeone) legt aus einem Max-Flow-Netz manche Variablen vorab fest. Die **starke Menge** gilt in *allen* Grundzuständen, die **schwache Menge** passt zu *mindestens einem*. Beides ist hier gegen die Aufzählung aller $2^n$ Belegungen geprüft.")
    pj = D.load("persistenz")
    st.plotly_chart(V.build_persist({k.replace("qubo|", "QUBO d = ").replace("maxcut|", "Max-Cut p = ").replace(".", ","): v for k, v in pj["cells"].items()}), width="stretch", key="persist_chart")
    kind, text = EV.text_persist(pj, fam, dens)
    getattr(st, kind)(text)
    if st.button(f"▶ Live: Aufzählung aller 2^{pers_n} Belegungen, Zelle {cell}", key="live_persist_btn"):
        with st.spinner("Aufzählung und Max-Flow …"):
            st.session_state["live_persist"] = (fam, dens, pers_n, int(seed), _persist_live(fam, dens, pers_n, int(seed)))
    lq = st.session_state.get("live_persist")
    if lq and lq[:4] == (fam, dens, pers_n, int(seed)):
        r = lq[4]
        st.success(f"Live (n = {r['n']}): Schranke der Roof Duality {fmt(r['bound'], 1)}, tatsächliches Minimum {fmt(r['emin'], 1)} (QUBO-Energie E); {r['ground_states']} Grundzustände (bei Max-Cut doppelt gezählt: Spiegelung). "
                   f"Starke Menge: {len(r['strong'])} feste Variablen, geprüft: {'in allen Grundzuständen gleich' if r['strong_ok'] else 'FEHLER'}. "
                   f"Schwache Menge: {len(r['weak'])} feste Variablen, geprüft: {'mit mindestens einem Grundzustand vereinbar' if r['weak_ok'] else 'FEHLER'}.")
    gen = pj["generator"]
    st.caption("Der Anteil hängt am Erzeuger: " + "; ".join(f"Dichte {k.replace('.', ',')}: Diagonale immer ≠ 0 {fmt(v['diag_nonzero'][0])} gegen Diagonale nur mit Wahrscheinlichkeit d {fmt(v['diag_prob'][0])} (stark, 40 Instanzen, n = 20)" for k, v in gen.items()) + ".")

with tab6:
    lj = D.load("landschaft")
    st.markdown(EV.text_landscape(lj))

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Erfundene Instanzen, Verdikte aus 6 je Zelle** (Max-Cut und Zufalls-QUBO bis n = 60, Gitter bis 144 Spins, Frustration bis n = 64) | Die Aussagen gelten für diese Zellen und Erzeuger; für andere Dichten, Größen oder echte Daten ist nichts gemessen. Jedes Verdikt ist für sich geprüft, für Mehrfachtests ist nicht korrigiert: unter vielen Verdikten sind einzelne „besser“ oder „schwerer“ auch ohne Unterschied zu erwarten. | – |
| **HiGHS in `scipy`, Standardeinstellung, 10 s** | Ein anderer Löser, eine stärkere Formulierung oder mehr Zeit verschiebt die Beweisgrenze; die Grenze hängt auch am Rechner. | – |
| **Standard = (1,0; 0,1) · u** | Das ist eine Festlegung dieser Demo. Eine andere Voreinstellung gäbe andere Verdikte; „abgestimmt“ ist am Rand des Rasters eine Untergrenze. | – |
| **„Planar“ = ±J-Gitter, offener Rand, kein Feld** | Nur für dieses Gitter gemessen und nur mit HiGHS; ein Torus ist nicht planar. Das polynomiale Verfahren für planare Graphen ist hier nicht gebaut. | – |
| **Erfolg gegen den Bezugswert** | Wo nichts bewiesen ist, ist der Bezugswert der beste gefundene (zirkulär): „Erfolg“ ist dort relativ zu dem, was gefunden wurde. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben:** Kopplungen $J_{ij}$ (symmetrisch, $J_{ii} = 0$), Feld $h_i$, Konstante $c_0$. **Gesucht:** $s \in \{-1,+1\}^n$ mit minimaler Energie

$$F(s) = c_0 + \sum_i h_i s_i + \sum_{i<j} J_{ij}\, s_i s_j .$$

| Symbol | Bedeutung |
|---|---|
| $s_i$ | Spin, $+1$ oder $-1$ ($x_i = (1 + s_i)/2$ in der QUBO-Form) |
| $J_{ij}$, $h_i$ | Kopplung und Feld |
| $u$ | Skala: mittlere Betragssumme einer Zeile von $J$ plus $\lvert h_i \rvert$ (bei Max-Cut ohne Feld der mittlere Grad) |
| $B = c\,n$ | Budget in $\Delta$-Bewertungen (SA: Vorschläge; Tabu: $n$ je Runde) |

**Max-Cut:** $J_{ij} = 1$ je Kante, $F = m - 2\cdot\text{Schnitt}$. **Zufalls-QUBO:** $E(x) = \sum_i a_{ii}x_i + \sum_{i<j} a_{ij}x_ix_j$ mit ganzzahligen $a \in \{\pm 1,\dots,\pm 100\}$, $F = 4E$.

**Metropolis-Regel:** Ein Vorschlag mit Änderung $\Delta F$ wird angenommen, wenn $\Delta F \le T \cdot (-\ln U)$ mit $U$ gleichverteilt, das ist Wahrscheinlichkeit $\min(1, e^{-\Delta F/T})$. Temperatur $T_t = T_0\,(T_\text{end}/T_0)^{t/(B-1)}$.

**Linearisierung für HiGHS:** In Binärvariablen $x$ ist $F = \text{const} + \sum_i \ell_i x_i + \sum_{i<j} q_{ij}\, x_i x_j$. Für jedes Paar kommt eine Hilfsvariable $y_{ij} \in [0,1]$ dazu: bei $q_{ij} > 0$ nur $y_{ij} \ge x_i + x_j - 1$, bei $q_{ij} < 0$ nur $y_{ij} \le x_i$ und $y_{ij} \le x_j$. Die Zielfunktion ersetzt $x_ix_j$ durch $y_{ij}$.

**Roof Duality:** Die Posiform bekommt ein Max-Flow-Netz mit $2n + 2$ Knoten. Aus dem Restnetz folgt eine untere Schranke $L \le \min E$ und die starke Menge fester Variablen (in allen Grundzuständen gleich).

**Literatur.** An der Quelle gelesen: Dunning, Gupta und Silberholz (2018), What works best when? A systematic evaluation of heuristics for Max-Cut and QUBO, INFORMS J. Comput. 30 (Zusammenfassung, Einleitung, Teile der Abschnitte 3 und 4); Pardella und Liers (2008), Exact ground states of large two-dimensional planar Ising spin glasses, Phys. Rev. E 78 (Einleitung, Modell). Nicht im Volltext gelesen, vor Veröffentlichung am Original zu prüfen (Lesestufe in Klammern: K Kurzfassung, S Suchtreffer, G Gedächtnis): Barahona (1982), On the computational complexity of Ising spin glass models, J. Phys. A 15 (K); Hadlock (1975), Finding a maximum cut of a planar graph in polynomial time, SIAM J. Comput. 4 (S); Hammer, Hansen und Simeone (1984), Roof duality, complementation and persistency in quadratic 0–1 optimization, Math. Program. 28 (S); Boros und Hammer (2002), Pseudo-Boolean optimization, Discrete Appl. Math. 123 (S); Kirkpatrick, Gelatt und Vecchi (1983), Optimization by simulated annealing, Science 220 (G); Glover, Kochenberger und Alidaee (1998), Adaptive memory tabu search for binary quadratic programs, Management Science 44 (S).

Planare Graphen ohne Feld sind für Max-Cut polynomial lösbar (Hadlock: nichtnegative Gewichte; gemischte Vorzeichen: Barahona, Pardella und Liers); ein Feld macht auch das planare Modell NP-schwer. Dieses Verfahren ist hier **nicht** gebaut.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
