"""Plotly-Figuren (alle Achsen fest, fixedrange; Farben aus qae_constants). Die Figuren zeigen nur eingefrorene Messwerte oder übergebene Live-Werte."""

from __future__ import annotations

import plotly.graph_objects as go

import qae_constants as C

FONT = dict(size=13)


def _layout(fig, title, ytitle, yrange, xtitle=None, height=360):
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=height, margin=dict(l=50, r=20, t=50, b=50), font=FONT, legend=dict(orientation="h", y=-0.25),
                      barmode="group", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(title_text=ytitle, range=yrange, fixedrange=True, gridcolor="rgba(128,128,128,0.25)")
    fig.update_xaxes(title_text=xtitle, fixedrange=True)
    return fig


def build_proof(ns, ks, selected_n, K=6):
    """Balken: bewiesene Instanzen von K je n (HiGHS, 10 s); die gewählte Größe ist dunkel."""
    cols = [C.COLOR_TUN if n == selected_n else "rgba(120,120,120,0.55)" for n in ns]
    fig = go.Figure(go.Bar(x=[str(n) for n in ns], y=ks, marker_color=cols, text=[f"{k}/{K}" for k in ks], textposition="outside", name="bewiesen"))
    return _layout(fig, "Wie viele der 6 Instanzen beweist HiGHS in 10 s?", "bewiesen (von 6)", [0, K + 1], "Knotenzahl n", 320)


def build_success(rows, selected):
    """Balken mit Standardfehler: Erfolg je Verfahren bei einem Budget. rows: {Schlüssel: (Mittel, Standardfehler)}."""
    keys = [k for k in C.VARIANTS if k in rows]
    fig = go.Figure()
    for k in keys:
        m, se = rows[k]
        fig.add_trace(go.Bar(x=[C.VARIANTS[k]], y=[m], error_y=dict(type="data", array=[se], visible=True), marker_color=C.VARIANT_COLORS[k], name=C.VARIANTS[k],
                             marker_line_width=3 if k == selected else 0, marker_line_color="#000000", showlegend=False, text=[f"{m:.2f}"], textposition="outside"))
    return _layout(fig, "Erfolg je Verfahren (Anteil der Läufe, die den Bezugswert erreichen)", "Erfolg", [0, 1.15])


def build_success_vs_c(rows_by_c, cs, selected_c):
    """Linien: Erfolg über dem Budget c je Verfahren (Mittel über 6 Instanzen, Fehlerbalken = Standardfehler)."""
    fig = go.Figure()
    for k in C.VARIANTS:
        if all(k in rows_by_c[str(c)] for c in cs):
            fig.add_trace(go.Scatter(x=[str(c) for c in cs], y=[rows_by_c[str(c)][k][0] for c in cs], error_y=dict(type="data", array=[rows_by_c[str(c)][k][1] for c in cs], visible=True),
                                     mode="lines+markers", name=C.VARIANTS[k], line=dict(color=C.VARIANT_COLORS[k])))
    fig.add_vline(x=str(selected_c), line_dash="dot", line_color="rgba(128,128,128,0.7)")
    return _layout(fig, "Erfolg über dem Budget c (B = c · n Δ-Bewertungen)", "Erfolg", [0, 1.1], "Budget c")


def build_live(success, runs):
    """Balken der Live-Läufe einer Instanz (Anteil der Läufe, die den Bezugswert erreichen)."""
    names = list(success)
    colors = [C.COLOR_STD, C.COLOR_TUN, C.COLOR_TABU_STD, C.COLOR_TABU][: len(names)]
    fig = go.Figure(go.Bar(x=names, y=[success[k] for k in names], marker_color=colors, text=[f"{success[k] * runs:.0f}/{runs}" for k in names], textposition="outside"))
    return _layout(fig, "Diese Instanz, live", "Anteil der Läufe am Bezugswert", [0, 1.15], height=320)


def build_grid(cells, L_values, c, other_label, other_code):
    """Gruppierte Balken je L: Erfolg von SA und Tabu (Standard) auf Gitter und Vergleichsgraph. cells: Gitter-JSON['cells']."""
    fig = go.Figure()
    for meth, dash in (("SA", None), ("Tabu", "x")):
        for cls, name, col in (("grid", "±J-Gitter", C.COLOR_GRID), (other_code, other_label, C.COLOR_OTHER if other_code == "rand" else C.COLOR_RING)):
            ys = [cells[f"{cls}|{L}"]["rows"][f"{meth}|{c}"][0] for L in L_values]
            es = [cells[f"{cls}|{L}"]["rows"][f"{meth}|{c}"][1] for L in L_values]
            fig.add_trace(go.Bar(x=[f"L = {L}" for L in L_values], y=ys, error_y=dict(type="data", array=es, visible=True), name=f"{meth}, {name}", marker_color=col,
                                 marker_pattern_shape=dash or ""))
    return _layout(fig, f"Gitter gegen {other_label}: Erfolg bei Budget c = {c}", "Erfolg", [0, 1.15])


def build_frust(cells, n, cls_codes):
    """Linien: Erfolg von SA Standard über dem Budget für die Klassen A bis D."""
    fig = go.Figure()
    cols = {"A": C.COLOR_TUN, "B": C.COLOR_STD, "C": C.COLOR_TABU, "D": C.COLOR_GRID}
    for cl in cls_codes:
        cell = cells[f"{cl}|{n}"]["rows"]
        fig.add_trace(go.Scatter(x=[str(c) for c in C.C_OPTIONS], y=[cell[str(c)][0] for c in C.C_OPTIONS], error_y=dict(type="data", array=[cell[str(c)][1] for c in C.C_OPTIONS], visible=True),
                                 mode="lines+markers", name=f"Klasse {cl}", line=dict(color=cols[cl])))
    return _layout(fig, f"SA Standard auf den Klassen A bis D (n = {n})", "Erfolg", [0, 1.1], "Budget c")


def build_persist(cells):
    """Balken: Anteil fester Variablen, starke und schwache Menge, je Zelle (n = 20, Mittel über 20 Instanzen)."""
    names = list(cells)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[cells[k]["strong"][0] for k in names], error_y=dict(type="data", array=[cells[k]["strong"][1] for k in names], visible=True),
                         name="starke Menge (in allen Grundzuständen)", marker_color=C.COLOR_TUN))
    fig.add_trace(go.Bar(x=names, y=[cells[k]["weak"][0] for k in names], error_y=dict(type="data", array=[cells[k]["weak"][1] for k in names], visible=True),
                         name="schwache Menge (mit mindestens einem Grundzustand vereinbar)", marker_color=C.COLOR_GRID))
    return _layout(fig, "Anteil fester Variablen durch Roof Duality (n = 20)", "Anteil fester Variablen", [0, 1.1])
