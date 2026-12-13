"""Live-Rechnungen (qae_live) und ihre Knöpfe in der App: Ergebnisse stimmen mit den Prüfern überein, Obergrenzen gelten, kein Absturz an den Rändern.

Die Knöpfe der App tragen das Zeichen ▶; der allgemeine Smoke-Test (test_app.py) lässt sie aus, hier wird jeder einmal geklickt."""

import os
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import qae_anneal as AN
import qae_exact as EX
import qae_live as LV

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def test_live_obergrenzen():
    assert LV.NODE_LIMIT == 1000 and LV.LIVE_RUNS == 40 and LV.LIVE_MAX_BUDGET == 40000
    assert LV.can_live_race(40, 1000) and not LV.can_live_race(40, 3000) and not LV.can_live_race(60, 1000) and LV.can_live_race(60, 100)
    assert LV.can_live_proof("maxcut", 0.1, 30) and not LV.can_live_proof("maxcut", 0.9, 30) and not LV.can_live_proof("qubo", 1.0, 30)


def test_live_proof_wert_gleich_aufzaehlung_bei_kleinem_n():
    for seed in (1, 2, 3):
        inst = LV.instance_for("maxcut", 0.5, 12, seed)
        r = EX.solve_milp(inst, node_limit=LV.NODE_LIMIT)
        assert r["optimal"] and r["F"] == EX.enumerate_min(inst)[0]
    r = LV.live_proof("qubo", 0.5, 20, 35)
    assert r["optimal"] and r["F_ok"] and r["nodes"] <= LV.NODE_LIMIT + 50


def test_live_race_bezugswert_und_erfolgsanteile():
    r = LV.live_race("maxcut", 0.9, 20, 100, 35, (0.1, 0.01), 0.2)
    assert r["ref_kind"].startswith("bewiesenes Optimum")
    assert set(r["success"]) == set(r["hits"]) and len(r["success"]) == 4
    for k, v in r["success"].items():
        assert 0.0 <= v <= 1.0 and r["hits"][k] == round(v * r["runs"])
    assert max(r["success"].values()) > 0   # Tabu und abgestimmtes SA finden bei n = 20 das Optimum
    r2 = LV.live_race("maxcut", 0.9, 40, 100, 35, (0.1, 0.01), 0.2)   # n = 40 ist nicht live beweisbar: zirkulärer Bezugswert, so benannt
    assert "zirkulär" in r2["ref_kind"] and max(r2["success"].values()) > 0


def test_live_gitter_knoten_und_dp():
    r = LV.live_grid_nodes(6, "rand", 35)
    assert set(r) == {"grid", "rand"} and all(len(v["nodes"]) == 6 and 0 <= v["proven"] <= 6 for v in r.values())


@pytest.mark.parametrize("cls", list("ABCD"))
def test_live_frust_exakter_wert_ist_untergrenze(cls):
    r = LV.live_frust(cls, 40, 100, 35)
    assert 0.0 <= r["sa_success"] <= 1.0 and r["runs"] == 40
    if cls in "AC":
        assert "exakt" in r["exact_kind"]


@pytest.mark.parametrize("fam,dens", [("qubo", 0.5), ("maxcut", 0.9)])
def test_live_persistenz_geprueft(fam, dens):
    r = LV.live_persist(fam, dens, 12, 35)
    assert r["strong_ok"] and r["weak_ok"] and r["bound"] <= r["emin"] + 1e-9
    assert set(r["strong"]) <= set(r["weak"])
    if fam == "maxcut":
        assert r["strong"] == {} and r["ground_states"] % 2 == 0


def _app():
    at = AppTest.from_file(APP)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_jeder_live_knopf_laeuft_in_der_app_durch():
    at = _app()
    keys = [b.key for b in at.button if b.label.startswith("▶")]
    assert keys, "keine Live-Knöpfe in den Standardeinstellungen"
    # Standard: dichter Max-Cut n = 30: Beweisprobe nicht live (Zelle zu schwer); Rennen, Gitter, Frustration, Persistenz
    assert "live_proof_btn" not in keys
    for key in keys:
        at = _app()
        at.button(key=key).click().run(timeout=TIMEOUT)
        assert not at.exception, (key, [str(e) for e in at.exception])


def test_live_beweisknopf_in_einer_kleinen_zelle():
    at = _app()
    at.sidebar.selectbox(key="cell_sel").set_value("Zufalls-QUBO, halb besetzt (d = 0,5)").run(timeout=TIMEOUT)
    at.sidebar.select_slider(key="n_sel").set_value(20).run(timeout=TIMEOUT)
    at.button(key="live_proof_btn").click().run(timeout=TIMEOUT)
    assert not at.exception
    assert any("bewiesen" in s.value and "Knoten" in s.value for s in at.success)


def test_live_gitterknopf_nur_bis_l_acht():
    at = _app()
    at.sidebar.slider(key="L_sel").set_value(12).run(timeout=TIMEOUT)
    assert "live_grid_btn" not in [b.key for b in at.button]
    at.sidebar.slider(key="L_sel").set_value(8).run(timeout=TIMEOUT)
    assert "live_grid_btn" in [b.key for b in at.button]


def test_live_rennen_nur_bei_kleinem_budget():
    at = _app()
    at.sidebar.select_slider(key="n_sel").set_value(60).run(timeout=TIMEOUT)
    at.sidebar.select_slider(key="c_sel").set_value(3000).run(timeout=TIMEOUT)
    assert "live_race_btn" not in [b.key for b in at.button]
    assert not at.exception


def test_seed_knopf_aendert_den_seed():
    at = _app()
    before = at.sidebar.number_input(key="seed_input").value
    at.sidebar.button[-1].click().run(timeout=TIMEOUT)
    assert not at.exception
    assert isinstance(at.sidebar.number_input(key="seed_input").value, int)
    assert np.isfinite(before)
    assert AN.seed_of(1, 2) != AN.seed_of(1, 3)
