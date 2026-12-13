"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Satz.

Die Verdikte sind reine Funktionen von Zeilen der eingefrorenen Tabellen (kein Seed, kein Regler); hier bekommen sie Hand-Zeilen."""

import math

import pytest

import qae_evaluation as ev


def test_t_regel_grenzen():
    t = ev.T5
    assert ev.verdict_diff(0.0, 0.0) == "gleich"
    assert ev.verdict_diff(0.2, 0.0) == "besser"          # s = 0, d > 0: auf allen Instanzen gleich viel besser
    assert ev.verdict_diff(-0.2, 0.0) == "schlechter"
    assert ev.verdict_diff(t * 0.1 + 1e-9, 0.1) == "besser"
    assert ev.verdict_diff(t * 0.1 - 1e-9, 0.1) == "unentschieden"   # knapp unter der Schwelle
    assert ev.verdict_diff(-t * 0.1 - 1e-9, 0.1) == "schlechter"
    assert ev.verdict_diff(-t * 0.1 + 1e-9, 0.1) == "unentschieden"
    assert ev.verdict_diff(0.0, 0.05) == "unentschieden"   # Mittel 0, aber Streuung: nicht „gleich“


def test_beweis_verdikt():
    assert ev.verdict_beweis(6) == "bewiesen"
    assert ev.verdict_beweis(0) == "nicht bewiesen"
    for k in range(1, 6):
        assert ev.verdict_beweis(k) == "die Zeitgrenze entscheidet"


def test_gitter_verdikt_grenzen():
    t = ev.T5
    assert ev.verdict_grid(-t * 0.1 - 1e-9, 0.1) == "Gitter schwerer"
    assert ev.verdict_grid(-t * 0.1 + 1e-9, 0.1) == "unentschieden"
    assert ev.verdict_grid(t * 0.1 + 1e-9, 0.1) == "Gitter leichter"
    assert ev.verdict_grid(0.0, 0.0) == "unentschieden"   # kein „gleich“ beim Gitter: zwei verschiedene Instanzgruppen


def test_mean_se_von_hand():
    m, s = ev.mean_se([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert m == pytest.approx(0.5)
    assert s == pytest.approx(math.sqrt(0.3) / math.sqrt(6))   # Stichprobenvarianz 0,3
    assert ev.mean_se([0.7]) == (0.7, 0.0)


def test_diff_se_unabhaengig():
    d, s = ev.diff_se([1.0, 1.0, 1.0], [0.0, 1.0, 0.0])
    assert d == pytest.approx(2 / 3)
    assert s == pytest.approx(math.sqrt(0.0 + (math.sqrt(1 / 3) / math.sqrt(3)) ** 2))


def test_zahlen_mit_komma():
    assert ev.de(0.5) == "0,500" and ev.de(12.345, 1) == "12,3"
    assert ev.sde(0.25) == "+0,250" and ev.sde(-0.25) == "−0,250" and ev.gde(0.03) == "0,03" and ev.gde(0.0001) == "0,0001" and ev.gde(1.0) == "1"
    assert ev.tts_text(math.inf).startswith("unendlich")
    assert ev.tts_text(1234.4) == "1.234" and ev.tts_text(37932.0) == "37.932" and ev.tts_text(300.0) == "300"
    assert ev.ratio_text(1.0, math.inf).startswith("nicht berechenbar")
    assert ev.ratio_text(300.0, 150.0) == "2,00"


def _row(std, tun, d, s, verdict, **extra):
    row = {"sa_std": [std, 0.0], "sa_tun": [tun, 0.0], "tb_tun": [0.5, 0.0], "diff_tun_std": [d, s, verdict]}
    row.update(extra)
    return row


@pytest.mark.parametrize("v,kind,frag", [("besser", "success", "nachweisbar besser"), ("schlechter", "warning", "nachweisbar unter dem Standard"),
                                         ("gleich", "info", "genau denselben Erfolg"), ("unentschieden", "info", "kein Unterschied gesichert")])
def test_text_strohmann_je_zweig(v, kind, frag):
    k, text = ev.text_strohmann("Zelle", 30, 300, _row(0.2, 0.7, 0.5, 0.1, v), "abgestimmt")
    assert k == kind and frag in text and f": {v}." in text
    assert "0,200" in text and "0,700" in text and "+0,500 ± 0,100" in text


def test_text_strohmann_deckeneffekt_nur_bei_standard_gleich_eins():
    k, text = ev.text_strohmann("Z", 20, 1000, _row(1.0, 1.0, 0.0, 0.05, "unentschieden"), "Standard")
    assert "Deckeneffekt" in text
    k, text = ev.text_strohmann("Z", 20, 1000, _row(0.9, 0.9, 0.0, 0.05, "unentschieden"), "Standard")
    assert "Deckeneffekt" not in text


def test_text_strohmann_uebertragung():
    row = _row(0.2, 0.7, 0.5, 0.1, "besser", diff_tra_std=[0.1, 0.05, "unentschieden"], diff_tun_tra=[0.4, 0.05, "besser"])
    _, text = ev.text_strohmann("Z", 40, 300, row, "von n = 30 übertragen")
    assert "Übertragen von n = 30 gegen Standard: unentschieden" in text and "neu abgestimmt gegen übertragen: besser" in text
    _, text30 = ev.text_strohmann("Z", 30, 300, _row(0.2, 0.7, 0.5, 0.1, "besser"), "von n = 30 übertragen")
    assert "ist die übertragene Einstellung die abgestimmte" in text30
    _, text_ohne = ev.text_strohmann("Z", 40, 300, row, "abgestimmt")
    assert "Übertragen" not in text_ohne


def test_text_proof_je_zweig():
    k, t = ev.text_proof("Z", 20, {"proven": 6, "wall_med": 0.17})
    assert k == "success" and "bewiesen** (6 von 6" in t and "0,17 s" in t
    k, t = ev.text_proof("Z", 60, {"proven": 0, "wall_med": 10.01})
    assert k == "warning" and "0 von 6" in t and "zirkulär" in t
    k, t = ev.text_proof("Z", 27, {"proven": 3, "wall_med": 8.0})
    assert k == "info" and "3 von 6" in t and "Zeitgrenze entscheidet" in t
    k, t = ev.text_proof("Z", 24, {"proven": 6, "wall_med": 4.64, "wall_max": 7.0})   # langsamste Instanz nahe der Zeitgrenze: Hinweis auf die Last
    assert k == "success" and "langsamste Instanz brauchte 7,0 s von 10 s" in t and "Unter Last kann die Zeitgrenze einzelne Instanzen kippen" in t
    k, t = ev.text_proof("Z", 20, {"proven": 6, "wall_med": 0.17, "wall_max": 0.5})
    assert "langsamste Instanz" not in t


def test_text_core_je_zweig():
    tab = {"rows": {"300": {"sa_std": [0.1, 0.0], "sa_tun": [0.6, 0.0], "tb_tun": [0.9, 0.0]}}}
    k, t = ev.text_core("Z", 30, 300, {"proven": 6, "wall_med": 1.0}, tab)
    assert k == "info" and "keine Heuristik kann ihn unterbieten" in t and "0,600" in t and "0,900" in t and "0,100" in t
    assert "von HiGHS als optimal gemeldet" in t and "kein Lauf der Messung tat es" in t
    k, t = ev.text_core("Z", 30, 300, {"proven": 0, "wall_med": 10.0}, tab)
    assert k == "warning" and "zirkulär" in t and "Median" not in t
    k, t = ev.text_core("Z", 30, 300, {"proven": 2, "wall_med": 9.0}, tab)
    assert k == "info" and "2 von 6" in t


def test_tts_am_boden():
    assert ev.tts_at_floor({"tts": {"sa_tun": 3000.0, "tb_tun": 3000.0}}, 30)
    assert not ev.tts_at_floor({"tts": {"sa_tun": 3000.0, "tb_tun": 9000.0}}, 30)
    assert not ev.tts_at_floor({"tts": {"sa_tun": 3000.0, "tb_tun": math.inf}}, 30)
