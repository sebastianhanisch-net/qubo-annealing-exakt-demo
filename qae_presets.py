"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import qae_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None  # kleinster beziehungsweise erster zulässiger Wert
    hi: object = None  # größter beziehungsweise letzter zulässiger Wert
    options: tuple | None = None  # bei Auswahlreglern die erlaubten Werte (der Permalink nimmt nur diese an)


def _opt(url, caster, default, options):
    return SettingSpec(url, caster, default, options[0], options[-1], tuple(options))


SETTING_SPECS = {
    "cell_sel": _opt("zelle", str, C.DEFAULTS["cell"], C.CELL_OPTIONS),
    "n_sel": _opt("n", int, C.DEFAULTS["n"], C.N_OPTIONS),
    "c_sel": _opt("c", int, C.DEFAULTS["c"], C.C_OPTIONS),
    "einst_sel": _opt("einst", str, C.DEFAULTS["einst"], C.EINST_OPTIONS),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "L_sel": SettingSpec("L", int, C.DEFAULTS["L"], C.L_MIN, C.L_MAX),
    "gclass_sel": _opt("graph", str, C.DEFAULTS["gclass"], C.GCLASS_OPTIONS),
    "gc_sel": _opt("gc", int, C.DEFAULTS["gc"], C.C_OPTIONS),
    "frust_sel": _opt("klasse", str, C.DEFAULTS["frust"], C.FRUST_OPTIONS),
    "frust_n_sel": _opt("fn", int, C.DEFAULTS["frust_n"], C.FRUST_N_OPTIONS),
    "pers_n_sel": SettingSpec("pn", int, C.DEFAULTS["pers_n"], C.PERS_N_MIN, C.PERS_N_MAX),
}
PRESET_KEYS = {"cell": "cell_sel", "n": "n_sel", "c": "c_sel", "einst": "einst_sel", "seed": "seed_input", "L": "L_sel", "gclass": "gclass_sel", "gc": "gc_sel",
               "frust": "frust_sel", "frust_n": "frust_n_sel", "pers_n": "pers_n_sel"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return list(SETTING_SPECS[state_key].options)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen; Auswahlregler nur mit erlaubten Werten, Zahlenregler auf die Grenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.options is not None:
                if value not in spec.options:
                    continue
            else:
                value = max(spec.lo, min(spec.hi, value))
            if state_key in ("L_sel", "pers_n_sel"):
                step = C.L_STEP if state_key == "L_sel" else C.PERS_N_STEP
                value = spec.lo + round((value - spec.lo) / step) * step
                value = max(spec.lo, min(spec.hi, value))
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler; was das Preset nicht nennt, erhält den Standardwert (sonst passte die Markierung nicht zum angezeigten Fall)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
