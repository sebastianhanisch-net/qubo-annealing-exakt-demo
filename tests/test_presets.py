"""Presets: Vollständigkeit, gültige Werte, Einzigartigkeit, Standard-Preset = Standardeinstellungen. Was Name und Hilfe behaupten, prüft tests/test_claims.py an den Tabellen."""

import qae_constants as C
import qae_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)
        assert (preset["L"] - C.L_MIN) % C.L_STEP == 0 and (preset["pers_n"] - C.PERS_N_MIN) % C.PERS_N_STEP == 0, name


def test_no_two_presets_set_the_same_values():
    seen = {}
    for name, preset in C.PRESETS.items():
        key = tuple(sorted(preset.items()))
        assert key not in seen, f"{name} gleich {seen.get(key)}"
        seen[key] = name


def test_default_preset_is_first_and_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert C.PRESETS[first] == C.DEFAULTS
    assert {k: P.SETTING_SPECS[sk].default for k, sk in P.PRESET_KEYS.items()} == {k: v for k, v in C.DEFAULTS.items()}


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_every_preset_cell_is_a_measured_cell():
    import qae_data as D

    for name, preset in C.PRESETS.items():
        fam, dens = C.CELLS[preset["cell"]]
        assert D.table(fam, dens, preset["n"]) is not None, name
        assert D.proof(fam, dens, preset["n"]) is not None, name
