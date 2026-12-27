"""Konstanten: Auswahllisten der Regler, feste Annahmen, Farben und Presets."""

# Zellen der Haupttabelle (Familie, Dichte): nur diese vier sind gemessen
CELLS = {
    "Max-Cut, dünn (p = 0,1)": ("maxcut", 0.1),
    "Max-Cut, dicht (p = 0,9)": ("maxcut", 0.9),
    "Zufalls-QUBO, halb besetzt (d = 0,5)": ("qubo", 0.5),
    "Zufalls-QUBO, dicht (d = 1,0)": ("qubo", 1.0),
}
CELL_OPTIONS = tuple(CELLS)
N_OPTIONS = (20, 30, 40, 60)
C_OPTIONS = (100, 300, 1000, 3000)
EINST_OPTIONS = ("Standard", "abgestimmt", "von n = 30 übertragen")
L_MIN, L_MAX, L_STEP = 6, 12, 2
GCLASS_OPTIONS = ("Zufallsgraph", "Zufallsgraph mit Mindestgrad 2")
GCLASS_CODE = {"Zufallsgraph": "rand", "Zufallsgraph mit Mindestgrad 2": "ring"}
FRUST_OPTIONS = ("A: Ferromagnet mit Feld", "B: ±J ohne Feld (Spinglas)", "C: Eichung von A, ohne Feld", "D: ±J mit Feld")
FRUST_CODE = {name: name[0] for name in FRUST_OPTIONS}
FRUST_N_OPTIONS = (40, 64)
PERS_N_MIN, PERS_N_MAX, PERS_N_STEP = 12, 20, 2
SEED_MAX, DEFAULT_SEED = 999999, 35

VARIANTS = {"sa_std": "SA Standard", "sa_tun": "SA abgestimmt", "sa_tra": "SA von n = 30 übertragen", "tb_tun": "Tabu abgestimmt", "tb_std": "Tabu Standard"}

COLOR_STD = "#C0504D"
COLOR_TUN = "#2F6B65"
COLOR_TRA = "#8E7CC3"
COLOR_TABU = "#4C78A8"
COLOR_TABU_STD = "#9DB4CE"
COLOR_GRID = "#E69F00"
COLOR_OTHER = "#4C78A8"
COLOR_RING = "#8E7CC3"
VARIANT_COLORS = {"sa_std": COLOR_STD, "sa_tun": COLOR_TUN, "sa_tra": COLOR_TRA, "tb_tun": COLOR_TABU, "tb_std": COLOR_TABU_STD}

DEFAULTS = {
    "cell": "Max-Cut, dicht (p = 0,9)", "n": 30, "c": 300, "einst": "abgestimmt", "seed": DEFAULT_SEED,
    "L": 10, "gclass": "Zufallsgraph", "gc": 3000, "frust": FRUST_OPTIONS[0], "frust_n": 40, "pers_n": 16,
}


def _p(**kw):
    d = dict(DEFAULTS)
    d.update(kw)
    return d


# Presets nach der Neumessung gewählt (Regel: je Preset eine Zelle, deren Verdikt in data/*.json steht; tests/test_claims.py prüft jede Aussage des Namens und der Hilfe).
_MC_DUENN, _MC_DICHT, _Q_HALB, _Q_DICHT = tuple(CELLS)
PRESETS = {
    "Standardfall: dichter Max-Cut, n = 30": _p(),
    "Beweis gelingt: dünner Max-Cut, n = 60": _p(cell=_MC_DUENN, n=60, einst="Standard"),
    "Beweis gelingt: dichter Max-Cut, n = 20": _p(cell=_MC_DICHT, n=20, einst="Standard"),
    "Beweis scheitert: dichtes Zufalls-QUBO, n = 40": _p(cell=_Q_DICHT, n=40),
    "Strohmann: dichtes Zufalls-QUBO, n = 60, c = 100": _p(cell=_Q_DICHT, n=60, c=100),
    "Standard reicht: dünner Max-Cut, n = 30": _p(cell=_MC_DUENN, n=30, einst="Standard"),
    "Alles am Deckel: dichtes Zufalls-QUBO, n = 20, c = 1000": _p(cell=_Q_DICHT, n=20, c=1000, einst="Standard"),
    "Gitter schwerer: L = 10, c = 1000": _p(L=10, gc=1000, einst="Standard"),
    "Gitter ohne gesicherten Unterschied: L = 12, c = 3000": _p(L=12, gc=3000, einst="Standard"),
    "Klasse A: exakt per Min-Cut, n = 64": _p(frust_n=64, c=3000),
}
PRESET_HELP = {
    "Standardfall: dichter Max-Cut, n = 30": "Dichter Max-Cut mit 30 Knoten, Budget c = 300: HiGHS beweist in 10 s keine der 6 Instanzen; Standard-Annealing gegen abgestimmtes Annealing.",
    "Beweis gelingt: dünner Max-Cut, n = 60": "Dünner Max-Cut mit 60 Knoten: HiGHS beweist alle 6 Instanzen in 10 s.",
    "Beweis gelingt: dichter Max-Cut, n = 20": "Dichter Max-Cut mit 20 Knoten: HiGHS beweist alle 6 Instanzen in 10 s.",
    "Beweis scheitert: dichtes Zufalls-QUBO, n = 40": "Dichtes Zufalls-QUBO mit 40 Variablen: HiGHS beweist in 10 s keine der 6 Instanzen.",
    "Strohmann: dichtes Zufalls-QUBO, n = 60, c = 100": "Bei kleinem Budget erreicht die Standardeinstellung des Annealings kaum den Bezugswert, die abgestimmte fast immer.",
    "Standard reicht: dünner Max-Cut, n = 30": "Dünner Max-Cut, Budget c = 300: abgestimmte und Standardeinstellung erreichen auf allen 6 Instanzen denselben Erfolg.",
    "Alles am Deckel: dichtes Zufalls-QUBO, n = 20, c = 1000": "Kleine Instanz, großes Budget: alle Verfahren erreichen den Bezugswert fast immer, es gibt nichts zu vergleichen.",
    "Gitter schwerer: L = 10, c = 1000": "±J-Gitter 10 × 10 gegen Zufallsgraph gleicher Größe: SA und Tabu erreichen auf dem Gitter seltener den Bezugswert.",
    "Gitter ohne gesicherten Unterschied: L = 12, c = 3000": "±J-Gitter 12 × 12 gegen Zufallsgraph, Budget c = 3000: kein gesicherter Unterschied.",
    "Klasse A: exakt per Min-Cut, n = 64": "Ferromagnet mit Zufallsfeld, 64 Spins: Min-Cut löst exakt, SA Standard erreicht den Wert nicht auf allen Läufen.",
}

# Kernbotschaft im Wortlaut (README und App zeigen denselben Text; tests/test_claims.py prüft die Gleichheit und jede Zahl)
KERNBOTSCHAFT = (
    "**Ob Annealing gegen einen exakten Löser gewinnt, hängt in diesen Messungen an drei Dingen** (nicht getrennt variiert: Größe und Dichte sind mit der Beweisbarkeit vermengt; "
    "„gewinnt“ heißt hier: unterbietet die 10-s-Zwischenlösung oder die Standardeinstellung). **Größe und Dichte:** HiGHS (scipy, Standardeinstellung, 10 s) beweist dünnen Max-Cut bis n = 60, "
    "dichten Max-Cut aber nur bis etwa n = 24 (6 von 6 im gemessenen Lauf, die langsamste Instanz brauchte 7,0 s von 10 s; bei n = 27 keine; unter Last kann die Zeitgrenze einzelne Instanzen kippen); "
    "erst wo er nichts mehr beweist, liefern abgestimmtes Annealing oder Tabu Werte, die seine Zwischenlösung nach 10 s unterbieten, ohne Beweis. "
    "**Einstellung:** Die Standardwerte dieser Demo scheitern bei dichtem Max-Cut ab n = 30 bei jedem gemessenen Budget (c = 100 bis 3000); bei dünnem Max-Cut ist die Abstimmung bis n = 40 kaum nötig, "
    "bei n = 60 und kleinem Budget bringt sie etwas (c = 100: 0,36 gegen 0,51). "
    "**Familie:** Ein ±J-Gitter (L = 10) ist für HiGHS leichter als ein Zufallsgraph gleicher Größe (Median 2 gegen 25 Knoten, beide bewiesen) und für SA mit Standardeinstellung bei allen vier Budgets "
    "schwerer als ein Zufallsgraph (gegen einen Graphen mit Mindestgrad 2 bei drei von vier), "
    "für Tabu nur bei einem von vier; bei L = 12 ist kaum ein Unterschied gesichert. Erfundene Instanzen, 6 je Zelle: Max-Cut und Zufalls-QUBO bis n = 60, Gitter bis L = 12 (144 Spins)."
)
