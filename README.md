# 🧩 Annealing gegen exakt – wann gewinnt die Heuristik?

**[→ Demo live ausprobieren](https://sebastianhanisch-qubo-annealing-exakt-demo.streamlit.app/)**

Interaktive Konzept-Demo zum Vergleich von **Simulated Annealing** (SA), **Tabu-Suche** und einem **exakten Löser** (HiGHS über `scipy.optimize.milp`) auf Ising- und QUBO-Instanzen, ein Stück der Reihe „Ising und QUBO“ von [Sebastian Hanisch](https://sebastianhanisch.net). Das Repository gehört zu `github.com/sebastianhanisch-net/qubo-annealing-exakt-demo`. Die Demo setzt voraus, dass die Matrix schon fertig ist; wie man ein Problem in diese Form bringt, behandeln andere Stücke der Reihe (Stück 1 „ising-qubo-demo“ zeigt die beiden Schreibweisen, Stück 5 fragt nach den Kosten des Weges dorthin). Alle Instanzen sind erfunden.

## Kernfrage und Kernbotschaft

**Wann gewinnt ein Annealing gegen einen exakten Löser, und woran hängt das?** Die Antwort in einem Absatz (derselbe Text steht in der App):

<!-- BEGIN kernbotschaft -->
**Ob Annealing gegen einen exakten Löser gewinnt, hängt in diesen Messungen an drei Dingen** (nicht getrennt variiert: Größe und Dichte sind mit der Beweisbarkeit vermengt; „gewinnt“ heißt hier: unterbietet die 10-s-Zwischenlösung oder die Standardeinstellung). **Größe und Dichte:** HiGHS (scipy, Standardeinstellung, 10 s) beweist dünnen Max-Cut bis n = 60, dichten Max-Cut aber nur bis etwa n = 24 (6 von 6 im gemessenen Lauf, die langsamste Instanz brauchte 7,0 s von 10 s; bei n = 27 keine; unter Last kann die Zeitgrenze einzelne Instanzen kippen); erst wo er nichts mehr beweist, liefern abgestimmtes Annealing oder Tabu Werte, die seine Zwischenlösung nach 10 s unterbieten, ohne Beweis. **Einstellung:** Die Standardwerte dieser Demo scheitern bei dichtem Max-Cut ab n = 30 bei jedem gemessenen Budget (c = 100 bis 3000); bei dünnem Max-Cut ist die Abstimmung bis n = 40 kaum nötig, bei n = 60 und kleinem Budget bringt sie etwas (c = 100: 0,36 gegen 0,51). **Familie:** Ein ±J-Gitter (L = 10) ist für HiGHS leichter als ein Zufallsgraph gleicher Größe (Median 2 gegen 25 Knoten, beide bewiesen) und für SA mit Standardeinstellung bei allen vier Budgets schwerer als ein Zufallsgraph (gegen einen Graphen mit Mindestgrad 2 bei drei von vier), für Tabu nur bei einem von vier; bei L = 12 ist kaum ein Unterschied gesichert. Erfundene Instanzen, 6 je Zelle: Max-Cut und Zufalls-QUBO bis n = 60, Gitter bis L = 12 (144 Spins).
<!-- END kernbotschaft -->

Was die Aussagen **nicht** sagen: nichts über Annealing im Allgemeinen („Annealing schlägt exakte Löser“ steht nirgends; es geht um den Wert, den ein bestimmter Löser nach 10 s hat, und um den Beweis, den er dann nicht liefert), nichts über andere Löser, andere Rechner oder mehr Zeit, nichts über echte Daten, nichts über Quantenhardware, keine Zeitangaben als Verfahrensvergleich (Wandzeiten stehen nur als Band, der Vergleich zählt Δ-Bewertungen und Knoten; Ausnahme: das Verhältnis HiGHS ÷ Min-Cut bei Klasse A, nur als Größenordnung auf diesem Rechner).

## Modell

Minimiert wird die Energie eines Ising-Modells, F(s) = const + Σ hᵢ sᵢ + Σ_{i<j} Jᵢⱼ sᵢ sⱼ mit sᵢ ∈ {−1, +1}; die QUBO-Form folgt aus x = (1 + s)/2. **Max-Cut** (Graph mit Kantenwahrscheinlichkeit p): F = m − 2 · Schnitt, ein Schnitt weniger heißt ΔF = +2. **Zufalls-QUBO** (Anteil d der Nebendiagonalen besetzt, Diagonale immer ungleich null, ganzzahlige Koeffizienten ±1 bis ±100): F = 4E. **±J-Gitter** L × L, offener Rand, kein Feld, gegen Zufallsgraphen gleicher Knoten- und Kantenzahl. Der Kasten „📐 Mathematische Formulierung“ in der App enthält die Formeln, die Linearisierung für HiGHS und die Literatur.

## Methodik

* **Erfolg** = Anteil der Läufe je Instanz, die den Bezugswert erreichen; Mittel mit Standardfehler über 6 Messinstanzen (je 40 Läufe). **Bezugswert:** das von HiGHS als optimal gemeldete Optimum (Status optimal, `mip_rel_gap = 0`; den Zielwert rechnet der eigene Prüfer aus der Kantenliste neu, die Optimalität selbst ist eine Angabe von HiGHS, gestützt durch die Aufzählung in den Orakeltests und dadurch, dass kein Heuristik-Lauf darunter lag), sonst der beste gefundene Wert (zirkulär, so benannt).
* **Budget** B = c · n Δ-Bewertungen mit c ∈ {100, 300, 1000, 3000} (SA: Vorschläge; Tabu: n je Iteration); bei HiGHS gilt in der Beweismessung die Zeitgrenze von 10 s, in der Live-Probe und im Gitter-Vergleich werden Knoten gezählt. Zähleinheit ist in jedem Vergleich genannt.
* **SA:** Metropolis-Regel, geometrischer Plan; Temperatur = Faktor × u, u = mittlere Betragssumme einer Zeile der Kopplungen plus |h| (bei Max-Cut der mittlere Grad). **Standard** (1,0; 0,1) ist eine Festlegung dieser Demo, nicht aus der Literatur. Das Raster erlaubt Tend = T₀, also eine feste Temperatur ohne Abkühlen: so sind 21 der 64 abgestimmten Einstellungen der Haupttabelle, bei dichtem Max-Cut ab n = 30 sind es 9 von 12. **Abgestimmt** heißt das beste von 36 Paaren (T₀-Faktor ∈ {0,003; 0,01; 0,03; 0,1; 0,3; 1,0} × Tend-Faktor ∈ {0,0001 bis 0,1}, Tend ≤ T₀) je Zelle und Budget, gewählt auf 8 anderen Instanzen (Abstimm-Zufalls-Seeds ab 9000, Mess-Seeds ab 100000). **Tabu:** 1-Flip, Aspiration, Dauer = Faktor · n, gerundet und höchstens n − 2, plus eine Zufallszahl von 0 bis 3 je Zug (Standard-Faktor 0,2; Raster {0,03; 0,1; 0,2; 0,3; 0,5}).
* **Verdikt** je Differenz: gepaarte Differenz gegen 2,571 Standardfehler (6 Instanzen, 5 Freiheitsgrade): besser, schlechter, gleich (auf allen Instanzen genau gleich) oder unentschieden. Beim Gitter: schwerer, leichter oder unentschieden, hier ungepaart (Gitter und Vergleichsgraph sind verschiedene Instanzen; Standardfehler √(se₁² + se₂²)). Jedes Verdikt ist für sich geprüft, für Mehrfachtests ist nicht korrigiert.
* **Eingefroren:** alles Teure steht in `data/qae_*.json`, erzeugt von `tools/qae_make_tables.py` (Entscheidungsregeln im Kopf des Skripts, vor dem Lauf festgelegt; `--check` rechnet Stichproben neu). **Live** wird nur Kleines gerechnet (HiGHS mit 1000 Knoten statt einer Zeitgrenze, 40 Läufe auf einer Instanz, Gitter L ≤ 8, Aufzählung bis n = 20).

## Befunde (gemessen, keine Behauptungen)

Die Zahlen dieser Tabelle rechnet `tests/test_claims.py` nach (Mittel, Standardfehler und Verdikte dort neu aus den Einzelwerten gerechnet, Zeiten nur als Band). Messdatum 2026-12-13, Python 3.14, scipy 1.18, ein Faden.

| Frage | Befund (Zelle, Voraussetzung) |
|---|---|
| **Wo endet der Beweis?** (HiGHS, 10 s, 6 Instanzen je Zelle) | Dünner Max-Cut (p = 0,1): 6 von 6 bei n = 20, 30, 40 und 60. Dichter Max-Cut (p = 0,9): 6 von 6 bei n = 20 und 24, 0 von 6 bei n = 27, 30, 40 und 60. Zufalls-QUBO d = 0,5: 6 von 6 bis n = 40, 0 von 6 bei n = 60. QUBO d = 1,0: 6 von 6 bis n = 30, 0 von 6 bei n = 40 und 60. Die Grenze hängt an Zeitgrenze, Löser und Rechner. Die langsamste bewiesene Instanz brauchte bei dichtem Max-Cut n = 24 7,0 s von 10 s, bei QUBO d = 1,0 n = 30 6,4 s, bei d = 0,5 n = 40 5,0 s; unter Last kann die Zeitgrenze einzelne Instanzen kippen (ein Prüflauf auf ausgelastetem Rechner bewies bei dichtem Max-Cut n = 24 nur 5 von 6, nicht eingefroren). n = 25 und 26 sind nicht gemessen. |
| **Läufe gegen die Zwischenlösung von HiGHS** (c = 300, sechs Zellen ohne Beweis) | Zufalls-QUBO (n = 60 bei d = 0,5; n = 40 und 60 bei d = 1,0): jeder Lauf aller drei Verfahren ist strikt besser als die Zwischenlösung, auf jeder Instanz. Dichter Max-Cut, schlechteste Instanz: SA Standard 0,025 (n = 30), 0,475 (n = 40), 0,125 (n = 60); SA abgestimmt 0,825, 1,000, 1,000; Tabu abgestimmt 0,975, 1,000, 1,000. Kein Lauf liegt unter einem von HiGHS als optimal gemeldeten Wert (304 Lauf-Prüfungen, je Zelle, Verfahren und Budget über 6 × 40 Läufe, davon 188 in Zellen mit bewiesenen Instanzen; 0 Verletzungen; die übrigen 116 liegen in Zellen ohne Beweis und prüfen nichts). |
| **Wann scheitert der Standard?** (64 Zellen: 4 Zellen × n = 20, 30, 40, 60 × c) | Abgestimmt gegen Standard: 24 besser, 0 schlechter, 15 gleich, 25 unentschieden. Dichter Max-Cut n = 30, 40, 60: alle 12 Zellen besser (SA Standard bei n = 30: 0,00 / 0,01 / 0,10 / 0,19 für c = 100 / 300 / 1000 / 3000, abgestimmt 0,69 / 0,88 / 0,98 / 0,94; bei n = 40 überall 0,00). Dünner Max-Cut: 2 besser (beide bei n = 60, c = 100 und 300; c = 100: 0,36 gegen 0,51), 6 gleich, 8 unentschieden (bis n = 40 kein gesicherter Vorteil, bei 6 Instanzen heißt „unentschieden“ nicht „kein Unterschied“). In den 24 Zellen, in denen HiGHS nichts beweist: 19 besser; in den 40, in denen alles bewiesen ist: 5 besser (Größe und Dichte sind dabei mit der Beweisbarkeit vermengt). |
| **Warum?** | Die Skala u wächst mit der Dichte (n = 30: 2,88 bei p = 0,1, 26,12 bei p = 0,9; n = 60: 5,93 und 52,74). Die Standard-Endtemperatur 0,1 u nimmt einen Schritt mit ΔF = +2 am Ende noch mit Wahrscheinlichkeit 0,465 an (p = 0,9, n = 30), bei p = 0,1 mit 0,001: bei dichten Instanzen zu heiß. |
| **Übertragung der Einstellung** (bei n = 30 gewählt, auf n = 20, 40, 60) | Gegen Standard in 48 Zellen: 18 besser, 2 schlechter, 11 gleich, 17 unentschieden; neu abgestimmt gegen übertragen: 5 besser, 0 schlechter, 18 gleich, 25 unentschieden. In 31 von 64 Zellen liegt die abgestimmte SA-Einstellung am Rand des Rasters; dort ist „abgestimmt“ eine Untergrenze. |
| **Tabu gegen SA** (Δ-Bewertungen bis 99 % Erfolg mit Neustarts, Median über 6 Instanzen, ohne Streuung) | Dichter Max-Cut n = 20, 30, 40, 60: SA ÷ Tabu = 1,61 / 1,53 / 1,73 / 2,11; dünner Max-Cut n = 20, 30, 40: 1,12 / 1,92 / 1,80, aber n = 60: 0,67. In 16 Zellen braucht Tabu in 8 weniger (darunter Verhältnisse nahe 1 wie 1,06 bei QUBO d = 0,5, n = 60, die sich von 1 nicht unterscheiden lassen), in 5 gleich viel (in 4 davon liegen beide am kleinsten möglichen Wert, dem Budget c = 100: dort ist „gleich“ nur Auflösung des Rasters), in 3 mehr. |
| **Planar gegen allgemein** (±J-Gitter, offener Rand, kein Feld; SA und Tabu mit Standardeinstellung) | 64 Verdikte (L = 6, 8, 10, 12 × 2 Vergleichsgraphen × SA, Tabu × 4 Budgets): 10 „Gitter schwerer“, 54 unentschieden, keines „leichter“. L = 10 gegen Zufallsgraph: SA 4 von 4 Budgets schwerer, Tabu 1 von 4; gegen Zufallsgraph mit Mindestgrad 2: SA 3 von 4, Tabu 0. L = 12: je 1 von 4 bei SA. L = 6 und 8: keines. HiGHS bewies alle Gitter und Vergleichsgraphen; Median-Knoten L = 10: Gitter 2, Zufallsgraph 25, Mindestgrad 2: 27; L = 12: 7, 272, 321. SA bei c = 3000, L = 10: Gitter 0,71, Zufallsgraph 0,98, Mindestgrad 2: 0,95. Im Zufallsgraphen haben 11 % der Knoten Grad ≤ 1 (L = 10), im Gitter und im Mindestgrad-2-Graphen keiner. Die Aussage gilt für dieses Gitter und HiGHS; ob HiGHS die planare Struktur ausnutzt, ist nicht gemessen. |
| **Frustration und Min-Cut** (Zufallsgraph, m = 2n Kanten, 6 Instanzen; A Ferromagnet mit Feld, B ±J ohne Feld, C Eichung von A ohne Feld, D ±J mit Feld) | SA Standard bei c = 3000 (n = 40 / n = 64): A 0,94 / 0,78, B 1,00 / 0,95, C 1,00 / 1,00, D 1,00 / 0,90. Klasse A löst Min-Cut exakt in polynomialer Zeit (Median 0,3 ms), HiGHS bewies sie in 4 bis 5 ms (Verhältnis HiGHS ÷ Min-Cut in dieser Implementierung etwa 13: zwei verschiedene Programme, nur Größenordnung, Band 5 bis 40, nur dieser Rechner); SA erreicht dabei den Wert nicht immer. HiGHS bewies auch B und D bis n = 64 (6 von 6, Median bis 240 ms). |
| **Persistenz (Roof Duality)**, n = 20, 20 Instanzen: Anteil fester Variablen | **Starke** Menge (fest in allen Grundzuständen) bei Zufalls-QUBO d = 0,1 / 0,3 / 0,5 / 1,0: 0,99 / 0,82 / 0,36 / 0,00. Max-Cut: starke Menge immer leer (Spiegelung, ein Satz, kein Messergebnis); **schwache** Menge (mit mindestens einem Grundzustand vereinbar) bei Max-Cut p = 0,1: 0,52, bei p = 0,5 und 0,9: 0,00. Der Erzeuger zählt: Mit Diagonale nur mit Wahrscheinlichkeit d statt immer ungleich null sinkt der Anteil bei d = 0,1 deutlich (0,997 auf 0,756, 40 Instanzen je Erzeuger) und bei d = 0,3 von 0,894 auf 0,751 (Differenz 0,14 ± 0,07, etwa 2 Standardfehler: nur knapp gesichert; die 20 Hauptinstanzen liefern bei d = 0,3 0,82, vermutlich Instanzrauschen dieser Größe). |
| **Landschaft** (Aufzählung aller 2ⁿ Belegungen, n = 12, 16, 20 mit 10, 8, 4 Instanzen) | Rangkorrelation zwischen SA-Erfolg (c = 30) und der Wahrscheinlichkeit, dass ein Zufalls-Abstieg im Optimum endet: Median 0,58 über 12 auswertbare Zellen, alle 12 positiv. Die Zahl strikter Minima ordnet nicht einheitlich: QUBO in 6 von 6 Zellen unter null (eine davon praktisch null: −0,01), dichter Max-Cut in allen 3 positiv (0,09 bis 1,0), dünner Max-Cut nicht definiert; Median über alle −0,28. |
| **Live statt Zeitgrenze** | HiGHS mit 1000 Knoten beweist in den sechs Live-Zellen (Max-Cut p = 0,1 bei n = 20 und 30, p = 0,9 bei n = 20, QUBO d = 0,5 bei n = 20 und 30, d = 1,0 bei n = 20) 6 von 6, ebenso wie die 10-s-Messung (größte Knotenzahl 788 von 1000 erlaubten, bei dichtem Max-Cut n = 20; bei einem anderen Zufalls-Seed kann die Grenze reißen, die App meldet dann „nicht bewiesen“). |

## Befunde und Korrekturen gegenüber dem Plan

Alles wurde mit den eigenen Modulen und neuen Zufalls-Seeds neu gerechnet; die Zahlen des Plans sind Erwartungen. Abweichungen:

* **Zählung der 64 Zellen:** 24 besser, 0 schlechter, 15 gleich, 25 unentschieden (Plan: 22, 0, 4, 38). Nach Zelle: dichter Max-Cut 13 von 16 besser (Plan 14), dünner Max-Cut 2 (Plan 0), Zufalls-QUBO d = 1,0 sechs (Plan 5), d = 0,5 drei (Plan 3). Deutlich mehr „gleich“ und weniger „unentschieden“ als im Plan; die Ursache ist nicht untersucht (andere Instanzen und Zufalls-Seeds, 36er statt 19er Raster, 8 statt 4 Abstimminstanzen).
* **Max-Cut p = 0,9, n = 30, c = 300:** SA Standard 0,01 gegen abgestimmt 0,88 (Plan 0,079 gegen 1,000). Der Bezugswert ist hier der beste gefundene (HiGHS beweist nichts); er hängt an den Läufen und Instanzen und ist darum nicht vergleichbar mit dem Plan. Die Richtung stimmt. Der Standard scheitert hier auch bei c = 3000 (0,19) und bei n = 40 und 60 überall (0,00): die Kernbotschaft des Plans („bei dichten Instanzen und kleinem Budget“) wurde zu „bei jedem gemessenen Budget“ geändert.
* **Läufe gegen die Zwischenlösung:** Der Plan schrieb, jeder Lauf des abgestimmten SA und Tabu sei strikt besser. Das trifft bei Zufalls-QUBO zu, bei dichtem Max-Cut n = 30 aber nicht (schlechteste Instanz 0,83 und 0,98).
* **Gitter:** Der Plan erwartete „Gitter schwerer“ bei SA und Tabu gegen den Zufallsgraphen 4 von 4. Gemessen: SA 4 von 4, Tabu nur 1 von 4 (c = 1000); bei L = 12 je 1 von 4 bei SA. Median-Knoten des Gitters 2 gegen 25 (L = 10) und 7 gegen 272 (L = 12) statt 1 gegen 34 und 7 gegen 189. Die Kernbotschaft wurde auf SA und „kaum ein Unterschied bei L = 12“ geändert.
* **Tabu gegen SA:** SA ÷ Tabu bei dichtem Max-Cut 1,61 / 1,53 / 1,73 / 2,11 (Plan 2,43 / 1,54 / 1,41 / 1,37), dünner n = 60 0,67 (Plan 0,72); 4 von 16 Zellen mit beiden am kleinsten möglichen Wert (Plan 7).
* **Frustration und Min-Cut:** SA Standard n = 64, c = 3000, Klasse A 0,78 (Plan 0,858), B 0,95 (0,971), D 0,90 (0,854); Verhältnis HiGHS ÷ Min-Cut 13 bei n = 40 und n = 64 (Plan 10 und 15). Klasse C überall 1,00 wie im Plan.
* **Persistenz:** QUBO d = 0,1 / 0,3 stark 0,99 / 0,82 (Plan 1,000 / 0,940), Max-Cut p = 0,1 schwach 0,52 (Plan 0,403), Erzeugerunterschied 0,997 gegen 0,756 bei d = 0,1 (Plan 0,985 gegen 0,764, andere Instanzen).
* **Landschaft:** Spearman Median 0,58 mit 12 von 12 positiv (Plan +0,77 mit 11 von 12); strikte Minima bei QUBO 6 von 6 negativ wie im Plan, bei dichtem Max-Cut 3 von 3 positiv (0,09 bis 1,0 statt 0,10 bis 0,41), Median −0,28 (Plan −0,50).
* **Beweisgrenze** wie im Plan (dünn bis n = 60, dicht bis n = 24 mit der Einschränkung zur Zeitgrenze oben, QUBO 0,5 bis n = 40, QUBO 1,0 bis n = 30). Die Live-Probe mit 1000 Knoten und die 10-s-Messung stimmen in allen sechs Live-Zellen überein.
* **Verfahren:** Das Zufalls-QUBO aus Stück 1 setzt die Diagonale nur mit Wahrscheinlichkeit d; diese Demo setzt sie immer ungleich null (Plan), der Unterschied ist in der Persistenz gemessen. Für Gitter und Vergleichsgraphen kommt zusätzlich ein Graph mit Mindestgrad 2 (Ring plus Zufallskanten) vor, weil im Zufallsgraphen 10 bis 12 % der Knoten Grad ≤ 1 haben.

## Ehrliche Grenzen

* **Erfundene Instanzen, Verdikte aus 6 je Zelle** (Max-Cut und Zufalls-QUBO bis n = 60, Gitter bis 144 Spins, Frustration bis n = 64): die Verdikte beruhen auf 6 Instanzen und der t-Regel; eine Zelle ist ein Hinweis, die Richtung über viele Zellen ein stärkerer. Jedes Verdikt ist für sich geprüft, für Mehrfachtests ist nicht korrigiert. Nichts gilt für echte Daten oder andere Familien.
* **Ein Löser, eine Zeitgrenze:** HiGHS in `scipy`, Standardeinstellung, einfache Linearisierung, ein Faden, 10 s. Ein anderer Löser (BiqMac, Gurobi, ein Löser mit Schnittebenen), eine stärkere Formulierung oder mehr Zeit verschiebt die Beweisgrenze; sie hängt auch am Rechner. Wandzeiten stehen nur als Band.
* **Standard ist eine Festlegung** dieser Demo; mit anderen Voreinstellungen fielen die Verdikte anders aus. „Abgestimmt“ ist bei 31 von 64 Zellen am Rand des Rasters eine Untergrenze dessen, was Abstimmen erreichen könnte.
* **Bezugswert:** ohne Beweis ist er der beste gefundene Wert, also zirkulär; „Erfolg“ ist dann relativ zu dem, was gefunden wurde.
* **Planar:** gemessen nur für das ±J-Gitter mit offenem Rand ohne Feld und nur mit HiGHS; ein Torus ist nicht planar. Das polynomiale Verfahren für planare Graphen (Matching) ist nicht gebaut. Ein Feld macht auch den planaren Fall NP-schwer. Dass HiGHS die planare Struktur ausnutzt, wird nicht behauptet.
* **Frustration** allein macht es für HiGHS hier nicht unbeweisbar: die Klassen B und D mit gemischten Vorzeichen bewies er bis n = 64 in allen 6 Instanzen (m = 2n Kanten), aber etwa 7- bis 56-mal langsamer als die Klassen A und C (Median der Wandzeit, nur dieser Rechner; n = 40: B 80 und D 32 ms gegen A 4,4 und C 3,8 ms; n = 64: B 240 und D 195 ms gegen A 4,6 und C 4,3 ms).
* **Roof Duality** fixiert Variablen als **starke** Menge (fest in allen Grundzuständen) bei Zufalls-QUBO und n = 20 im Mittel 99 % / 82 % / 36 % der Variablen bei d = 0,1 / 0,3 / 0,5 und keine bei d = 1,0 (nur n = 20 gemessen, größere n nicht); „mindestens ein Grundzustand“ gilt für die schwache Menge (bei dünnem Max-Cut p = 0,1 im Mittel 52 %). Bei Max-Cut ist wegen der Spiegelung keine Variable in allen Grundzuständen fest.
* **Landschaft:** eingefrorene Aufzählung bis n = 20 mit 4 bis 10 Instanzen je Zelle; „strikte Minima“ erklären die Schwierigkeit nicht einheitlich, es hängt an der Familie.
* **Quantenhardware:** nicht Gegenstand; es gibt keine Quantenvorteil-Aussage.
* Die Literatur ist nur zum Teil gelesen; siehe unten.

## Verifikation

* **Module gegen Definition:** Δ-Bewertung gegen volle Neubewertung, Zustand und Energie von SA und Tabu nach dem Lauf gegen eine Neubewertung, kein Lauf unter dem Optimum (`tests/test_anneal_exact.py`); die Zufallsfolgen gegen SplitMix64 (eingefrorene Referenzwerte, `tests/test_kopien.py`).
* **Orakel** (`tests/test_oracle_qubo_annealing_exakt.py`): HiGHS-Linearisierung gegen eigene Aufzählung aus der Kantenliste (alle vier Zellen), Profil-Dynamik für das Gitter gegen Aufzählung (L = 3, 4), Min-Cut gegen Aufzählung (n = 14), Roof Duality (starke und schwache Menge) gegen die Grundzustände (n = 12), Handbeispiele (Prisma: Schnitt 7, F = −5; K3: MILP-Optimum F = −1 bei Schnitt 2; die LP-Schranke der Linearisierung ist ohne festgehaltenen Spin F = −3, mit dem Spin, den `solve_milp` bei h = 0 festhält, schon F = −1).
* **Verdikte** an von Hand gesetzten Werten (`tests/test_verdicts.py`), **Randfälle** (n = 1, 2, keine Kanten, Spiegelung, Budget an den Rändern; `tests/test_edge_cases.py`), **Live-Rechnungen** und jeder Live-Knopf der App (`tests/test_live.py`).
* **Zahlen:** `tests/test_claims.py` rechnet die meisten README-Zahlen aus den eingefrorenen Tabellen nach (dazu die Zählung der Prüfungen: 304 Lauf-Prüfungen, davon 188 in Zellen mit bewiesenen Instanzen, und 272 Wertprüfungen „MILP-Wert gleich Prüfer“ in den Dateien) und führt `tools/qae_make_tables.py --check` aus (Stichproben neu gerechnet, Band 0,06).
* **Presets:** vollständig, Werte innerhalb der Reglergrenzen, keine zwei gleich, jeder Name und jede Hilfe gegen die Tabellen (`tests/test_presets.py`, `tests/test_claims.py`); Layout und AppTest-Rauchtest (`tests/test_layout.py`, `tests/test_app.py`), Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `qae_anneal.py` | SA und Tabu (vektorisiert, unabhängige SplitMix64-Folgen je Lauf), Skala, TTS99 |
| `qae_exact.py` | HiGHS-Linearisierung, Aufzählung, unabhängiger Wertprüfer |
| `qae_rng.py`, `qae_model.py` | Kopien aus Stück 1 (Zufallsfolge, Zufallsmodelle) |
| `qae_instances.py`, `qae_checker.py` | Instanzfamilien, Zielwert-Prüfer aus den Rohdaten |
| `qae_tune.py` | Abstimmung auf getrennten Instanzen |
| `qae_planar.py`, `qae_flow.py`, `qae_landscape.py` | Profil-Dynamik (Gitter), Min-Cut und Roof Duality, Landschaft durch Aufzählung |
| `qae_live.py`, `qae_data.py` | Live-Rechnungen mit festen Obergrenzen, Zugriff auf die eingefrorenen Tabellen |
| `qae_evaluation.py`, `qae_visualization.py`, `qae_constants.py`, `qae_presets.py`, `qae_layout.py` | Verdikte und Texte, Abbildungen, Konstanten und Presets, Permalink und Schnellstart, fester Kopf |
| `data/qae_*.json` | eingefrorene Messungen |
| `tools/qae_make_tables.py` | Erzeuger der Tabellen (mit `--check`) |
| `tests/` | Tests (siehe Verifikation) |
| `requirements.txt`, `requirements-dev.txt`, `.streamlit/config.toml`, `.github/workflows/tests.yml` | Laufzeit, Entwicklung, Streamlit-Einstellungen, CI |

## Bewusst nicht umgesetzt

Kein Parallel Tempering und kein Quanten-Annealing; kein Matching-Verfahren für planare Graphen; keine anderen Löser als HiGHS; keine Strafgewichte und keine Übersetzung von Problemen in eine Matrix (andere Stücke der Reihe); keine echten Daten; bei Max-Cut und Zufalls-QUBO kein n über 60; keine Zeitgrenze live (stattdessen Knotengrenze).

## Literatur

An der Quelle gelesen:

* I. Dunning, S. Gupta, J. Silberholz, „What works best when? A systematic evaluation of heuristics for Max-Cut and QUBO“, INFORMS J. Comput. 30, 2018 (Autorenfassung; Zusammenfassung, Einleitung, Teile der Abschnitte 3 und 4): keine Heuristik dominiert, nur 14 % der Arbeiten vergleichen unter gleichen Abbruchkriterien; Begründung für gleiches Budget. Die Parameter der Heuristiken blieben dort auf den Werten der Originalarbeiten (Abschnitt 3); das Abstimmen hier geht darüber hinaus.
* G. Pardella, F. Liers, „Exact ground states of large two-dimensional planar Ising spin glasses“, Phys. Rev. E 78, 2008 (arXiv 0801.3143; Einleitung, Modell): auf ebenen Gittern mit freiem Rand in mindestens einer Richtung und ohne Feld sind Grundzustände in Polynomialzeit exakt bestimmbar, über ein Matching.

Nicht im Volltext gelesen; Angaben aus Kurzfassungen (K), Suchtreffern (S) oder dem Gedächtnis (G), vor Veröffentlichung am Original zu prüfen:

* F. Barahona, „On the computational complexity of Ising spin glass models“, J. Phys. A 15, 1982 (K): planar ohne Feld polynomial, mit Feld und im Dreidimensionalen NP-schwer.
* F. Hadlock, „Finding a maximum cut of a planar graph in polynomial time“, SIAM J. Comput. 4, 1975 (S): nichtnegative Gewichte; für gemischte Vorzeichen Barahona sowie Pardella und Liers (oben).
* P. L. Hammer, P. Hansen, B. Simeone, „Roof duality, complementation and persistency in quadratic 0–1 optimization“, Math. Program. 28, 1984 (S); E. Boros, P. L. Hammer, „Pseudo-Boolean optimization“, Discrete Appl. Math. 123, 2002 (S, nur Verzeichnis).
* S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi, „Optimization by simulated annealing“, Science 220, 1983 (G); F. Glover, G. Kochenberger, B. Alidaee, „Adaptive memory tabu search for binary quadratic programs“, Management Science 44, 1998 (S).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

157 Tests, ohne Netz.

## Urheberschaft

Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden (Claude Code von Anthropic). Die Prüfung ist automatisiert (Tests, Neu-Rechnen gegen unabhängige Verfahren) und durch Stichproben des Autors ergänzt; die Texte sind nicht von einem Fachleser geprüft.

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
