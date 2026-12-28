# Fachgespräch: Fragen, die kommen werden

**So benutzt ihr diese Liste:** Erst laut und in eigenen Worten antworten, dann hier vergleichen.
Die Kernpunkte sind Stichworte, kein Text zum Auswendiglernen. Im Fachgespräch zählt, dass ihr es
erklären und im Code zeigen könnt. Am besten fragt ihr euch gegenseitig ab.

Die Abschnittsnummern beziehen sich auf die Projektpipeline des Kurses. Die Zahlen stammen aus dem
Lauf auf dem Beta-Datensatz vom 11.12.2026 (26 Sessions, `ergebnisse/echt/`, liegt nur lokal).

---

## A. Forschungsfrage und Einordnung

**1. Was ist eure Forschungsfrage?**
- Geschlossene Menge bekannter Personen (Beta: 23 Personen, 22 davon mit allen vier Sensoren). Eingabe: ein Gehen-Clip mit vier Sensoren (beide Handgelenke, Torso, rechter Oberschenkel). Ausgabe: die Personen-ID.
- Zweiter Teil: Wie viel davon ist wirklich die Person, wie viel nur dieselbe Session oder derselbe Sensorsitz?

**2. Warum ist das kein Sicherheitssystem?**
- Das Modell kennt nur Personen aus dem Training und kann nicht „unbekannt“ sagen.
- Wenige Personen, pro Person eine Messung, kleine Datenmenge. Die Pipeline nennt es ausdrücklich explorativ (Abschnitt 1).

**3. Was ist die größte Schwäche eurer Daten?**
- Fast jede Person hat nur eine Session: Die Sensoren wurden nur einmal angelegt. Training und Test stammen aus verschiedenen Gehstrecken, aber aus derselben Session.
- Das Modell kann deshalb den Sensorsitz lernen statt des Gangs (Session-Risiko, Abschnitt 7). Der Lage-Test (E3) und der Dreh-Test (E6) zeigen, dass das tatsächlich passiert.
- Was eigentlich nötig wäre: viele Personen an mehreren Tagen messen. Im Beta-Datensatz haben nur zwei Personen zwei vollständige Messtage (E5, siehe 36).

## B. Daten und Vorverarbeitung (`laden.py`)

**4. Wie kommt ihr von den Dateien zu einem Segment?**
- Ein Ordner pro Session, z. B. `20261117_P03_S03_SC01`. Ein regulärer Ausdruck (`SESSION`) zerlegt den Namen in Datum, Person, Session und Szenario (`finde_sessions`).
- `lies_labels` liest, wann welche Aktivität war, und nummeriert die Strecken jeder Aktivität (`segment_nr`). `lies_sensor` liest eine Sensordatei.
- `lade_segmente` schneidet jedes gelabelte Segment aus allen acht Sensordateien aus.

**5. Wie bringt ihr Sensoren und Labels zusammen?**
- Die Sensordateien haben Unix-Zeitstempel (`epoch_ms`), die Label-Datei Uhrzeiten in deutscher Ortszeit. `lies_labels` rechnet die Uhrzeiten in Unix-Sekunden um (Zeitzone Europe/Berlin).
- Für jedes Segment gibt es ein gemeinsames 50-Hz-Raster von Beginn bis Ende; jeder Sensor wird darauf linear interpoliert (`auf_raster`, `np.interp`). Damit sind die vier Sensoren synchron.
- Die Uhren von Sensoren und Label-App weichen um bis zu 1 bis 3 s voneinander ab (Prüfbericht des Datensatzes). Darum lassen wir an jedem Segment 2 s weg (siehe 9).
- Die Kurs-Pipeline gleicht die Uhren genauer über die Sync-Geste ab (Sensoren umdrehen). Für 3-s-Fenster mitten in langen Gehstrecken reicht unser einfacherer Weg.

**6. Warum gibt es keinen Tiefpass mehr?**
- Die MetaMotionS-Sensoren messen schon mit etwa 50 Hz (49,3 bis 50,5 Hz). Wir takten also nicht herunter und es kann kein Aliasing entstehen.
- Die Interpolation bringt die Messpunkte nur auf ein exaktes 50-Hz-Raster.

**7. Was passiert mit Datenlücken und fehlenden Sensoren?**
- Lücken über 0,1 s werden nicht überbrückt, dort steht NaN (Abschnitt 4: Lücken nicht unbemerkt interpolieren). Dasselbe gilt vor dem Start und nach dem Ende einer Sensordatei.
- Fenster mit NaN werden verworfen (`schneide_fenster`). In zwei Sessions hat der Sensor am rechten Handgelenk nach Sekunden aufgehört, sie haben mit allen vier Sensoren keine vollständigen Fenster. Eine der beiden Personen hat eine zweite, vollständige Session, die andere fällt heraus (22 statt 23 Personen). Mit `POSITIONEN` ohne `right_wrist` wäre sie dabei.

**8. Welche Qualitätsprüfungen macht ihr?**
- Pro Sensordatei: Dauer, effektive Abtastrate, Lücken, ob der Sensor vor dem Ende der Session aufhört (`endet_zu_frueh_s`), Median des Betrags (Beschleunigung: etwa 1 g).
- Zeiträume, die laut Messprotokoll unbrauchbar sind, stehen in `config.UNGUELTIG` und werden NaN. Bei P06 ist der Oberschenkelsensor abgefallen und verdreht wieder angelegt worden, deshalb ist er ab 650 s bis zum Ende gesperrt.
- E0 (`e0_bestand`) zählt vor dem ersten Modell alles durch: 597 gelabelte Aktivitäten, 199 davon lang und vollständig genug für Fenster, 382 zu kurz, bei 16 fehlt ein Sensor. Darum kommen zum Beispiel Treppen praktisch nicht vor.

**9. Warum lasst ihr an jedem Segment 2 s weg?**
- Die Label-Grenzen wurden per Knopfdruck gesetzt, und die Uhren weichen um 1 bis 3 s ab. Am Rand liegen außerdem Übergänge (anhalten, umdrehen). Unklare Grenzen sollen laut Pipeline ausgeschlossen werden (Abschnitt 4).

## C. Fenster und Split (`fenster.py`): der wichtigste Teil

**10. Warum Fenster, warum 3 s mit 50 % Überlappung?**
- Die Modelle brauchen Eingaben fester Länge.
- 3 s enthalten mehrere Schritte (ein Schritt dauert etwa eine halbe Sekunde) und liegen im Startbereich der Pipeline (2 bis 3 s, Abschnitt 5).
- Überlappung ergibt mehr Trainingsbeispiele. Sie ist erlaubt, solange überlappende Fenster nicht auf Training und Test verteilt werden.

**11. Was sind Clips, und warum 3?**
- Jedes Segment wird in 3 gleich lange Clips geteilt. Der Clip ist die Einheit, über die entschieden wird („wer geht in diesem Clip?“).
- Die Clip-Grenzen werden vor den Fenstern gezogen; kein Fenster reicht über eine Grenze (Abschnitt 8).
- 3 statt 5, weil die Gehstrecken kurz sind (Median 21 bis 47 s): Mehr Clips wären zu kurz für mehrere Fenster.

**12. Was ist Data Leakage?**
- Information aus den Testdaten gelangt ins Training. Das Ergebnis sieht dann besser aus, als es ist.
- Bei überlappenden Fenstern: Verteilt man sie zufällig, liegen fast identische Fenster in Training und Test. Das Modell erkennt dann Daten wieder, statt zu verallgemeinern.

**13. Wie funktioniert euer Segment-Split?**
- Jede Person geht in ihrer Session mindestens dreimal. In Fold k ist die k-te Gehstrecke jeder Person der Test, alle anderen Gehstrecken sind Training (`segment_folds`). 3 Folds, weil jede Person mindestens 3 Gehstrecken hat; weitere Strecken sind immer Training.
- Zwischen zwei Gehstrecken liegen andere Aktivitäten, Trainings- und Testfenster sind mindestens 22 s auseinander. Training und Test kommen also aus zeitlich getrennten Teilen der Messung.

**14. Und der Block-Split?**
- Vergleich in E2: In Fold k ist Clip k jeder Gehstrecke der Test (`block_folds`). Training und Test stammen aus derselben Strecke; das ist leichter und weniger ehrlich als der Segment-Split.

**15. Wozu der Gap, und warum 3 s?**
- Zeitlich benachbarte Daten ähneln sich (gleicher Rhythmus, gleiche Kraft), auch ohne Überlappung. `ohne_nahe_fenster` wirft jedes Trainingsfenster raus, das näher als 3 s an einem Testfenster derselben Session liegt.
- 3 s ist eine Fensterlänge, der Startwert aus Abschnitt 7. Beim Segment-Split greift der Gap kaum, weil die Strecken weit auseinanderliegen; bei Block-Split und Cross-Activity ist er wichtig.

**16. Wie prüft ihr, dass kein Leakage passiert?**
- `kleinster_abstand` nimmt alle Paare aus Trainings- und Testfenster derselben Session und berechnet den zeitlichen Abstand: max(Beginn Test − Ende Training, Beginn Training − Ende Test). Negativ heißt Überlappung.
- `experimente.py` bricht ab, wenn der Abstand unter 3 s liegt (`pruefe_split`). Derselbe Check läuft als automatischer Test bei jedem Push.

**17. Was zeigt E2?**
- Dasselbe Modell (Random Forest) mit verschiedenen Splits, Macro-F1 pro Clip: zufällige Fenster 0,99 (falsch), Block ohne Gap 0,99, Block mit Gap 0,97, Segment-Split 0,95, andere Aktivitäten → Gehen 0,20.
- Je strenger der Split, desto niedriger und ehrlicher das Ergebnis. Den Segment-Split berichten wir als Hauptergebnis.

**18. Was ist der Cross-Activity-Test, und was beweist er nicht?**
- Training auf allen anderen Aktivitäten, Test auf Gehen (`cross_activity_split`), mit Gap. Ergebnis 0,20: Was das Modell beim Rennen oder bei Kniebeugen lernt, überträgt sich kaum auf das Gehen.
- Er zeigt keine Wiedererkennung über Tage: derselbe Tag, derselbe Sensorsitz.

## D. Merkmale (`merkmale.py`)

**19. Welche Merkmale berechnet ihr?**
- Pro Kanal mean, std, min, max, rms, energie, wie in Abschnitt 5 vorgegeben. Dazu dieselben sechs für den Betrag von acc und gyro jedes Sensors.
- 24 Kanäle × 6 + 8 Beträge × 6 = 192 Merkmale pro Fenster.

**20. Was ist der Unterschied zwischen RMS und Energie?**
- Energie ist hier der Mittelwert der Quadrate, RMS die Wurzel daraus. Beide enthalten dieselbe Information.
- Beide sind drin, weil die Pipeline beide nennt. Für den Random Forest ist das egal; bei KNN zählt diese Information dadurch doppelt.

**21. Was misst der Mittelwert einer Beschleunigungsachse eigentlich?**
- Vor allem die Schwerkraft in Sensorkoordinaten, also wie der Sensor gedreht sitzt. Die Bewegung mittelt sich über mehrere Schritte weitgehend heraus.
- Beim Gyroskop zeigt der Mittelwert vor allem den Offset des Geräts.

**22. Warum der Betrag?**
- |a| = Wurzel aus x² + y² + z² ist die Länge des Vektors. Sie ändert sich nicht, wenn man den Sensor dreht.
- `test_betrag_haengt_nicht_von_der_drehung_ab` dreht die Daten zufällig und prüft genau das.

## E. Modelle (`modelle.py`)

**23. Welche Modelle, und warum?**
- Abschnitt 7 nennt Random Forest, SVM und KNN, optional ein 1D-CNN, dazu eine Baseline. Wir haben Mehrheits-Baseline, Entscheidungsbaum, KNN, SVM und Random Forest.
- Von einfach und gut erklärbar bis stark. Alle laufen auf denselben Folds, sonst wäre der Vergleich unfair.

**24. Wie funktioniert ein Random Forest?**
- Viele Entscheidungsbäume (bei uns 300). Jeder lernt auf einer zufälligen Stichprobe der Trainingsdaten und prüft an jedem Knoten nur eine zufällige Auswahl von Merkmalen.
- Die Vorhersage ist der Mittelwert der Bäume. Dadurch passt er sich weniger an Zufälligkeiten an als ein einzelner Baum.

**25. Wie arbeiten KNN und SVM, und warum brauchen sie Skalierung?**
- KNN: Die 5 ähnlichsten Trainingsfenster (kleinster Abstand) stimmen ab.
- SVM: Sucht Trennflächen mit möglichst großem Abstand zu den Klassen; der RBF-Kernel erlaubt gekrümmte Grenzen, C = 10 regelt, wie streng Fehler bestraft werden.
- Beide rechnen mit Abständen. Ohne Skalierung würden Merkmale mit großen Zahlen dominieren (Gyroskop in Grad pro Sekunde, um 100) gegenüber kleinen (Beschleunigung in g, um 1).

**26. Warum steckt der StandardScaler in einer Pipeline?**
- Damit Mittelwert und Streuung nur aus den Trainingsdaten gelernt werden (Abschnitt 4). Würde man vorher alle Daten skalieren, flösse Information aus dem Test ein.

**27. Wozu `CalibratedClassifierCV` bei der SVM?**
- Eine SVM gibt nur Abstände zur Trennfläche aus, keine Wahrscheinlichkeiten. Für die Clip-Entscheidung brauchen wir Wahrscheinlichkeiten.
- Die Kalibrierung (Platt-Skalierung) bildet die Abstände mit einer logistischen Funktion auf Werte zwischen 0 und 1 ab.

**28. Warum habt ihr keine Hyperparameter optimiert?**
- Wählt man Parameter nach dem besten Testergebnis, ist das selbst eine Form von Leakage. Richtig wäre eine verschachtelte Kreuzvalidierung.
- Bei der kleinen Datenmenge nutzen wir übliche Startwerte und vergleichen die Modelle fair mit denselben Folds.

## F. Bewertung

**29. Wie wird aus den Fenstern eine Entscheidung für den Clip?**
- Für alle Fenster des Clips werden die Wahrscheinlichkeiten jeder Person gemittelt; der höchste Mittelwert gewinnt (`clip_entscheidung`).
- Einzelne unsichere Fenster fallen dadurch weniger ins Gewicht. Deshalb ist die Clip-Ebene meist besser als die Fenster-Ebene.

**30. Warum Macro-F1?**
- F1 ist das harmonische Mittel aus Precision und Recall. Macro-F1 berechnet es für jede Person und mittelt dann, sodass jede Person gleich viel zählt.
- Accuracy kann bei ungleich vielen Fenstern pro Person zu gut aussehen. Macro-F1 ist die zentrale Kennzahl der Pipeline (Abschnitt 5).
- Gemittelt wird über die Personen, die im jeweiligen Fold getestet werden: Nicht jede Person hat in jedem Fold eine Teststrecke.

**31. Wo liegt das Zufallsniveau?**
- Bei n Personen etwa 1/n, bei 22 Personen also 4,5 %. Die gestrichelte Linie in den Grafiken.
- Die Mehrheits-Baseline sagt immer dieselbe Person: Accuracy etwa so groß wie deren Anteil (7,9 %), Macro-F1 fast 0 (0,008).

**32. Was sagt Mittelwert ± Standardabweichung über die Folds?**
- 3 Folds ergeben 3 Ergebnisse; die Streuung zeigt, wie stabil das Ergebnis ist (Abschnitt 5).
- Vorsicht: Die Folds sind nicht unabhängig (dieselben Personen, dieselben Sessions). Die Streuung ist nur ein grober Hinweis.

**33. Was zeigt die Confusion Matrix?**
- Zeilen sind die wahren Personen, Spalten die vorhergesagten, die Diagonale ist richtig. Man sieht, welche Personen verwechselt werden.

## G. Ergebnisse und Grenzen

**34. Was ist euer wichtigstes Ergebnis?**
- Innerhalb einer Session lassen sich Personen beim Gehen sehr gut erkennen: Macro-F1 pro Clip 0,97 (KNN), 0,96 (SVM), 0,95 (Random Forest), 0,77 (Entscheidungsbaum) mit dem Segment-Split (E1).
- Das Modell achtet dabei stark auf den Sensorsitz: Verdreht man die Sensoren im Test am Computer nur um 20°, fällt der Random Forest von 0,95 auf 0,38, obwohl der Gang exakt derselbe ist (E6).
- Nur mit den Achsen-Mittelwerten sind es schon 0,87, nur mit den drehungsunabhängigen Beträgen 0,64 (E3). Im Gang steckt also echte Information, aber weniger, als die 0,95 vermuten lassen.
- Kein einzelner Sensor reicht an alle vier heran: einzeln 0,70 bis 0,81 (rechtes Handgelenk am besten, warum haben wir nicht untersucht), zusammen 0,95 (E4).

**35. Was zeigen der Lage-Test (E3) und der Dreh-Test (E6)?**
- Lage-Test: „nur_mittelwerte“ (0,87) ist fast so gut wie „alle“ (0,95). Der Sensorsitz reicht fast allein zur Unterscheidung. „nur_betraege“ (0,64) zeigt, was ohne Lageinformation übrig bleibt, und liegt weit über dem Zufall (0,045).
- Dreh-Test: Im Test wird jeder Sensor am Computer um einen festen Winkel in eine zufällige Richtung gedreht (`e6_dreh_test`). „alle“ fällt von 0,95 über 0,74 (10°) auf 0,38 (20°) und 0,10 (45°). „nur_betraege“ bleibt bei 0,64, weil sich ein Betrag beim Drehen nicht ändert.
- Der Dreh-Test ist der stärkere Beleg: Es ändert sich nur der Sitz, alles andere bleibt gleich. Aber es ist eine Rechnung am Computer, kein echtes neues Anlegen.

**36. Erkennt das Modell jemanden an einem anderen Tag wieder (E5)?**
- Zwei Personen, 39 Clips: 77 % erkannt, am selben Tag 94 %. Eine Person wurde in beide Richtungen erkannt, die andere an einem Tag gar nicht (0 von 6 Clips).
- Der Grund war der Sitz: Ihr Sensor am Oberschenkel saß an den beiden Tagen rund 75° verschieden. Dreht man die Testdaten am Computer in die alte Lage zurück, werden 6 von 6 Clips erkannt (`e5_zurueckgedreht`). Bei der anderen Person waren es nur rund 20°, dort ändert das Zurückdrehen nichts.
- Das Zurückdrehen ist kein fairer Test, weil man die Person dafür schon kennen muss. Und zwei Personen sind ein Hinweis, kein Beleg.
- Erkennt das Modell vielleicht nur das Gerät? Kaum. Der Kurs hatte zwei baugleiche Sensorsätze: 12 Personen trugen nur Satz A, 8 nur Satz B, 2 beide. Das Gerät verrät also höchstens die Gruppe. Und wer an zwei Tagen gemessen wurde, trug am zweiten Tag den anderen Satz. (Welcher Satz in S25 bis S29 benutzt wurde, haben wir an der genauen Abtastrate der Sensoren erkannt; in allen Sitzungen davor passt sie zum Messprotokoll.)

**37. Was zeigt die UMAP-Karte (`umap_karte.py`), und was zeigt sie nicht?**
- UMAP macht aus 192 Merkmalen zwei Zahlen, sodass ähnliche Fenster nah beieinander liegen. Es sieht weder Person noch Aktivität (unüberwacht), die Farben kommen erst beim Zeichnen dazu.
- Aktivitäten bilden klare Gruppen: Von den 15 ähnlichsten Fenstern anderer Personen zeigen 97 % dieselbe Aktivität. Beim Gehen bildet fast jede Person eine eigene Insel.
- Größe: kein gesicherter Verlauf (19 Personen, Vertausch-Test p = 0,18). Aktive Tage pro Woche: kein Verlauf (17 Personen, p = 0,94). Gewicht wurde nicht erfasst.
- Vorsicht: Die Achsen haben keine Einheit, und der Abstand zwischen weit entfernten Inseln bedeutet wenig. Darum rechnen wir die Anteile und Tests in den 192 Merkmalen nach und nicht auf der Karte.

**38. Was würdet ihr als Nächstes tun?**
- Viele Personen an mehreren Tagen messen und die Sensoren jedes Mal neu anlegen. Erst das zeigt echte Wiedererkennung.
- Merkmale, die vom Sensorsitz unabhängig sind (Beträge, Schrittfrequenz), weiter ausbauen; 1D-CNN aus der Pipeline; Fensterlänge variieren.

## H. Datenschutz und Ethik

**39. Warum ist Personenerkennung aus Gangdaten heikel?**
- Der Gang kann eine Person identifizieren; das kann biometrisch sein (DSGVO Art. 4 Nr. 14, bei Identifizierung Art. 9).
- Deshalb nur pseudonymisierte IDs, nur im Rahmen der Einwilligung (Abschnitt 10), keine Messdaten, keine Ergebnisse pro Person und keine trainierten Modelle im öffentlichen Repo.

## I. Arbeitsweise

**40. Wer hat was gemacht?**
- Siehe `CONTRIBUTIONS.md`. Jede Person kennt ihren Teil im Detail und den Rest im Überblick.

**41. Habt ihr KI-Werkzeuge genutzt?**
- Ehrlich und genau so, wie es im README unter „Entstehung und KI-Nutzung“ steht: wofür, und was ihr selbst gemacht, geprüft und entschieden habt.

---

## Wenn ihr etwas nicht wisst

Nicht raten. Sagt, was ihr sicher wisst, und wie ihr den Rest herausfinden würdet, zum Beispiel:
„Das würde ich prüfen, indem ich `GAP_S` in `config.py` auf 0 setze und E2 vergleiche.“
