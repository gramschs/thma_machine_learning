---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 11.4 Übungen

Diese Aufgaben sind für das Selbststudium zuhause gedacht und wiederholen den
Stoff der Kapitel 11.1 bis 11.3. Rechnen Sie mit gut einer Stunde
Bearbeitungszeit. Die Übung besteht aus zwei Projekten mit bekannten
Datensätzen. In Projekt 11.1 trainieren Sie ein neuronales Netz, das das
Geschlecht von Pinguinen vorhersagt, und erleben, wie wichtig das Skalieren
ist. In Projekt 11.2 tritt ein neuronales Netz beim Beton gegen den Random
Forest an.

Bei den meisten Teilen finden Sie einen Kontrollwert. Damit können Sie prüfen,
ob Ihr Zwischenergebnis stimmt, bevor Sie weiterarbeiten. Die Kontrollwerte
gelten nur für die angegebenen Werte von `random_state`.

Beide Datensätze stehen über das Download-Symbol rechts oben zur Verfügung.
Speichern Sie sie in denselben Ordner wie dieses Jupyter Notebook.

* `pinguine.csv`: Messungen an 344 Pinguinen aus der Antarktis, Spaltennamen
  und Einträge ins Deutsche übersetzt (Quelle: [A. M. Horst, A. P. Hill, K. B.
  Gorman, palmerpenguins](https://doi.org/10.5281/zenodo.3960218), Lizenz CC0)
* `beton_DE.csv`: 1030 Laborversuche zur Druckfestigkeit von Beton,
  Spaltennamen ins Deutsche übersetzt (Quelle: [I-C. Yeh, Concrete Compressive
  Strength, UCI Machine Learning Repository](https://doi.org/10.24432/C5PK67),
  Lizenz CC BY 4.0)

## Projekt 11.1: Männchen oder Weibchen, die zweite Runde

Bei Pinguinen sehen Männchen und Weibchen fast gleich aus. Aus den Körpermaßen
und der Art lässt sich das Geschlecht aber recht gut vorhersagen. Ein Random
Forest bestimmt es bei gut 9 von 10 Pinguinen richtig. Schafft das ein
neuronales Netz auch? Rechnen Sie mit etwa 40 Minuten.

### Teil 1: Ein erstes neuronales Netz

Lesen Sie die Datei `pinguine.csv` mit der Spalte `Nr.` als Zeilenindex ein.
Löschen Sie alle Zeilen, in denen mindestens ein Wert fehlt. Kodieren Sie die
Art mit der One-Hot-Kodierung. Verwenden Sie als Eingabedaten die vier
Körpermaße und die kodierte Art, als Zielgröße das Geschlecht. Legen Sie 20 %
der Daten als Testdaten zur Seite, mit `random_state=0` und gleichem
Verhältnis von Männchen und Weibchen in beiden Teilen.

Trainieren Sie mit den unskalierten Daten ein neuronales Netz mit einer
versteckten Schicht aus 10 Neuronen, mit `max_iter=2000` und `random_state=0`.

1. Welche Accuracy erreicht das Netz auf den Trainings- und auf den
   Testdaten? Ein Referenzmodell, das immer das häufigere Geschlecht
   vorhersagt, erreicht auf den Testdaten 0.51. Wie schneidet das Netz im
   Vergleich ab?
2. Wie viele Parameter (Gewichte und Bias-Werte) muss das Netz lernen?
   Vergleichen Sie mit der Anzahl der Trainingsdaten.

Zur Kontrolle: Nach dem Löschen bleiben 333 Pinguine übrig.

```{code-cell} python
# Code-Zelle
```

### Teil 2: Daten standardisieren

Lassen Sie sich für die Eingabedaten der Trainingsdaten das Minimum und das
Maximum jeder Spalte ausgeben. Was fällt Ihnen auf?

Standardisieren Sie die Eingabedaten mit dem `StandardScaler`. Passen Sie ihn
nur an die Trainingsdaten an und rechnen Sie damit Trainings- und Testdaten
um. Trainieren Sie dasselbe Netz wie in Teil 1 noch einmal mit den
standardisierten Daten.

1. Welche Accuracy erreicht das Netz jetzt auf den Trainings- und auf den
   Testdaten?
2. Erklären Sie, warum das Standardisieren so viel bewirkt. Denken Sie dabei
   an die gewichtete Summe, die jedes Neuron bildet.

Zur Kontrolle: Auf den Trainingsdaten erreicht das Netz jetzt eine Accuracy von
0.917.

```{code-cell} python
# Code-Zelle
```

### Teil 3: Gittersuche

Suchen Sie jetzt mit einer Gittersuche auf den standardisierten
Trainingsdaten eine bessere Konfiguration. Verwenden Sie fünf Folds, mischen
Sie die Daten vorher und sorgen Sie dafür, dass das Verhältnis der
Geschlechter in jedem Fold erhalten bleibt. Setzen Sie bei der Aufteilung
`random_state=0`. Das Basismodell erhält `max_iter=2000` und `random_state=0`.

Durchsuchen Sie diese Architekturen: eine versteckte Schicht mit 5, mit 10 oder
mit 50 Neuronen sowie zwei versteckte Schichten mit je 10 Neuronen. Kombinieren
Sie sie mit den Regularisierungsstärken 0.0001, 0.01 und 1.

1. Welche Kombination ist am besten, und welchen Validierungsscore erreicht
   sie?
2. Bewerten Sie das beste Netz mit den Testdaten. Vergleichen Sie mit dem Netz
   aus Teil 2. Was hat bei diesem Datensatz mehr gebracht, das Standardisieren
   oder die Gittersuche?

Zur Kontrolle: Der beste Validierungsscore beträgt 0.906.

```{code-cell} python
# Code-Zelle
```

## Projekt 11.2: Beton, die vierte Runde

Für die Druckfestigkeit von Beton haben wir schon viele Modelle trainiert. Am
besten schnitten bisher der Random Forest und XGBoost ab, beide mit einem
R²-Score von 0.93 auf den Testdaten. Jetzt tritt ein neuronales Netz gegen
sie an. Rechnen Sie mit etwa 30 Minuten.

### Teil 1: Neuronales Netz für die Regression

Lesen Sie die Datei `beton_DE.csv` mit der Spalte `Nr.` als Zeilenindex ein und
teilen Sie die Daten mit 20 % Testdaten und `random_state=0` auf. Verwenden Sie
die sieben Bestandteile und das Alter als Merkmale, die Druckfestigkeit als
Zielgröße.

Für Regressionsaufgaben gibt es den `MLPRegressor`. Er wird ebenfalls aus
`sklearn.neural_network` importiert und genauso verwendet wie der
`MLPClassifier`. Die Methode `.score()` liefert den R²-Score.

Trainieren Sie zwei neuronale Netze mit den voreingestellten Werten,
`max_iter=2000` und `random_state=0`. Das erste Netz erhält die Rohdaten, das
zweite die standardisierten Daten.

1. Vergleichen Sie die R²-Scores beider Netze auf den Trainings- und
   Testdaten.
2. Beim Random Forest haben wir die Betondaten nie skaliert. Warum war das dort
   nicht nötig?

Zur Kontrolle: Das Netz mit den Rohdaten erreicht auf den Trainingsdaten einen
R²-Score von 0.76.

```{code-cell} python
# Code-Zelle
```

### Teil 2: Gittersuche und Modellwahl

Suchen Sie mit einer Gittersuche auf den standardisierten Trainingsdaten eine
gute Konfiguration. Verwenden Sie fünf Folds, mischen Sie die Daten vorher und
setzen Sie bei der Aufteilung `random_state=0`. Das Basismodell erhält
`max_iter=5000` und `random_state=0`.

Durchsuchen Sie diese Architekturen: eine versteckte Schicht mit 10 oder mit 50
Neuronen sowie zwei versteckte Schichten mit 50 und 50 oder mit 100 und 50
Neuronen. Kombinieren Sie sie mit den Regularisierungsstärken 0.0001 und 1.

1. Welche Kombination ist am besten, und welchen Validierungsscore erreicht
   sie?
2. Ein Random Forest mit den voreingestellten Werten und `random_state=0`
   erreicht mit derselben Fold-Aufteilung einen mittleren Validierungsscore von
   0.897, bei einer Standardabweichung von 0.022. Welches Modell würden Sie dem
   Betonwerk empfehlen? Begründen Sie.
3. Wann lohnt sich ein neuronales Netz? Ziehen Sie ein Fazit aus beiden
   Projekten.

Zur Kontrolle: Der beste Validierungsscore beträgt 0.898. Die Gittersuche
dauert etwa eine Minute.

```{code-cell} python
# Code-Zelle
```
