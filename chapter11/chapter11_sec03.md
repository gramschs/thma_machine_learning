---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: ../notebooks/chapter11/chapter11_sec03.ipynb
    title: chapter11_sec03.ipynb
  - file: 3ddruck_gittersuche.csv
    title: 3ddruck_gittersuche.csv
  - file: chapter11_sec03.md
    title: chapter11_sec03.md
---

# 11.3 Neuronale Netze mit Scikit-Learn

Im letzten Kapitel haben wir gesehen, wie künstliche Neuronen zu einem
mehrschichtigen Perzeptron zusammengesetzt werden. Die Gewichte haben wir dabei
nie selbst berechnet. In diesem Kapitel trainieren wir ein neuronales Netz mit
Scikit-Learn und lassen die Bibliothek die Gewichte aus den Daten bestimmen.
Dabei sehen wir, warum die Daten dafür skaliert werden müssen, wie wir die
Architektur des Netzes festlegen und wie die Gittersuche eine gute
Konfiguration findet.

## Lernziele

```{admonition} Lernziele
:class: attention
* [ ] Sie können mit Scikit-Learn ein neuronales Netz zur Klassifikation
  trainieren und wissen, warum die Daten dafür skaliert werden müssen.
* [ ] Sie wissen, was die **Architektur** eines neuronalen Netzes ist, und
  können sie mit `hidden_layer_sizes` festlegen.
* [ ] Sie können Architektur, **Regularisierung** und Aktivierungsfunktion
  eines neuronalen Netzes mit einer Gittersuche optimieren.
```

## Ein neuronales Netz trainieren

Schauen wir uns an, wie das Training eines neuronalen Netzes in Scikit-Learn
funktioniert. Dazu erzeugen wir mit der Funktion `make_circles()` künstliche
Daten für eine binäre Klassifikationsaufgabe. Die Datenpunkte der einen Klasse
liegen in einem inneren Kreis, die der anderen Klasse in einem äußeren Ring.
Wir teilen die Daten in Trainings- und Testdaten auf und lassen sie
visualisieren.

```{code-cell} python
import pandas as pd
import plotly.express as px
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# künstliche Daten erzeugen
X, y = make_circles(noise=0.2, factor=0.5, random_state=1)
daten = pd.DataFrame({
    'Merkmal 1': X[:, 0],
    'Merkmal 2': X[:, 1],
    'Klasse': y
})
daten['Klasse'] = daten['Klasse'].astype('category')

# Aufteilung in Trainings- und Testdaten
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

fig = px.scatter(daten, x='Merkmal 1', y='Merkmal 2', color='Klasse',
                 title='Künstliche Daten')
fig.show()
```

Neuronale Netze befinden sich im Untermodul `sklearn.neural_network`. Da es sich
um eine Klassifikationsaufgabe handelt, laden wir das mehrschichtige Perzeptron
mit `MLPClassifier`. Weitere Details stehen in der [Dokumentation Scikit-Learn →
MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).
Wie gewohnt trainieren wir das Modell mit `.fit()` und geben die Accuracy für
die Trainings- und Testdaten mit `.score()` aus. Damit unsere Ergebnisse mit
dem Vorlesungsskript vergleichbar sind, setzen wir `random_state=0`.

```{code-cell} python
from sklearn.neural_network import MLPClassifier

# Auswahl des Modells
neuronales_netz = MLPClassifier(random_state=0)

# Training
neuronales_netz.fit(X_train, y_train)

# Bewertung
accuracy_training = neuronales_netz.score(X_train, y_train)
accuracy_test = neuronales_netz.score(X_test, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Beim Training erscheint die Warnung `Stochastic Optimizer: Maximum iterations
(200) reached and the optimization hasn't converged yet.` Die Gewichte des
neuronalen Netzes werden mit einem iterativen Verfahren bestimmt, das sie
Schritt für Schritt verbessert. Damit das Verfahren nicht endlos läuft, ist die
Anzahl der Schritte (Iterationen) begrenzt. Die Warnung besagt, dass die Suche
nach guten Gewichten nach 200 Schritten abgebrochen wurde, obwohl sie noch
nicht fertig war. Wir erhöhen die Grenze mit dem optionalen Argument
`max_iter=2000` und wiederholen das Training.

```{code-cell} python
# Auswahl des Modells mit maximal 2000 Iterationen
neuronales_netz = MLPClassifier(max_iter=2000, random_state=0)

# Training
neuronales_netz.fit(X_train, y_train)

# Bewertung
accuracy_training = neuronales_netz.score(X_train, y_train)
accuracy_test = neuronales_netz.score(X_test, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Jetzt reichen die Schritte aus, und das Netz ordnet 92 % der Testdaten richtig
ein.

Bei unseren künstlichen Daten liegen beide Merkmale zwischen etwa -1.3 und 1.1.
Im Maschinenbau messen wir dagegen oft Größen in ganz unterschiedlichen
Einheiten und Größenordnungen, etwa Temperaturen in °C, Drücke in bar oder
Drehzahlen in 1/min. Stellen wir uns vor, die beiden Merkmale wären Längen in
Metern. Geben wir Merkmal 2 stattdessen in Millimetern an, ändert sich an den
Daten inhaltlich nichts. Die Zahlen werden nur 1000-mal größer.

```{code-cell} python
# Merkmal 2 in Millimetern statt in Metern
X_train_mm = X_train.copy()
X_train_mm[:, 1] = 1000 * X_train[:, 1]
X_test_mm = X_test.copy()
X_test_mm[:, 1] = 1000 * X_test[:, 1]

neuronales_netz = MLPClassifier(max_iter=2000, random_state=0)
neuronales_netz.fit(X_train_mm, y_train)

accuracy_training = neuronales_netz.score(X_train_mm, y_train)
accuracy_test = neuronales_netz.score(X_test_mm, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Das Netz versagt jetzt völlig. Auf den Testdaten liegt es sogar bei weniger als
der Hälfte richtiger Prognosen. Der Grund liegt in der gewichteten Summe, die
jedes Neuron bildet. Zu Beginn des Trainings sind alle Gewichte kleine
Zufallszahlen, die zu Eingaben in der Größenordnung von 1 passen. Mit Werten in
den Hunderten bis Tausenden bestimmt Merkmal 2 die gewichtete Summe fast
allein, und Merkmal 1 geht darin unter. Von diesem Start aus findet das
iterative Verfahren keine guten Gewichte. Es bleibt nach wenigen Schritten
stecken und hört auf. Diesmal erscheint deshalb keine Warnung, und auch mehr
Iterationen ändern nichts.

Die Abhilfe kennen wir aus Kapitel 8. Wir standardisieren die Daten mit dem
`StandardScaler`, sodass jedes Merkmal den Mittelwert 0 und die
Standardabweichung 1 hat. Den Scaler passen wir mit `.fit()` nur an die
Trainingsdaten an und rechnen dann mit `.transform()` Trainings- und Testdaten
um.

```{code-cell} python
from sklearn.preprocessing import StandardScaler

# Daten standardisieren
standardisierung = StandardScaler()
standardisierung.fit(X_train_mm)
X_train_standardisiert = standardisierung.transform(X_train_mm)
X_test_standardisiert = standardisierung.transform(X_test_mm)

neuronales_netz = MLPClassifier(max_iter=2000, random_state=0)
neuronales_netz.fit(X_train_standardisiert, y_train)

accuracy_training = neuronales_netz.score(X_train_standardisiert, y_train)
accuracy_test = neuronales_netz.score(X_test_standardisiert, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Mit den standardisierten Daten erreicht das Netz wieder 92 % auf den
Testdaten. Nach dem Standardisieren spielt die Einheit keine Rolle mehr. Für
neuronale Netze gilt deshalb: Die Daten werden vor dem Training immer skaliert.
Das ist meistens wirksamer, als die Anzahl der Iterationen zu erhöhen.

```{admonition} Mini-Übung
:class: tip
Übertragen Sie das Vorgehen auf einen Datensatz aus der Fertigung. Die Datei
`3ddruck_gittersuche.csv` enthält 300 3D-Druckaufträge. Ein neuronales Netz
soll vorhersagen, ob ein Druck erfolgreich war (`Erfolgreich`: ja/nein).

1. Lesen Sie die Datei ein. Verwenden Sie als Eingabedaten die Merkmale
   `Drucktemperatur (C)`, `Betttemperatur (C)` und
   `Druckgeschwindigkeit (mm/s)` und als Zielgröße das Merkmal `Erfolgreich`.
   Wählen Sie für Daten und Zielgröße andere Namen als im Fließtext, damit Sie
   die Beispieldaten nicht überschreiben. Teilen Sie die Daten mit
   `random_state=0` in Trainings- und Testdaten auf.
2. Trainieren Sie ein neuronales Netz mit der voreingestellten Architektur,
   maximal 2000 Iterationen und `random_state=0` auf den unskalierten Daten.
   Wie hoch ist die Accuracy auf den Trainings- und Testdaten? In den
   Testdaten sind 64 % der Drucke erfolgreich. Wie schneidet das Netz im
   Vergleich zu einem Modell ab, das immer "ja" vorhersagt?
3. Standardisieren Sie die Eingabedaten und trainieren Sie das Netz erneut. Was
   ändert sich?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Daten ins richtige Format bringen
druckversuche = pd.read_csv('3ddruck_gittersuche.csv')
X_druck = druckversuche[['Drucktemperatur (C)', 'Betttemperatur (C)', 'Druckgeschwindigkeit (mm/s)']]
y_druck = druckversuche['Erfolgreich']
X_druck_train, X_druck_test, y_druck_train, y_druck_test = train_test_split(X_druck, y_druck, random_state=0)

# neuronales Netz mit unskalierten Daten
netz_druck = MLPClassifier(max_iter=2000, random_state=0)
netz_druck.fit(X_druck_train, y_druck_train)
accuracy_training_druck = netz_druck.score(X_druck_train, y_druck_train)
accuracy_test_druck = netz_druck.score(X_druck_test, y_druck_test)
print(f'unskaliert: Accuracy Trainingsdaten {accuracy_training_druck:.2f}, Testdaten {accuracy_test_druck:.2f}')
```

Zu 2. Das Netz erreicht auf den Trainingsdaten 0.69 und auf den Testdaten nur
0.60. Ein Modell, das immer "ja" vorhersagt, käme auf den Testdaten auf 0.64.
Das Netz ist also schlechter als diese einfache Regel. Die Merkmale liegen
zwischen 20 und 272, also weit weg von der Größenordnung 1.

```python
standardisierung_druck = StandardScaler()
standardisierung_druck.fit(X_druck_train)
X_druck_train_standardisiert = standardisierung_druck.transform(X_druck_train)
X_druck_test_standardisiert = standardisierung_druck.transform(X_druck_test)

netz_druck = MLPClassifier(max_iter=2000, random_state=0)
netz_druck.fit(X_druck_train_standardisiert, y_druck_train)
accuracy_training_druck = netz_druck.score(X_druck_train_standardisiert, y_druck_train)
accuracy_test_druck = netz_druck.score(X_druck_test_standardisiert, y_druck_test)
print(f'standardisiert: Accuracy Trainingsdaten {accuracy_training_druck:.2f}, Testdaten {accuracy_test_druck:.2f}')
```

Zu 3. Mit den standardisierten Daten erreicht das Netz 0.76 auf den
Trainings- und auf den Testdaten. Es liegt jetzt deutlich über der einfachen
Regel mit 0.64.
````

## Architektur des neuronalen Netzes ändern

Neuronale Netze sind Netze aus künstlichen Neuronen. Aber wie sind diese
Neuronen zusammengesetzt? Wie viele versteckte Schichten gibt es, und wie viele
Neuronen hat jede Schicht? Diesen Aufbau nennen wir die **Architektur** des
neuronalen Netzes.

Die Voreinstellung für die versteckten Schichten ist
`hidden_layer_sizes=(100,)`. Dem optionalen Argument `hidden_layer_sizes` wird
ein Tupel mit ganzen Zahlen übergeben. Hier enthält das Tupel nur eine Zahl,
nämlich 100. Das bedeutet, dass das neuronale Netz eine versteckte Schicht mit
100 Neuronen hat. Besteht das Tupel aus mehreren Zahlen, zum Beispiel
`(50, 20, 40)`, dann gibt die erste Zahl die Anzahl der Neuronen in der ersten
versteckten Schicht an (also 50), die zweite Zahl die Anzahl der Neuronen in
der zweiten Schicht (also 20) und so weiter. Das Komma in `(100,)` macht aus
der Zahl ein Tupel.

Mit dieser Voreinstellung können wir abschätzen, wie viele Parameter das Netz
hat. Bei zwei Merkmalen, einer versteckten Schicht mit 100 Neuronen und einem
Ausgabeneuron brauchen wir insgesamt $2 \cdot 100 + 100 + 100 \cdot 1 + 1 = 401$
Parameter (Gewichte und Bias-Werte). Für das Training haben wir aber nur 75
Datenpunkte, also weniger als ein Fünftel so viele Informationen wie
Parameter. Damit besteht die Gefahr von Overfitting. Wir probieren deshalb ein
viel kleineres Netz aus, mit zwei versteckten Schichten aus jeweils zwei
Neuronen. Damit wir die Entscheidungsgrenzen in den ursprünglichen Koordinaten
zeichnen können, verzichten wir in diesem Abschnitt ausnahmsweise auf das
Standardisieren. Bei den Kreisdaten geht das, weil beide Merkmale schon in der
Größenordnung von 1 liegen.

```{code-cell} python
# Auswahl des Modells
neuronales_netz = MLPClassifier(hidden_layer_sizes=(2, 2), max_iter=2000, random_state=0)

# Training
neuronales_netz.fit(X_train, y_train)

# Bewertung
accuracy_training = neuronales_netz.score(X_train, y_train)
accuracy_test = neuronales_netz.score(X_test, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Die Accuracy auf Trainings- und Testdaten ist schlecht. Wir zeichnen die
Entscheidungsgrenzen ein, um zu sehen, wo das neuronale Netz die Trennlinien
zieht. Den Code für die Visualisierung blenden wir aus, da er nicht
prüfungsrelevant ist.

```{code-cell} python
:tags: ["hide-input"]
import numpy as np
import plotly.graph_objects as go

# Gitter für den Konturplot erzeugen
achse = np.linspace(-1.5, 1.5, 50)
gitter_x, gitter_y = np.meshgrid(achse, achse)
gitter_punkte = np.column_stack([gitter_x.ravel(), gitter_y.ravel()])
wahrscheinlichkeit = neuronales_netz.predict_proba(gitter_punkte)[:, 1]
Z = wahrscheinlichkeit.reshape(gitter_x.shape)

# Streudiagramm der Daten und Konturplot der Entscheidungsgrenzen
streudiagramm = go.Scatter(x=X[:, 0], y=X[:, 1], mode='markers',
                           marker=dict(color=y, colorscale='BlueRed_r'))
konturen = go.Contour(x=achse, y=achse, z=Z, opacity=0.2, colorscale='BlueRed_r')

fig = go.Figure()
fig.add_trace(konturen)
fig.add_trace(streudiagramm)
fig.update_layout(title='Künstliche Daten und Entscheidungsgrenzen des neuronalen Netzes',
                  xaxis_title='Merkmal 1', yaxis_title='Merkmal 2')
fig.show()
```

Dieses neuronale Netz ist nicht komplex genug, um den inneren Kreis vom
äußeren Ring zu trennen. Probieren wir zwei versteckte Schichten mit jeweils
fünf Neuronen aus.

```{code-cell} python
# Auswahl des Modells
neuronales_netz = MLPClassifier(hidden_layer_sizes=(5, 5), max_iter=2000, random_state=0)

# Training
neuronales_netz.fit(X_train, y_train)

# Bewertung
accuracy_training = neuronales_netz.score(X_train, y_train)
accuracy_test = neuronales_netz.score(X_test, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.2f}')
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Erneut lassen wir die Entscheidungsgrenzen visualisieren.

```{code-cell} python
:tags: ["hide-input"]
wahrscheinlichkeit = neuronales_netz.predict_proba(gitter_punkte)[:, 1]
Z = wahrscheinlichkeit.reshape(gitter_x.shape)

konturen = go.Contour(x=achse, y=achse, z=Z, opacity=0.2, colorscale='BlueRed_r')

fig = go.Figure()
fig.add_trace(konturen)
fig.add_trace(streudiagramm)
fig.update_layout(title='Künstliche Daten und Entscheidungsgrenzen des neuronalen Netzes',
                  xaxis_title='Merkmal 1', yaxis_title='Merkmal 2')
fig.show()
```

Die Accuracy auf Trainings- und Testdaten ist gut, und die Entscheidungsgrenzen
sind plausibel. Das Netz mit zwei Schichten aus je fünf Neuronen hat nur
$2 \cdot 5 + 5 + 5 \cdot 5 + 5 + 5 \cdot 1 + 1 = 51$ Parameter. Es ist damit
fast so gut wie das voreingestellte Netz mit 401 Parametern. Ein so großes Netz
brauchen wir hier also nicht.

Hier haben wir die Architekturen der Einfachheit halber mit den Testdaten
verglichen. Für eine echte Auswahl brauchen wir Validierungsdaten, damit die
Testdaten unbefangen bleiben. Das erledigt im nächsten Abschnitt die
Gittersuche für uns.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung mit den standardisierten Daten fort.

1. Trainieren Sie neuronale Netze mit drei verschiedenen Architekturen: zwei
   versteckte Schichten mit je 2 Neuronen, eine versteckte Schicht mit 5
   Neuronen und zwei versteckte Schichten mit je 100 Neuronen. Verwenden Sie
   jeweils maximal 2000 Iterationen und `random_state=0`. Geben Sie die
   Accuracy auf den Trainings- und Testdaten aus.
2. Wie viele Parameter (Gewichte und Bias-Werte) hat das Netz mit einer
   Schicht aus 5 Neuronen, wie viele das Netz mit zwei Schichten aus je 100
   Neuronen? Vergleichen Sie mit der Anzahl der Trainingsdaten.
3. Welche Architektur würden Sie empfehlen? Begründen Sie.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
print(f'Anzahl Trainingsdaten: {len(X_druck_train)}')

for architektur in [(2, 2), (5,), (100, 100)]:
    netz_druck = MLPClassifier(hidden_layer_sizes=architektur, max_iter=2000, random_state=0)
    netz_druck.fit(X_druck_train_standardisiert, y_druck_train)
    accuracy_training_druck = netz_druck.score(X_druck_train_standardisiert, y_druck_train)
    accuracy_test_druck = netz_druck.score(X_druck_test_standardisiert, y_druck_test)
    print(f'Architektur {architektur}: Accuracy Trainingsdaten {accuracy_training_druck:.2f}, Testdaten {accuracy_test_druck:.2f}')
```

Zu 1.

| Architektur | Accuracy Training | Accuracy Test |
| --- | --- | --- |
| (2, 2) | 0.58 | 0.64 |
| (5,) | 0.74 | 0.77 |
| (100, 100) | 0.77 | 0.72 |

Zu 2. Bei drei Merkmalen hat das Netz mit einer Schicht aus 5 Neuronen
$3 \cdot 5 + 5 + 5 \cdot 1 + 1 = 26$ Parameter. Das Netz mit zwei Schichten aus
je 100 Neuronen hat
$3 \cdot 100 + 100 + 100 \cdot 100 + 100 + 100 \cdot 1 + 1 = 10601$ Parameter.
Für das Training stehen nur 225 Druckaufträge zur Verfügung, also gut 47-mal
weniger als Parameter.

Zu 3. Wir würden die Architektur mit einer Schicht aus 5 Neuronen empfehlen.
Das Netz `(2, 2)` ist zu klein. Mit 0.64 auf den Testdaten ist es nicht besser
als ein Modell, das immer "ja" vorhersagt. Das große Netz `(100, 100)` erreicht
auf den Trainingsdaten den höchsten Wert, auf den Testdaten aber weniger als
das kleine Netz. Bei so vielen Parametern und so wenigen Daten deutet das auf
Overfitting hin. Das Netz mit 5 Neuronen kommt mit wenigen Parametern aus und
schneidet auf den Testdaten am besten ab. Wie im Fließtext ist dieser
Vergleich mit den Testdaten nur eine erste Orientierung.
````

## Optimierung mit Gittersuche

Bisher haben wir die Architektur von Hand angepasst. Mit der Gittersuche können
wir diesen Prozess automatisieren. Sie testet systematisch alle Kombinationen
der vorgegebenen Hyperparameter mit Kreuzvalidierung auf den Trainingsdaten
und wählt die Kombination mit dem besten mittleren Validierungsscore. Wie in
Kapitel 10 teilen wir die Trainingsdaten dafür mit `StratifiedKFold` in fünf
Folds auf.

Neben der Architektur durchsuchen wir zwei weitere Hyperparameter. Das
Argument `activation` legt die Aktivierungsfunktion der versteckten Schichten
fest. Wir vergleichen die ReLU-Funktion `'relu'` mit dem Tangens hyperbolicus
`'tanh'`. Das Argument `alpha` steuert die **Regularisierung**. Regularisierung
bestraft beim Training große Gewichte. Das Netz passt sich dadurch weniger eng
an die Trainingsdaten an und neigt weniger zu Overfitting. Je größer `alpha`,
desto stärker ist diese Bremse. Die Voreinstellung ist `alpha=0.0001`.

Im Dictionary für die Gittersuche steht bei `'hidden_layer_sizes'` eine Liste
von Tupeln, also eine Liste von Architekturen. Damit die Gittersuche keine
Konvergenzwarnungen erzeugt, erlauben wir diesmal bis zu 5000 Iterationen. Wie
im ersten Abschnitt standardisieren wir die Daten vorher.

```{code-cell} python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Daten standardisieren
standardisierung = StandardScaler()
standardisierung.fit(X_train)
X_train_standardisiert = standardisierung.transform(X_train)
X_test_standardisiert = standardisierung.transform(X_test)

# Festlegung des Suchraumes
parameter_gitter = {
    'hidden_layer_sizes': [(5,), (10,), (5, 5), (10, 5), (10, 10)],
    'alpha': [0.0001, 0.001, 0.01],
    'activation': ['relu', 'tanh']
}

# Gittersuche mit 5-facher Kreuzvalidierung
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
gittersuche = GridSearchCV(MLPClassifier(max_iter=5000, random_state=0),
                           param_grid=parameter_gitter, cv=kfold)
gittersuche.fit(X_train_standardisiert, y_train)

print(gittersuche.best_params_)
print(f'Bester Validierungsscore: {gittersuche.best_score_:.2f}')
```

Das Gitter enthält $5 \cdot 3 \cdot 2 = 30$ Kombinationen. Bei fünf Folds
trainiert die Gittersuche also 150 neuronale Netze, deshalb dauert sie etwa
20 Sekunden. Am besten schneidet ein Netz mit einer versteckten Schicht aus 10
Neuronen und der ReLU-Funktion ab. Mit dieser Architektur erreichen alle drei
Regularisierungsstärken denselben Validierungsscore. Bei einem Gleichstand gibt
die Gittersuche die Kombination aus, die sie zuerst getestet hat. Wir bewerten
dieses Netz einmal mit den Testdaten.

```{code-cell} python
accuracy_test = gittersuche.score(X_test_standardisiert, y_test)
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Für das beste Modell sehen die Entscheidungsgrenzen wie folgt aus.

```{code-cell} python
:tags: ["hide-input"]
X_standardisiert = standardisierung.transform(X)
achse = np.linspace(-2.5, 2.5, 100)
gitter_x, gitter_y = np.meshgrid(achse, achse)
gitter_punkte = np.column_stack([gitter_x.ravel(), gitter_y.ravel()])
wahrscheinlichkeit = gittersuche.predict_proba(gitter_punkte)[:, 1]
Z = wahrscheinlichkeit.reshape(gitter_x.shape)

streudiagramm = go.Scatter(x=X_standardisiert[:, 0], y=X_standardisiert[:, 1], mode='markers',
                           marker=dict(color=y, colorscale='BlueRed_r'))
konturen = go.Contour(x=achse, y=achse, z=Z, opacity=0.2, colorscale='BlueRed_r')

fig = go.Figure()
fig.add_trace(konturen)
fig.add_trace(streudiagramm)
fig.update_layout(title='Standardisierte Daten und Entscheidungsgrenzen des besten neuronalen Netzes',
                  xaxis_title='Merkmal 1 (standardisiert)', yaxis_title='Merkmal 2 (standardisiert)')
fig.show()
```

Es ist schwierig, eine gute Architektur für ein neuronales Netz zu finden.
Ohne festes `random_state` würde das Ergebnis zudem jedes Mal ein wenig anders
ausfallen, weil die Startgewichte zufällig gewählt werden. Neuronale Netze
spielen ihre Stärken vor allem aus, wenn sehr viele Daten vorliegen. Auch dann
bleibt die Suche nach der besten Architektur eine Herausforderung.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung mit den standardisierten Daten fort.

1. Suchen Sie mit einer Gittersuche die beste Kombination aus Architektur und
   Regularisierungsstärke. Durchsuchen Sie eine versteckte Schicht mit 2, mit 5
   oder mit 10 Neuronen sowie zwei versteckte Schichten mit je 5 Neuronen.
   Kombinieren Sie sie mit den Regularisierungsstärken 0.0001, 0.01 und 1.
   Verwenden Sie dieselbe Fold-Aufteilung wie im Fließtext und für das Netz
   maximal 5000 Iterationen und `random_state=0`. Wie viele Kombinationen
   werden getestet, und wie viele Netze werden dabei trainiert?
2. Geben Sie die beste Kombination und den besten Validierungsscore aus.
   Bewerten Sie das gewählte Netz einmal mit den Testdaten.
3. Ein Entscheidungsbaum erreicht mit derselben Aufteilung in Trainings- und
   Testdaten und denselben Folds einen besten Validierungsscore von 0.76.
   Welches Modell würden Sie für die Druckaufträge wählen?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
parameter_gitter_druck = {
    'hidden_layer_sizes': [(2,), (5,), (10,), (5, 5)],
    'alpha': [0.0001, 0.01, 1]
}

gittersuche_druck = GridSearchCV(MLPClassifier(max_iter=5000, random_state=0),
                                 param_grid=parameter_gitter_druck, cv=kfold)
gittersuche_druck.fit(X_druck_train_standardisiert, y_druck_train)
accuracy_test_druck = gittersuche_druck.score(X_druck_test_standardisiert, y_druck_test)

print(gittersuche_druck.best_params_)
print(f'Bester Validierungsscore: {gittersuche_druck.best_score_:.2f}')
print(f'Accuracy Testdaten: {accuracy_test_druck:.2f}')
```

Zu 1. Das Gitter enthält $4 \cdot 3 = 12$ Kombinationen. Bei fünf Folds werden
dabei 60 neuronale Netze trainiert.

Zu 2. Die Gittersuche wählt das Netz mit zwei versteckten Schichten aus je 5
Neuronen und der Regularisierungsstärke 0.0001. Es erreicht einen besten
Validierungsscore von 0.74. Zwei weitere Kombinationen liegen gleichauf. Auf den
Testdaten erreicht das Netz eine Accuracy von 0.72. Das ist weniger als die
0.77 des Netzes mit einer Schicht aus 5 Neuronen aus der vorherigen
Mini-Übung. Das ist kein Widerspruch. Dort haben wir die Architektur anhand der
Testdaten ausgesucht und uns den besten von drei Testscores herausgepickt.
Dieser Wert fällt deshalb zu gut aus.

Zu 3. Das neuronale Netz ist mit 0.74 nicht besser als der Entscheidungsbaum
mit 0.76. Wir würden den Entscheidungsbaum wählen. Er ist mindestens genauso
gut, braucht keine skalierten Daten, und wir können seine Entscheidungen
nachvollziehen.
````

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir neuronale Netze mit Scikit-Learn trainiert. Vor dem
Training müssen wir die Daten skalieren, sonst findet das iterative Verfahren
keine guten Gewichte. Die Architektur legen wir mit `hidden_layer_sizes` fest,
und ein größeres Netz ist dabei nicht automatisch besser. Mit der Gittersuche
können wir Architektur, Regularisierung und Aktivierungsfunktion systematisch
optimieren.

Neuronale Netze sind ein sehr mächtiges Werkzeug, erfordern aber große
Datenmengen und ein sorgfältiges Training. Besonders gut eignen sie sich für
Bilder, Messsignale oder Texte, etwa für Kamerabilder in der
Qualitätskontrolle oder Schwingungssignale von Maschinen. Bei Daten in
Tabellenform wie in unseren Beispielen lohnt es sich oft, zuerst einfachere
ML-Modelle wie einen Random Forest auszuprobieren. Er bietet in der Regel einen
guten Kompromiss zwischen Rechenzeit und Prognosequalität.

Im nächsten Kapitel wechseln wir das Thema und beschäftigen uns mit
Zeitreihen.
