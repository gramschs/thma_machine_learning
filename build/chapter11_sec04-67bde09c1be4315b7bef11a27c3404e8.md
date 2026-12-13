---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: ../notebooks/chapter11/chapter11_sec04.ipynb
    title: chapter11_sec04.ipynb
  - file: pinguine.csv
    title: pinguine.csv
  - file: beton_DE.csv
    title: beton_DE.csv
  - file: chapter11_sec04.md
    title: chapter11_sec04.md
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

```{admonition} Teil 1: Ein erstes neuronales Netz
:class: tip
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
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 1
:class: tip
:class: dropdown
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

pinguine = pd.read_csv('pinguine.csv', index_col=0)
pinguine = pinguine.dropna()
print(f'Anzahl Pinguine: {len(pinguine)}')

# Daten ins richtige Format bringen
pinguine_kodiert = pd.get_dummies(pinguine, columns=['Art'], dtype=int)
X = pinguine_kodiert.drop(columns=['Insel', 'Geschlecht', 'Jahr'])
y = pinguine_kodiert['Geschlecht']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
print(f'Trainingsdaten: {len(X_train)}, Merkmale: {X_train.shape[1]}')

netz = MLPClassifier(hidden_layer_sizes=(10,), max_iter=2000, random_state=0)
netz.fit(X_train, y_train)
accuracy_training = netz.score(X_train, y_train)
accuracy_test = netz.score(X_test, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.3f}')
print(f'Accuracy Testdaten: {accuracy_test:.3f}')
```
Ausgabe:
```
Anzahl Pinguine: 333
Trainingsdaten: 266, Merkmale: 7
Accuracy Trainingsdaten: 0.410
Accuracy Testdaten: 0.433
```
1. Das Netz erreicht auf den Trainingsdaten 0.410 und auf den Testdaten 0.433.
   Das ist schlechter als das Referenzmodell mit 0.51. Das Netz hat praktisch
   nichts gelernt. Eine Konvergenzwarnung erscheint trotzdem nicht. Das
   Training ist lange vor der Grenze von 2000 Iterationen stecken geblieben und
   hat aufgehört.
2. Das Netz hat 7 Eingaben (vier Körpermaße und drei Spalten für die Art), 10
   Neuronen in der versteckten Schicht und ein Ausgabeneuron. Das ergibt
   $7 \cdot 10 + 10 + 10 \cdot 1 + 1 = 91$ Parameter. Bei 266 Trainingsdaten
   sind das nicht zu viele. An der Größe des Netzes liegt das schlechte
   Ergebnis also nicht.
````

```{admonition} Teil 2: Daten standardisieren
:class: tip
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
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 2
:class: tip
:class: dropdown
```python
print(X_train.min())
print(X_train.max())
```
Ausgabe:
```
Schnabellaenge (mm)      32.1
Schnabeltiefe (mm)       13.1
Flossenlaenge (mm)      172.0
Koerpergewicht (g)     2700.0
Art_Adeliepinguin         0.0
Art_Eselspinguin          0.0
Art_Zügelpinguin          0.0
dtype: float64
Schnabellaenge (mm)      59.6
Schnabeltiefe (mm)       21.5
Flossenlaenge (mm)      231.0
Koerpergewicht (g)     6050.0
Art_Adeliepinguin         1.0
Art_Eselspinguin          1.0
Art_Zügelpinguin          1.0
dtype: float64
```
Die Merkmale liegen in sehr unterschiedlichen Größenordnungen. Das
Körpergewicht liegt zwischen 2700 g und 6050 g, die kodierte Art nur bei 0 oder
1.

```python
from sklearn.preprocessing import StandardScaler

standardisierung = StandardScaler()
standardisierung.fit(X_train)
X_train_standardisiert = standardisierung.transform(X_train)
X_test_standardisiert = standardisierung.transform(X_test)

netz = MLPClassifier(hidden_layer_sizes=(10,), max_iter=2000, random_state=0)
netz.fit(X_train_standardisiert, y_train)
accuracy_training = netz.score(X_train_standardisiert, y_train)
accuracy_test = netz.score(X_test_standardisiert, y_test)
print(f'Accuracy Trainingsdaten: {accuracy_training:.3f}')
print(f'Accuracy Testdaten: {accuracy_test:.3f}')
```
Ausgabe:
```
Accuracy Trainingsdaten: 0.917
Accuracy Testdaten: 0.910
```
1. Mit den standardisierten Daten erreicht das Netz auf den Trainingsdaten
   0.917 und auf den Testdaten 0.910. Es bestimmt das Geschlecht jetzt bei gut 9
   von 10 Pinguinen richtig, genauso gut wie der Random Forest.
2. Jedes Neuron bildet eine gewichtete Summe seiner Eingaben. Zu Beginn des
   Trainings sind alle Gewichte kleine Zufallszahlen. Weil das Körpergewicht in
   die Tausende geht, bestimmt es die gewichtete Summe fast allein. Die
   Schnabelmaße und die Art gehen darin unter. Von diesem Start aus findet das
   iterative Verfahren keine guten Gewichte. Nach dem Standardisieren liegen
   alle Merkmale in derselben Größenordnung, und jedes Merkmal fließt von
   Anfang an spürbar in die gewichtete Summe ein.
````

```{admonition} Teil 3: Gittersuche
:class: tip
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
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 3
:class: tip
:class: dropdown
```python
from sklearn.model_selection import StratifiedKFold, GridSearchCV

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

parameter_gitter = {
    'hidden_layer_sizes': [(5,), (10,), (50,), (10, 10)],
    'alpha': [0.0001, 0.01, 1]
}

basismodell = MLPClassifier(max_iter=2000, random_state=0)
gittersuche = GridSearchCV(basismodell, param_grid=parameter_gitter, cv=kfold)
gittersuche.fit(X_train_standardisiert, y_train)
print(gittersuche.best_params_)
print(f'Bester Validierungsscore: {gittersuche.best_score_:.3f}')

accuracy_test = gittersuche.score(X_test_standardisiert, y_test)
print(f'Accuracy Testdaten: {accuracy_test:.3f}')
```
Ausgabe:
```
{'alpha': 1, 'hidden_layer_sizes': (10, 10)}
Bester Validierungsscore: 0.906
Accuracy Testdaten: 0.910
```
1. Am besten schneidet das Netz mit zwei versteckten Schichten aus je 10
   Neuronen und der Regularisierungsstärke 1 ab. Es erreicht einen
   Validierungsscore von 0.906.
2. Auf den Testdaten erreicht das beste Netz 0.910, genau so viel wie das Netz
   aus Teil 2. Das Standardisieren hat die Accuracy auf den Testdaten von
   0.433 auf 0.910 gehoben, die Gittersuche danach nichts mehr. Bei diesem
   Datensatz kommt es also viel mehr auf skalierte Daten an als auf die genaue
   Architektur.
````

## Projekt 11.2: Beton, die vierte Runde

Für die Druckfestigkeit von Beton haben wir schon viele Modelle trainiert. Am
besten schnitten bisher der Random Forest und XGBoost ab, beide mit einem
R²-Score von 0.93 auf den Testdaten. Jetzt tritt ein neuronales Netz gegen
sie an. Rechnen Sie mit etwa 30 Minuten.

```{admonition} Teil 1: Neuronales Netz für die Regression
:class: tip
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
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 1
:class: tip
:class: dropdown
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

beton = pd.read_csv('beton_DE.csv', index_col=0)
beton_train, beton_test = train_test_split(beton, test_size=0.2, random_state=0)

merkmale = ['Zement (kg/m3)', 'Huettensand (kg/m3)', 'Flugasche (kg/m3)',
            'Wasser (kg/m3)', 'Fliessmittel (kg/m3)',
            'Grobzuschlag (kg/m3)', 'Feinzuschlag (kg/m3)', 'Alter (Tage)']
X_beton_train = beton_train[merkmale]
X_beton_test = beton_test[merkmale]
y_beton_train = beton_train['Druckfestigkeit (MPa)']
y_beton_test = beton_test['Druckfestigkeit (MPa)']

# Netz mit Rohdaten
netz_roh = MLPRegressor(max_iter=2000, random_state=0)
netz_roh.fit(X_beton_train, y_beton_train)
r2_training = netz_roh.score(X_beton_train, y_beton_train)
r2_test = netz_roh.score(X_beton_test, y_beton_test)
print(f'Rohdaten: Training {r2_training:.2f}, Test {r2_test:.2f}')

# Netz mit standardisierten Daten
standardisierung_beton = StandardScaler()
standardisierung_beton.fit(X_beton_train)
X_beton_train_standardisiert = standardisierung_beton.transform(X_beton_train)
X_beton_test_standardisiert = standardisierung_beton.transform(X_beton_test)

netz_standardisiert = MLPRegressor(max_iter=2000, random_state=0)
netz_standardisiert.fit(X_beton_train_standardisiert, y_beton_train)
r2_training = netz_standardisiert.score(X_beton_train_standardisiert, y_beton_train)
r2_test = netz_standardisiert.score(X_beton_test_standardisiert, y_beton_test)
print(f'Standardisiert: Training {r2_training:.2f}, Test {r2_test:.2f}')
```
Ausgabe:
```
Rohdaten: Training 0.76, Test 0.72
Standardisiert: Training 0.93, Test 0.88
```
1. Mit den Rohdaten erreicht das Netz auf den Testdaten nur einen R²-Score von
   0.72. Mit den standardisierten Daten sind es 0.88. Auch hier lohnt sich das
   Standardisieren deutlich. Zement und Zuschläge liegen bei mehreren hundert
   bis über 1000 kg/m³, das Alter zwischen 1 und 365 Tagen, das Fließmittel
   dagegen nur zwischen 0 und gut 30 kg/m³.
2. Ein Entscheidungsbaum stellt immer nur eine Frage zu einem einzelnen
   Merkmal, zum Beispiel ob das Alter größer als 21 Tage ist. Rechnen wir das
   Alter um, verschiebt sich nur die Schwelle der Frage. Die Datenpunkte werden
   genauso aufgeteilt wie vorher. Deshalb ist es Bäumen und damit auch dem
   Random Forest egal, ob die Daten skaliert sind.
````

```{admonition} Teil 2: Gittersuche und Modellwahl
:class: tip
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
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 2
:class: tip
:class: dropdown
```python
from sklearn.model_selection import KFold, GridSearchCV

kfold_beton = KFold(n_splits=5, shuffle=True, random_state=0)

parameter_gitter_beton = {
    'hidden_layer_sizes': [(10,), (50,), (50, 50), (100, 50)],
    'alpha': [0.0001, 1]
}

basismodell_beton = MLPRegressor(max_iter=5000, random_state=0)
gittersuche_beton = GridSearchCV(basismodell_beton, param_grid=parameter_gitter_beton, cv=kfold_beton)
gittersuche_beton.fit(X_beton_train_standardisiert, y_beton_train)
print(gittersuche_beton.best_params_)
print(f'Bester Validierungsscore: {gittersuche_beton.best_score_:.3f}')
```
Ausgabe:
```
{'alpha': 0.0001, 'hidden_layer_sizes': (50,)}
Bester Validierungsscore: 0.898
```
1. Am besten schneidet das Netz mit einer versteckten Schicht aus 50 Neuronen
   und der Regularisierungsstärke 0.0001 ab. Es erreicht einen
   Validierungsscore von 0.898.
2. Das Netz und der Random Forest liegen mit 0.898 und 0.897 gleichauf. Der
   Unterschied von 0.001 ist viel kleiner als die Standardabweichung von
   0.022. Wir würden den Random Forest empfehlen. Er braucht keine skalierten
   Daten, kommt ohne Gittersuche aus und ist schneller trainiert. Auf den
   Testdaten erreicht er einen R²-Score von 0.93.
3. In beiden Projekten war das neuronale Netz nach dem Standardisieren und
   einer Gittersuche nur so gut wie der Random Forest. Bei Tabellen mit einigen
   hundert oder tausend Datenpunkten sind Random Forests oft genauso gut und
   viel einfacher zu handhaben. Neuronale Netze lohnen sich vor allem, wenn
   sehr viele Daten vorliegen oder die Daten keine Tabellen sind, sondern zum
   Beispiel Bilder, Messsignale oder Texte. Dann
   lassen sich mit ihnen Aufgaben lösen, bei denen andere Modelle an ihre
   Grenzen kommen.
````
