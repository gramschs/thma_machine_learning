---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: spindel_verlauf.csv
    title: spindel_verlauf.csv
  - file: 3ddruck_luefter_verlauf.csv
    title: 3ddruck_luefter_verlauf.csv
  - file: chapter12_sec03.md
    title: chapter12_sec03.md
---

# 12.3 Zustandsüberwachung und Prognose

Fällt das Lager einer Frässpindel unerwartet aus, steht die Maschine oft
tagelang still. Bisher haben wir den Zustand vieler Spindeln aus jeweils einer
Messung bestimmt. Heute verfolgen wir eine einzelne Spindel über ein halbes
Jahr. Wir erkennen Anomalien mit einer Warngrenze, lernen das Normalverhalten
der Lagertemperatur mit einem ML-Modell und schätzen die Restnutzungsdauer des
Lagers. Zusammen bilden diese Schritte die Grundlage für Predictive
Maintenance.

## Lernziele

```{admonition} Lernziele
:class: attention
* [ ] Sie wissen, was **Zustandsüberwachung** und eine **Anomalie** sind, und
  können Anomalien mit einer **Warngrenze** aus einem **Referenzzeitraum**
  erkennen.
* [ ] Sie können ein ML-Modell für das **Normalverhalten** einer Messgröße nur
  mit Daten aus dem Referenzzeitraum trainieren und Anomalien an großen
  Residuen erkennen.
* [ ] Sie können die **Restnutzungsdauer** durch Extrapolation eines Trends
  schätzen und wissen, warum diese Schätzung unsicher ist.
* [ ] Sie wissen, was **Predictive Maintenance** ist.
```

## Anomalien mit einer Warngrenze erkennen

Am Wochenende vom 28. und 29. März wurde das Lager der Spindel getauscht. Der
Anstieg der Lagertemperatur, den wir in Kapitel 12.1 beobachtet haben, kam vom
Verschleiß des alten Lagers. Seit dem Tausch fährt die Fräsmaschine an jedem
Werktag zu Beginn der Frühschicht einen kurzen Testlauf bei 6000 Umdrehungen
pro Minute. Ein Überwachungssystem zeichnet dabei ein Zeitfenster der
Schwingungen auf und berechnet daraus die Merkmale aus Kapitel 12.2. Am Ende
der Frühschicht speichert es zusätzlich die Hallentemperatur, die Auslastung
der Schicht und die Lagertemperatur. Die Datei `spindel_verlauf.csv` enthält
alle Werte. Die Spalte `Tag` zählt die Tage seit dem ersten Testlauf.

```{code-cell} python
import pandas as pd

daten = pd.read_csv('spindel_verlauf.csv', index_col=0, parse_dates=True)
daten.info()
```

Die Datei enthält 134 Zeilen, eine für jeden Werktag vom 30. März bis zum
9. Oktober 2026. An Wochenenden und Feiertagen gibt es keinen Testlauf. Einen
Lagerschaden hat die Amplitude bei der Überrollfrequenz 440 Hz am deutlichsten
verraten. Wir stellen sie deshalb über die Zeit dar.

```{code-cell} python
import plotly.express as px

fig = px.line(daten, y='Amplitude 440 Hz (m/s2)',
              title='Amplitude bei der Überrollfrequenz 440 Hz')
fig.show()
```

Bis Ende Juli bleibt die Amplitude meist unter 0.1 m/s². Nur am 11. Juni und
am 24. Juni ragen einzelne Werte heraus. Ab August steigt die Amplitude immer
schneller an und erreicht Anfang Oktober Werte um 1 m/s².

Den Zustand einer Maschine laufend aus Messdaten zu beurteilen, nennen wir
**Zustandsüberwachung**, auf Englisch Condition Monitoring. Dabei suchen wir
nach **Anomalien**. Eine Anomalie ist ein Messwert oder ein Verlauf, der
deutlich vom normalen Verhalten abweicht. Doch was ist normal? In den ersten
Wochen nach dem Tausch ist das Lager sicher in Ordnung. Diesen Zeitraum nennen
wir **Referenzzeitraum**. Er zeigt uns, wie stark die Amplitude bei einem
intakten Lager zufällig schwankt. Wir wählen die ersten neun Wochen vom
30. März bis zum 29. Mai.

Aus dem Referenzzeitraum berechnen wir eine **Warngrenze**: den Mittelwert plus
dreimal die Standardabweichung. Bei einem intakten Lager überschreitet nur
selten ein Messwert diese Grenze. Nach demselben Prinzip arbeiten die
Regelkarten in der Qualitätssicherung.

```{code-cell} python
referenz = daten.loc['2026-03-30':'2026-05-29']
mittelwert = referenz['Amplitude 440 Hz (m/s2)'].mean()
standardabweichung = referenz['Amplitude 440 Hz (m/s2)'].std()
warngrenze = mittelwert + 3 * standardabweichung
print(f'Warngrenze: {warngrenze:.3f} m/s2')
```

Mit einer Bedingung filtern wir die Werktage heraus, an denen die Amplitude
über der Warngrenze liegt, und lassen uns die ersten zehn davon anzeigen.

```{code-cell} python
ueber_warngrenze = daten[daten['Amplitude 440 Hz (m/s2)'] > warngrenze]
ueber_warngrenze['Amplitude 440 Hz (m/s2)'].head(10)
```

Die ersten beiden Überschreitungen am 11. und am 24. Juni sind Einzelwerte. An
den Tagen danach liegt die Amplitude wieder im normalen Bereich. Solche
Ausreißer entstehen zum Beispiel, wenn ein Hallenkran während des Testlaufs die
Maschine erschüttert. Melden wir jede Überschreitung, erhalten wir also
Fehlalarme. Ab dem 6. August häufen sich die Überschreitungen dagegen.

Für einen Alarm reicht uns deshalb kein einzelner Wert. Wir prüfen stattdessen
den gleitenden Mittelwert über 5 Werktage, also über eine Woche. Ein einzelner
Ausreißer hebt ihn nur wenig an. Steigt die Amplitude dagegen dauerhaft, steigt
auch der gleitende Mittelwert. Die Warngrenze zeichnen wir mit der Methode
`fig.add_hline()` als waagerechte Linie in das Diagramm ein. Das Argument `y`
gibt an, in welcher Höhe die Linie liegt.

```{code-cell} python
daten['Wochenmittel 440 Hz (m/s2)'] = daten['Amplitude 440 Hz (m/s2)'].rolling(5).mean()

fig = px.line(daten, y=['Amplitude 440 Hz (m/s2)', 'Wochenmittel 440 Hz (m/s2)'],
              title='Amplitude bei 440 Hz und Warngrenze',
              labels={'variable': 'Merkmal', 'value': 'Amplitude (m/s2)'})
fig.add_hline(y=warngrenze)
fig.show()

alarme = daten[daten['Wochenmittel 440 Hz (m/s2)'] > warngrenze]
alarme[['Amplitude 440 Hz (m/s2)', 'Wochenmittel 440 Hz (m/s2)']].head(3)
```

Im Juni bleibt das Wochenmittel unter der Warngrenze, die beiden Ausreißer
lösen keinen Alarm aus. Am 10. August überschreitet das Wochenmittel die
Warngrenze zum ersten Mal und bleibt danach darüber. Das Lager ist beschädigt.
Für weniger Fehlalarme bezahlen wir mit einem etwas späteren Alarm, denn die
ersten Einzelwerte über der Grenze gab es schon am 6. und 7. August. Wie lang
das Fenster sein soll, ist also eine Abwägung zwischen Fehlalarmen und einem
frühen Alarm.

```{admonition} Mini-Übung
:class: tip
Die 3D-Druckerei überwacht auch die Lüfter an den Druckköpfen. Ein Drucker hat
am 1. März einen neuen Lüfter bekommen. Die Druckfarm läuft jeden Tag. Vor dem
ersten Druckauftrag lässt der Drucker den Lüfter kurz laufen und berechnet aus
dem Zeitfenster dieselben Merkmale wie in Kapitel 12.2. Zusätzlich speichert er
für jeden Tag die mittlere Raumtemperatur, die mittlere Drucktemperatur an der
Düse und die mittlere Temperatur am Kühlkörper des Druckkopfs. Die Datei
`3ddruck_luefter_verlauf.csv` enthält diese Werte. Die Überrollfrequenz des
Lüfterlagers beträgt 340 Hz.

1. Lesen Sie die Datei so ein, dass das Datum als Zeitstempel im Index steht.
   Wählen Sie für die Daten einen anderen Namen als im Fließtext, damit Sie die
   Beispieldaten nicht überschreiben. Wie viele Tage umfasst die Zeitreihe?
   Warum gibt es anders als bei der Spindel auch Werte am Wochenende?
2. Stellen Sie die Amplitude bei 340 Hz dar. Verwenden Sie die ersten sechs
   Wochen vom 2. März bis zum 12. April als Referenzzeitraum und berechnen Sie
   die Warngrenze. An welchen Tagen bis Ende Mai liegt die Amplitude über der
   Warngrenze?
3. Berechnen Sie einen gleitenden Mittelwert über eine Woche. Wie viele Werte
   umfasst das Fenster hier? An welchem Tag überschreitet der gleitende
   Mittelwert die Warngrenze zum ersten Mal?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
import pandas as pd
import plotly.express as px

luefter = pd.read_csv('3ddruck_luefter_verlauf.csv', index_col=0, parse_dates=True)
luefter.info()
```

Zu 1. Die Zeitreihe umfasst 140 Tage vom 2. März bis zum 19. Juli 2026. Die
Druckfarm läuft auch am Wochenende, deshalb gibt es an jedem Tag einen
Testlauf.

```python
fig = px.line(luefter, y='Amplitude 340 Hz (m/s2)',
              title='Amplitude bei der Überrollfrequenz 340 Hz')
fig.show()

luefter_referenz = luefter.loc['2026-03-02':'2026-04-12']
mittelwert_luefter = luefter_referenz['Amplitude 340 Hz (m/s2)'].mean()
standardabweichung_luefter = luefter_referenz['Amplitude 340 Hz (m/s2)'].std()
warngrenze_luefter = mittelwert_luefter + 3 * standardabweichung_luefter
print(f'Warngrenze: {warngrenze_luefter:.3f} m/s2')

luefter_ueber_warngrenze = luefter[luefter['Amplitude 340 Hz (m/s2)'] > warngrenze_luefter]
luefter_ueber_warngrenze['Amplitude 340 Hz (m/s2)'].head(5)
```

Zu 2. Die Warngrenze liegt bei 0.057 m/s². Bis Ende Mai wird sie nur am
23. April überschritten. Das ist ein einzelner Ausreißer mit 0.148 m/s², danach
liegt die Amplitude wieder im normalen Bereich. Ab dem 3. Juni häufen sich die
Überschreitungen.

```python
luefter['Wochenmittel 340 Hz (m/s2)'] = luefter['Amplitude 340 Hz (m/s2)'].rolling(7).mean()

fig = px.line(luefter, y=['Amplitude 340 Hz (m/s2)', 'Wochenmittel 340 Hz (m/s2)'],
              title='Amplitude bei 340 Hz und Warngrenze',
              labels={'variable': 'Merkmal', 'value': 'Amplitude (m/s2)'})
fig.add_hline(y=warngrenze_luefter)
fig.show()

luefter_alarme = luefter[luefter['Wochenmittel 340 Hz (m/s2)'] > warngrenze_luefter]
luefter_alarme[['Amplitude 340 Hz (m/s2)', 'Wochenmittel 340 Hz (m/s2)']].head(3)
```

Zu 3. Weil es an jedem Tag einen Wert gibt, umfasst eine Woche 7 Werte. Der
gleitende Mittelwert überschreitet die Warngrenze zum ersten Mal am 8. Juni.
Der Ausreißer vom 23. April löst keinen Alarm aus.
````

## Normalverhalten mit einem ML-Modell lernen

Nicht jede Maschine hat einen Schwingungssensor, aber fast jede misst
Temperaturen. Erkennen wir den Lagerschaden auch an der Lagertemperatur? Wir
berechnen wie eben eine Warngrenze aus dem Referenzzeitraum und stellen die
Lagertemperatur zusammen mit der Hallentemperatur dar.

```{code-cell} python
mittelwert_temperatur = referenz['Lagertemperatur (C)'].mean()
standardabweichung_temperatur = referenz['Lagertemperatur (C)'].std()
warngrenze_temperatur = mittelwert_temperatur + 3 * standardabweichung_temperatur
print(f'Warngrenze: {warngrenze_temperatur:.1f} C')

fig = px.line(daten, y=['Lagertemperatur (C)', 'Hallentemperatur (C)'],
              title='Lagertemperatur und Hallentemperatur',
              labels={'variable': 'Merkmal', 'value': 'Temperatur (C)'})
fig.add_hline(y=warngrenze_temperatur)
fig.show()
```

Die Warngrenze liegt bei 40.8 °C. Im Juni überschreitet die Lagertemperatur sie
an zwei Werktagen, im Juli an 15 von 23 Werktagen. Der Grund ist der Sommer.
Die Hallentemperatur steigt von etwa 20 °C im Frühjahr auf über 30 °C im Juli,
und das Lager wird entsprechend wärmer. Eine feste Warngrenze für die
Lagertemperatur führt deshalb zu vielen Fehlalarmen. Eine Lagertemperatur von
45 °C ist an einem heißen Tag im Juli normal, zum Beispiel am 28. Juli. An
einem kühlen Tag im April wäre sie ein deutliches Warnsignal.

Normal ist also kein fester Wert. Welche Lagertemperatur normal ist, hängt von
den Betriebsbedingungen ab, hier von der Hallentemperatur und der Auslastung.
Diesen Zusammenhang soll ein ML-Modell lernen. Ein Modell, das prognostiziert,
welchen Wert eine Messgröße bei einer intakten Maschine hätte, beschreibt das
**Normalverhalten** der Maschine. Wir trainieren es nur mit dem
Referenzzeitraum, in dem das Lager sicher in Ordnung ist. Die Zeitreihe teilen
wir also nach der Zeit auf. Die ersten neun Wochen sind die Trainingsdaten, alle
späteren Werktage sind für das Modell Zukunft. Würden wir zufällig aufteilen,
lägen auch Tage mit Lagerschaden in den Trainingsdaten. Das Modell würde dann
lernen, dass ein warmes Lager normal ist, und den Schaden nicht mehr melden.
Die Lagertemperatur hängt annähernd linear von der Hallentemperatur und der
Auslastung ab. Deshalb verwenden wir eine lineare Regression.

```{code-cell} python
from sklearn.linear_model import LinearRegression

X_referenz = referenz[['Hallentemperatur (C)', 'Auslastung (%)']]
y_referenz = referenz['Lagertemperatur (C)']

modell = LinearRegression()
modell.fit(X_referenz, y_referenz)
print(f'Koeffizient Hallentemperatur: {modell.coef_[0]:.2f}')
print(f'Koeffizient Auslastung: {modell.coef_[1]:.3f}')
```

Steigt die Hallentemperatur um 1 K, steigt die Lagertemperatur laut Modell
ebenfalls um etwa 1 K. Jedes Prozent Auslastung erwärmt das Lager um etwa
0.17 K. Das passt zur Physik. Die Reibung im Lager erzeugt Wärme, die mit der
Auslastung wächst, und diese Erwärmung kommt zur Hallentemperatur hinzu.

Jetzt berechnen wir für jeden Werktag die Prognose des Modells und das
Residuum, also die Differenz zwischen gemessener und prognostizierter
Lagertemperatur. Ist das Residuum positiv, ist das Lager wärmer, als es bei
diesen Betriebsbedingungen sein sollte.

```{code-cell} python
X = daten[['Hallentemperatur (C)', 'Auslastung (%)']]
daten['Prognose (C)'] = modell.predict(X)
daten['Residuum (K)'] = daten['Lagertemperatur (C)'] - daten['Prognose (C)']
```

Auf die Residuen wenden wir dieselbe Methode an wie auf die Amplitude, also
eine Warngrenze aus dem Referenzzeitraum und einen gleitenden Mittelwert über
eine Woche. Weil `daten` jetzt neue Spalten enthält, wählen wir den
Referenzzeitraum noch einmal aus.

```{code-cell} python
referenz = daten.loc['2026-03-30':'2026-05-29']
mittelwert_residuum = referenz['Residuum (K)'].mean()
standardabweichung_residuum = referenz['Residuum (K)'].std()
warngrenze_residuum = mittelwert_residuum + 3 * standardabweichung_residuum
print(f'Warngrenze: {warngrenze_residuum:.2f} K')

daten['Wochenmittel Residuum (K)'] = daten['Residuum (K)'].rolling(5).mean()

fig = px.line(daten, y=['Residuum (K)', 'Wochenmittel Residuum (K)'],
              title='Residuen des Modells für das Normalverhalten',
              labels={'variable': 'Merkmal', 'value': 'Residuum (K)'})
fig.add_hline(y=warngrenze_residuum)
fig.show()

alarme_temperatur = daten[daten['Wochenmittel Residuum (K)'] > warngrenze_residuum]
alarme_temperatur[['Residuum (K)', 'Wochenmittel Residuum (K)']].head(3)
```

Die Warngrenze für die Residuen liegt bei 1.04 K. Im Sommer schwanken die
Residuen um null, die Hitze löst keine Fehlalarme mehr aus. Das Modell
überträgt den Zusammenhang auch auf heiße Tage, die es im Referenzzeitraum
nicht gab. Ende August beginnen die Residuen zu steigen. Am 4. September
überschreitet das Wochenmittel die Warngrenze. Das Lager ist jetzt um mehr als
1 K wärmer, als es bei diesen Betriebsbedingungen sein sollte. Die Temperatur
meldet den Lagerschaden also gut drei Wochen später als die Schwingung. Ein
Schaden zeigt sich zuerst in den Schwingungen und erst später in der
Temperatur. Trotzdem lohnt sich das Modell für das Normalverhalten, wenn es
keinen Schwingungssensor gibt. Außerdem funktioniert es für jede Messgröße, die
von den Betriebsbedingungen abhängt, zum Beispiel für die Stromaufnahme eines
Antriebs.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung fort.

1. Stellen Sie die Kühlkörpertemperatur und die Raumtemperatur dar. Berechnen
   Sie eine Warngrenze für die Kühlkörpertemperatur aus dem Referenzzeitraum.
   An welchen Tagen im Mai wird sie überschritten, und woran liegt das?
2. Trainieren Sie ein lineares Modell, das die Kühlkörpertemperatur aus der
   Raumtemperatur und der Drucktemperatur prognostiziert. Verwenden Sie dafür
   nur den Referenzzeitraum. Berechnen Sie die Residuen, ihre Warngrenze und
   ihr Wochenmittel. An welchem Tag überschreitet das Wochenmittel die
   Warngrenze zum ersten Mal? Wie viele Tage nach dem Alarm aus der Schwingung
   ist das?
3. Ein Kollege möchte das Modell mit allen Tagen trainieren, damit es mehr
   Trainingsdaten hat. Was spricht dagegen?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
mittelwert_kuehlkoerper = luefter_referenz['Kuehlkoerpertemperatur (C)'].mean()
standardabweichung_kuehlkoerper = luefter_referenz['Kuehlkoerpertemperatur (C)'].std()
warngrenze_kuehlkoerper = mittelwert_kuehlkoerper + 3 * standardabweichung_kuehlkoerper
print(f'Warngrenze: {warngrenze_kuehlkoerper:.1f} C')

fig = px.line(luefter, y=['Kuehlkoerpertemperatur (C)', 'Raumtemperatur (C)'],
              title='Kühlkörpertemperatur und Raumtemperatur',
              labels={'variable': 'Merkmal', 'value': 'Temperatur (C)'})
fig.add_hline(y=warngrenze_kuehlkoerper)
fig.show()

luefter_warm = luefter[luefter['Kuehlkoerpertemperatur (C)'] > warngrenze_kuehlkoerper]
luefter_warm[['Kuehlkoerpertemperatur (C)', 'Raumtemperatur (C)']].head(8)
```

Zu 1. Die Warngrenze liegt bei 43.5 °C. Im Mai wird sie am 11., 12., 14., 15.,
16., 17. und 24. Mai überschritten. An diesen Tagen lag die Raumtemperatur
zwischen 24.8 °C und 29.4 °C, im Referenzzeitraum dagegen nie über 23 °C. Ab dem
21. Juni wird die Grenze fast täglich überschritten. Ob das am Sommer oder am
Lüfter liegt, können wir mit einer festen Grenze nicht unterscheiden.

```python
from sklearn.linear_model import LinearRegression

X_luefter_referenz = luefter_referenz[['Raumtemperatur (C)', 'Drucktemperatur (C)']]
y_luefter_referenz = luefter_referenz['Kuehlkoerpertemperatur (C)']

modell_luefter = LinearRegression()
modell_luefter.fit(X_luefter_referenz, y_luefter_referenz)

X_luefter = luefter[['Raumtemperatur (C)', 'Drucktemperatur (C)']]
luefter['Prognose (C)'] = modell_luefter.predict(X_luefter)
luefter['Residuum (K)'] = luefter['Kuehlkoerpertemperatur (C)'] - luefter['Prognose (C)']

luefter_referenz = luefter.loc['2026-03-02':'2026-04-12']
mittelwert_residuum_luefter = luefter_referenz['Residuum (K)'].mean()
standardabweichung_residuum_luefter = luefter_referenz['Residuum (K)'].std()
warngrenze_residuum_luefter = mittelwert_residuum_luefter + 3 * standardabweichung_residuum_luefter
print(f'Warngrenze: {warngrenze_residuum_luefter:.2f} K')

luefter['Wochenmittel Residuum (K)'] = luefter['Residuum (K)'].rolling(7).mean()

fig = px.line(luefter, y=['Residuum (K)', 'Wochenmittel Residuum (K)'],
              title='Residuen des Modells für den Kühlkörper',
              labels={'variable': 'Merkmal', 'value': 'Residuum (K)'})
fig.add_hline(y=warngrenze_residuum_luefter)
fig.show()

luefter_alarme_temperatur = luefter[luefter['Wochenmittel Residuum (K)'] > warngrenze_residuum_luefter]
luefter_alarme_temperatur[['Residuum (K)', 'Wochenmittel Residuum (K)']].head(3)
```

Zu 2. Die Warngrenze für die Residuen liegt bei 0.92 K. Die warmen Tage im Mai
lösen jetzt keinen Alarm mehr aus. Das Wochenmittel überschreitet die
Warngrenze zum ersten Mal am 29. Juni, also 21 Tage nach dem Alarm aus der
Schwingung am 8. Juni. Der beschädigte Lüfter dreht langsamer und kühlt den
Kühlkörper schlechter.

Zu 3. Ab Juni ist der Lüfter beschädigt. Trainiert das Modell auch mit diesen
Tagen, lernt es die höhere Kühlkörpertemperatur als normal. Die Residuen werden
dann kleiner, und der Schaden fällt später oder gar nicht auf. Für das
Normalverhalten dürfen wir nur Tage verwenden, an denen der Lüfter sicher in
Ordnung ist.
````

## Restnutzungsdauer schätzen

Seit dem 10. August wissen wir, dass das Lager beschädigt ist. Sofort
stillstehen muss die Maschine deshalb nicht, denn die Spindel kann mit einem
beginnenden Lagerschaden noch Wochen weiterlaufen. Der Hersteller empfiehlt,
das Lager spätestens dann zu tauschen, wenn die Amplitude bei 440 Hz den
Grenzwert 0.8 m/s² erreicht. Die Zeit, die einem Bauteil bis zu einem solchen
Grenzwert noch bleibt, nennen wir **Restnutzungsdauer**, auf Englisch
Remaining Useful Life.

Wir spielen die Situation nach. Heute ist Montag, der 31. August. Die Werte ab
dem 1. September kennen wir also noch nicht. Seit dem Alarm steigt die
Amplitude. Wir beschreiben den Anstieg mit einer Trendgeraden und verlängern
sie bis zum Grenzwert. Eine Prognose über den Bereich der Trainingsdaten
hinaus ist eine Extrapolation. Die Trendgerade bestimmen wir mit einer
linearen Regression, die als einziges Merkmal den `Tag` verwendet.

```{code-cell} python
grenzwert = 0.8
seit_alarm = daten.loc['2026-08-10':'2026-08-31']

X_trend = seit_alarm[['Tag']]
y_trend = seit_alarm['Amplitude 440 Hz (m/s2)']

modell_trend = LinearRegression()
modell_trend.fit(X_trend, y_trend)
```

Die Trendgerade lautet $y = w_0 + w_1 \cdot \text{Tag}$. Den
y-Achsenabschnitt $w_0$ finden wir in `.intercept_`, die Steigung $w_1$ in
`.coef_[0]`. Der Grenzwert ist erreicht, wenn
$w_0 + w_1 \cdot \text{Tag} = 0.8$ gilt. Lösen wir nach dem Tag auf, erhalten
wir $\text{Tag} = (0.8 - w_0) / w_1$. Die Restnutzungsdauer ist der Abstand
zwischen diesem Tag und heute.

```{code-cell} python
tag_grenzwert = (grenzwert - modell_trend.intercept_) / modell_trend.coef_[0]
tag_heute = seit_alarm['Tag'].max()

print(f'Heute ist Tag {tag_heute}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert - tag_heute:.0f} Tage')
```

Nach dieser Schätzung erreicht die Amplitude den Grenzwert in 42 Tagen, also am
12. Oktober. Weil wir die Situation nur nachspielen, können wir jetzt in die
Zukunft schauen. Wir stellen alle Messwerte zusammen mit der verlängerten
Trendgeraden dar. Wie in Kapitel 7 erzeugen wir dazu Werte für den Tag, hier
von 130 bis 200, berechnen mit `predict()` die Trendgerade und fügen sie mit
`add_scatter()` hinzu.

```{code-cell} python
tage = pd.DataFrame({'Tag': range(130, 201)})
trend = modell_trend.predict(tage)

fig = px.scatter(daten, x='Tag', y='Amplitude 440 Hz (m/s2)',
                 title='Trendgerade vom 31. August und tatsächlicher Verlauf')
fig.add_scatter(x=tage['Tag'], y=trend, mode='lines', name='Trendgerade')
fig.add_hline(y=grenzwert)
fig.show()
```

Die Messwerte biegen nach oben von der Trendgeraden ab, denn Lagerschäden
wachsen meist immer schneller. Die Amplitude überschreitet den Grenzwert schon
am 2. Oktober, an Tag 186. Unsere Schätzung war um 10 Tage zu optimistisch.
Eine Gerade unterschätzt einen Anstieg, der immer steiler wird. Deshalb
schätzen wir die Restnutzungsdauer regelmäßig neu, zum Beispiel jede Woche. Am
Montag, dem 7. September, haben wir fünf Werte mehr, und sie stammen aus dem
steileren Teil des Verlaufs.

```{code-cell} python
seit_alarm = daten.loc['2026-08-10':'2026-09-07']
modell_trend.fit(seit_alarm[['Tag']], seit_alarm['Amplitude 440 Hz (m/s2)'])

tag_grenzwert = (grenzwert - modell_trend.intercept_) / modell_trend.coef_[0]
tag_heute = seit_alarm['Tag'].max()

print(f'Heute ist Tag {tag_heute}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert - tag_heute:.0f} Tage')
```

Jetzt schätzen wir eine Restnutzungsdauer von 29 Tagen, also den 6. Oktober.
Die Schätzung liegt nur noch 4 Tage daneben, ist aber immer noch etwas zu
optimistisch. In der Praxis planen wir deshalb einen Sicherheitsabstand ein.
Wir könnten das Lager zum Beispiel am Wochenende vom 26. und 27. September
tauschen. Bis dahin ist das Ersatzlager geliefert, und die Maschine steht nur
an einem Wochenende still, an dem ohnehin nicht produziert wird.

Damit haben wir alle Bausteine für **Predictive Maintenance** zusammen, auf
Deutsch vorausschauende Instandhaltung. Bei der reaktiven Instandhaltung
reparieren wir eine Maschine erst, wenn sie ausgefallen ist. Bei der
präventiven Instandhaltung tauschen wir Bauteile in festen Abständen, oft lange
bevor sie verschlissen sind. Bei Predictive Maintenance überwachen wir den
Zustand, erkennen Schäden früh und schätzen die Restnutzungsdauer. Gewartet
wird dann, wenn es nötig ist, und zu einem Zeitpunkt, der in die Produktion
passt.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung fort. Der Druckerhersteller empfiehlt, den
Lüfter zu tauschen, sobald die Amplitude bei 340 Hz den Grenzwert 0.2 m/s²
erreicht.

1. Heute ist Montag, der 22. Juni. Legen Sie eine Trendgerade durch die Werte
   seit dem Alarm aus der Schwingung am 8. Juni. An welchem Tag erreicht die
   Trendgerade den Grenzwert? Wie groß ist die Restnutzungsdauer?
2. Wiederholen Sie die Schätzung eine Woche später am 29. Juni.
3. An welchem Tag überschreitet die Amplitude den Grenzwert tatsächlich? Um wie
   viele Tage lagen die beiden Schätzungen daneben?
4. Ein neuer Lüfter kostet etwa 5 Euro und ist in wenigen Minuten getauscht.
   Lohnt es sich hier, die Restnutzungsdauer genau zu schätzen?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
grenzwert_luefter = 0.2
luefter_seit_alarm = luefter.loc['2026-06-08':'2026-06-22']

modell_trend_luefter = LinearRegression()
modell_trend_luefter.fit(luefter_seit_alarm[['Tag']], luefter_seit_alarm['Amplitude 340 Hz (m/s2)'])

tag_grenzwert_luefter = (grenzwert_luefter - modell_trend_luefter.intercept_) / modell_trend_luefter.coef_[0]
tag_heute_luefter = luefter_seit_alarm['Tag'].max()

print(f'Heute ist Tag {tag_heute_luefter}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert_luefter:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert_luefter - tag_heute_luefter:.0f} Tage')
```

Zu 1. Der 22. Juni ist Tag 112. Die Trendgerade erreicht den Grenzwert an
Tag 144, also am 24. Juli. Die geschätzte Restnutzungsdauer beträgt 32 Tage.

```python
luefter_seit_alarm = luefter.loc['2026-06-08':'2026-06-29']
modell_trend_luefter.fit(luefter_seit_alarm[['Tag']], luefter_seit_alarm['Amplitude 340 Hz (m/s2)'])

tag_grenzwert_luefter = (grenzwert_luefter - modell_trend_luefter.intercept_) / modell_trend_luefter.coef_[0]
tag_heute_luefter = luefter_seit_alarm['Tag'].max()

print(f'Heute ist Tag {tag_heute_luefter}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert_luefter:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert_luefter - tag_heute_luefter:.0f} Tage')
```

Zu 2. Eine Woche später erreicht die Trendgerade den Grenzwert an Tag 130,
also am 10. Juli. Die geschätzte Restnutzungsdauer beträgt nur noch 11 Tage.

```python
luefter_ueber_grenzwert = luefter[luefter['Amplitude 340 Hz (m/s2)'] > grenzwert_luefter]
print(luefter_ueber_grenzwert[['Tag', 'Amplitude 340 Hz (m/s2)']].head(3))

tage_luefter = pd.DataFrame({'Tag': range(95, 141)})
trend_luefter = modell_trend_luefter.predict(tage_luefter)

fig = px.scatter(luefter, x='Tag', y='Amplitude 340 Hz (m/s2)',
                 title='Trendgerade vom 29. Juni und tatsächlicher Verlauf')
fig.add_scatter(x=tage_luefter['Tag'], y=trend_luefter, mode='lines', name='Trendgerade')
fig.add_hline(y=grenzwert_luefter)
fig.show()
```

Zu 3. Die Amplitude überschreitet den Grenzwert zum ersten Mal am 7. Juli, an
Tag 127. Die erste Schätzung lag 17 Tage daneben, die zweite nur noch 3 Tage.
Beide Schätzungen waren zu optimistisch, weil der Schaden immer schneller
wächst.

Zu 4. Nein. Ein Lüfter für 5 Euro ist schnell getauscht. Wir tauschen ihn am
besten gleich nach dem Alarm. Fällt er dagegen während eines Drucks aus,
misslingt der Druck, und die Düse kann verstopfen. Eine genaue Schätzung der
Restnutzungsdauer lohnt sich vor allem bei teuren Bauteilen wie dem
Spindellager, deren Tausch und Stillstand geplant werden müssen.
````

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir eine Spindel über ein halbes Jahr überwacht. Eine
Warngrenze aus dem Mittelwert und der dreifachen Standardabweichung im
Referenzzeitraum zeigt Anomalien an. Ein gleitender Mittelwert verhindert
Fehlalarme durch einzelne Ausreißer. Hängt eine Messgröße von den
Betriebsbedingungen ab, lernt ein ML-Modell ihr Normalverhalten. Wir trainieren
es nur mit dem Referenzzeitraum und überwachen die Residuen. Die
Restnutzungsdauer schätzen wir, indem wir den Trend bis zum Grenzwert
verlängern. Weil Schäden meist immer schneller wachsen, ist diese Schätzung
eher zu optimistisch, und wir erneuern sie regelmäßig. Zusammen bilden diese
Schritte die Grundlage für Predictive Maintenance. Liegen die Verläufe vieler
Maschinen bis zum Ausfall vor, kann ein ML-Modell die Restnutzungsdauer auch
direkt aus den Merkmalen lernen.

Damit sind wir am Ende der Vorlesung angekommen. Wir haben gelernt, Daten mit
Pandas einzulesen, vorzuverarbeiten und mit Plotly darzustellen. Wir haben
Entscheidungsbäume, lineare Regression, Random Forests, XGBoost und neuronale
Netze trainiert und mit Kreuzvalidierung und passenden Gütemaßen bewertet. Zum
Schluss haben wir mit Zeitreihen eine Art von Daten kennengelernt, die im
Maschinenbau besonders häufig vorkommt. In den Übungen zu diesem Kapitel wenden
wir die Methoden zur Zustandsüberwachung auf weitere Maschinen an.
