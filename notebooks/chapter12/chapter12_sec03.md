---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 12.3 Zustandsüberwachung und Prognose

Fällt das Lager einer Frässpindel unerwartet aus, steht die Maschine oft
tagelang still. Bisher haben wir den Zustand vieler Spindeln aus jeweils einer
Messung bestimmt. Heute verfolgen wir eine einzelne Spindel über ein halbes
Jahr. Wir erkennen Anomalien mit einer Warngrenze, lernen das Normalverhalten
der Lagertemperatur mit einem ML-Modell und schätzen die Restnutzungsdauer des
Lagers. Zusammen bilden diese Schritte die Grundlage für Predictive
Maintenance.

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
Wochen nach dem Tausch gehen wir davon aus, dass das Lager in Ordnung ist.
Diesen Zeitraum nennen wir **Referenzzeitraum**. Er zeigt uns, wie stark die
Amplitude bei einem intakten Lager zufällig schwankt. Wir wählen die ersten
neun Wochen vom 30. März bis zum 29. Mai.

Aus dem Referenzzeitraum berechnen wir eine **Warngrenze**: den Mittelwert plus
dreimal die Standardabweichung. Bei einem intakten Lager überschreitet nur
selten ein Messwert diese Grenze. Nach demselben Prinzip arbeiten die
Regelkarten in der Qualitätssicherung.

```{code-cell} python
referenz = daten.loc['2026-03-30':'2026-05-29']
mittelwert = referenz['Amplitude 440 Hz (m/s2)'].mean()
standardabweichung = referenz['Amplitude 440 Hz (m/s2)'].std()
warngrenze = # TODO: ???  (Warngrenze aus den beiden Werten darüber berechnen)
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
Fehlalarme. Ab August häufen sich die Überschreitungen dagegen.

Für einen Alarm reicht uns deshalb kein einzelner Wert. Wir prüfen stattdessen
den gleitenden Mittelwert über 5 Werktage, also etwa über eine Woche. In
Wochen mit einem Feiertag reicht das Fenster etwas weiter zurück. Ein einzelner
Ausreißer hebt ihn nur wenig an. Steigt die Amplitude dagegen dauerhaft, steigt
auch der gleitende Mittelwert. Die Warngrenze zeichnen wir mit der Methode
`fig.add_hline()` als waagerechte Linie in das Diagramm ein. Das Argument `y`
gibt an, in welcher Höhe die Linie liegt.

```{code-cell} python
daten['Wochenmittel 440 Hz (m/s2)'] = daten['Amplitude 440 Hz (m/s2)'].rolling(5).mean()

fig = px.line(daten, y=['Amplitude 440 Hz (m/s2)', 'Wochenmittel 440 Hz (m/s2)'],
              title='Amplitude bei 440 Hz und Warngrenze',
              labels={'variable': 'Merkmal', 'value': 'Amplitude (m/s2)'})
# TODO: ???  (Warngrenze als waagerechte Linie einzeichnen)
fig.show()

alarme = daten[daten['Wochenmittel 440 Hz (m/s2)'] > warngrenze]
alarme[['Amplitude 440 Hz (m/s2)', 'Wochenmittel 440 Hz (m/s2)']].head(3)
```

Im Juni bleibt das Wochenmittel unter der Warngrenze, die beiden Ausreißer
lösen keinen Alarm aus. Am 10. August überschreitet das Wochenmittel die
Warngrenze zum ersten Mal und bleibt danach darüber. Das spricht für einen
Lagerschaden. Allerdings kommt der Alarm einige Tage später als die ersten
Einzelwerte über der Grenze. Ein längeres Fenster bedeutet weniger Fehlalarme,
aber einen späteren Alarm.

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

Die Warngrenze liegt bei 40.8 °C. Im Juli überschreitet die Lagertemperatur sie
an den meisten Werktagen. Der Grund ist der Sommer. Die Hallentemperatur steigt
von etwa 20 °C im Frühjahr auf über 30 °C im Juli, und das Lager wird
entsprechend wärmer. Eine feste Warngrenze führt deshalb zu vielen
Fehlalarmen. Eine Lagertemperatur von 45 °C ist an einem heißen Tag im Juli
normal. An einem kühlen Tag im April wäre sie ein deutliches Warnsignal.

Welche Lagertemperatur normal ist, hängt also von den Betriebsbedingungen ab,
hier von der Hallentemperatur und der Auslastung. Diesen Zusammenhang soll ein
ML-Modell lernen. Ein Modell, das prognostiziert, welchen Wert eine Messgröße
bei einer intakten Maschine hätte, beschreibt das **Normalverhalten** der
Maschine. Wir trainieren es nur mit dem Referenzzeitraum, teilen die Zeitreihe
also nach der Zeit auf. Würden wir zufällig aufteilen, lägen auch Tage mit
Lagerschaden in den Trainingsdaten. Das Modell würde dann lernen, dass ein
warmes Lager normal ist, und den Schaden nicht melden. Weil die
Lagertemperatur annähernd linear von Hallentemperatur und Auslastung abhängt,
verwenden wir eine lineare Regression.

```{code-cell} python
from sklearn.linear_model import LinearRegression

X_referenz = # TODO: ???  (Hallentemperatur und Auslastung im Referenzzeitraum als Eingabedaten auswählen)
y_referenz = referenz['Lagertemperatur (C)']

modell = LinearRegression()
modell.fit(X_referenz, y_referenz)
print(f'Koeffizient Hallentemperatur: {modell.coef_[0]:.2f}')
print(f'Koeffizient Auslastung: {modell.coef_[1]:.3f}')
```

Steigt die Hallentemperatur um 1 K, steigt die Lagertemperatur laut Modell
ebenfalls um etwa 1 K. Jedes Prozent Auslastung erwärmt das Lager zusätzlich um
etwa 0.17 K. Das passt zur Physik, denn die Reibungswärme wächst mit der
Auslastung.

Jetzt berechnen wir für jeden Werktag die Prognose des Modells und das
Residuum, also die Differenz zwischen gemessener und prognostizierter
Lagertemperatur. Ist das Residuum positiv, ist das Lager wärmer, als es bei
diesen Betriebsbedingungen sein sollte.

```{code-cell} python
X = daten[['Hallentemperatur (C)', 'Auslastung (%)']]
daten['Prognose (C)'] = modell.predict(X)
daten['Residuum (K)'] = # TODO: ???  (Differenz zwischen gemessener und prognostizierter Lagertemperatur)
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
nicht gab. Das klappt hier, weil der Zusammenhang auch bei Hitze linear bleibt.
Darauf können wir uns aber nicht immer verlassen. Ende August beginnen die
Residuen zu steigen. Am 4. September überschreitet das Wochenmittel die
Warngrenze. Das Lager ist jetzt im Mittel der letzten Woche um mehr als 1 K
wärmer, als es bei diesen Betriebsbedingungen sein sollte. Die Temperatur
meldet den Lagerschaden also gut drei Wochen später als die Schwingung.
Lagerschäden zeigen sich häufig zuerst in den Schwingungen und erst später in
der Temperatur.

## Restnutzungsdauer schätzen

Seit dem Alarm am 10. August gehen wir von einem Lagerschaden aus. Sofort
stillstehen muss die Maschine aber nicht, denn mit einem beginnenden
Lagerschaden kann eine Spindel noch Wochen weiterlaufen. Der Hersteller
erlaubt den Weiterbetrieb, bis die Amplitude bei 440 Hz den Grenzwert
0.8 m/s² erreicht. Spätestens dann muss das Lager getauscht werden. Die Zeit,
die einem Bauteil bis zu einem solchen Grenzwert noch bleibt, nennen wir
**Restnutzungsdauer**, auf Englisch Remaining Useful Life.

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
tag_grenzwert = # TODO: ???  (Tag, an dem die Trendgerade den Grenzwert erreicht)
tag_heute = seit_alarm['Tag'].max()

print(f'Heute ist Tag {tag_heute}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert - tag_heute:.0f} Tage')
```

Nach dieser Schätzung erreicht die Amplitude den Grenzwert in 42 Tagen, also
Mitte Oktober. Weil wir die Situation nur nachspielen, können wir jetzt in die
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
schätzen wir die Restnutzungsdauer regelmäßig neu, zum Beispiel jede Woche.
Wiederholen wir die Schätzung eine Woche später am 7. September, ergibt sich
eine Restnutzungsdauer von 29 Tagen. Diese Schätzung liegt nur noch 4 Tage
daneben, ist aber immer noch etwas zu optimistisch. In der Praxis planen wir
deshalb einen Sicherheitsabstand ein und tauschen das Lager zum Beispiel am
letzten Wochenende im September. Bis dahin ist das Ersatzlager geliefert, und
die Maschine steht nur an einem Wochenende still, an dem ohnehin nicht
produziert wird.

Damit haben wir alle Bausteine für **Predictive Maintenance** zusammen, auf
Deutsch vorausschauende Instandhaltung. Bei der reaktiven Instandhaltung
reparieren wir eine Maschine erst, wenn sie ausgefallen ist. Bei der
präventiven Instandhaltung tauschen wir Bauteile in festen Abständen, oft lange
bevor sie verschlissen sind. Bei Predictive Maintenance überwachen wir den
Zustand, erkennen Schäden früh und schätzen die Restnutzungsdauer. Gewartet
wird dann, wenn es nötig ist, und zu einem Zeitpunkt, der in die Produktion
passt.

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir eine Spindel über ein halbes Jahr überwacht. Eine
Warngrenze aus dem Mittelwert und der dreifachen Standardabweichung im
Referenzzeitraum zeigt Anomalien an. Ein gleitender Mittelwert verringert
Fehlalarme durch einzelne Ausreißer, verzögert aber den Alarm. Hängt eine
Messgröße von den Betriebsbedingungen ab, lernt ein ML-Modell ihr
Normalverhalten. Wir trainieren es nur mit dem Referenzzeitraum und überwachen
die Residuen. Die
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
wir die Methoden zur Zustandsüberwachung auf eine weitere Maschine an.

## Mini-Übungen

### Mini-Übung 1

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

```{code-cell} python
# Code-Zelle
```

### Mini-Übung 2

Setzen Sie die vorherige Mini-Übung fort. Vom 11. bis 17. Mai war es im
Druckraum deutlich wärmer als im Referenzzeitraum.

1. Trainieren Sie ein lineares Modell, das die Kühlkörpertemperatur aus der
   Raumtemperatur und der Drucktemperatur prognostiziert. Verwenden Sie dafür
   nur den Referenzzeitraum. Berechnen Sie die Residuen, ihre Warngrenze und
   ihr Wochenmittel, und stellen Sie die Residuen dar. Lösen die warmen Tage im
   Mai einen Alarm aus?
2. An welchem Tag überschreitet das Wochenmittel der Residuen die Warngrenze
   zum ersten Mal? Wie viele Tage nach dem Alarm aus der Schwingung ist das?
3. Ein Kollege möchte das Modell mit allen Tagen trainieren, damit es mehr
   Trainingsdaten hat. Was spricht dagegen?

```{code-cell} python
# Code-Zelle
```

### Mini-Übung 3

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

```{code-cell} python
# Code-Zelle
```
