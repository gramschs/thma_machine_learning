---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 12.1 Grundlagen von Zeitreihen

Bisher spielte die Reihenfolge der Datenpunkte in unseren Datensätzen keine
Rolle. Ob ein Auto in der Tabelle vor oder nach einem anderen steht, ändert
nichts an der Analyse. Deshalb durften wir die Daten beim Aufteilen in
Trainings- und Testdaten auch mischen. Heute betrachten wir Messwerte, bei
denen die Reihenfolge entscheidend ist. Ein Sensor misst jede Stunde die
Temperatur am Lager einer Frässpindel.
Die Spindel ist die angetriebene Welle einer Fräsmaschine, die den Fräser hält
und mit hoher Drehzahl dreht. An diesen Messwerten lernen wir, wie wir in einer
Zeitreihe einen Trend, eine Saisonalität und die Autokorrelation erkennen.

## Zeitreihen darstellen und Trend erkennen

Die Datei `spindel_temperatur.csv` enthält die Messwerte des
Temperatursensors. Die erste Spalte gibt an, wann gemessen wurde. Die zweite
Spalte enthält die Temperatur am Spindellager in °C. Wir lesen die Datei wie
gewohnt mit `index_col=0` ein, damit der Zeitpunkt der Messung zum Zeilenindex
wird. Zusätzlich setzen wir das optionale Argument `parse_dates=True`. Damit
wandelt Pandas die Einträge des Index von Text in Datum und Uhrzeit um. Mit
`.info()` verschaffen wir uns einen Überblick.

```{code-cell} python
import pandas as pd

daten = # TODO: ???  (Datei spindel_temperatur.csv einlesen, Zeitpunkt der Messung als Zeilenindex, Zeitstempel in Datum und Uhrzeit umwandeln)
daten.info()
```

Statt eines gewöhnlichen Index zeigt `.info()` einen `DatetimeIndex` an, also
einen Index aus Datum und Uhrzeit. Er reicht vom 2. Februar 2026 um 0 Uhr bis
zum 29. März 2026 um 23 Uhr. Die 1344 Messwerte entsprechen genau 8 Wochen mit
je $7 \cdot 24 = 168$ Stunden. Es fehlt also keine Stunde.

Messwerte, die in zeitlicher Reihenfolge und meist in festen Zeitabständen
aufgenommen werden, nennen wir eine **Zeitreihe**. Zu jedem Messwert gehört ein
Zeitstempel, also Datum und Uhrzeit der Messung. Anders als bei den Autos oder
den Druckaufträgen dürfen wir die Zeilen einer Zeitreihe nicht beliebig
vertauschen, denn die Reihenfolge enthält Information. Wir stellen Zeitreihen
deshalb als Liniendiagramm dar. Geben wir bei `px.line()` nur die Spalte für
die y-Achse an, verwendet Plotly den Index als x-Achse.

```{code-cell} python
import plotly.express as px

fig = px.line(daten, y='Lagertemperatur (C)',
              title='Lagertemperatur der Spindel')
fig.show()
```

Die Temperatur schwankt ständig zwischen etwa 18 °C und über 40 °C. Steigt sie
über die 8 Wochen hinweg an? Das ist im Diagramm schwer zu erkennen, weil die
großen Schwankungen einen langsamen Anstieg überdecken. Die langfristige
Entwicklung einer Zeitreihe nennen wir **Trend**.

Um den Trend sichtbar zu machen, glätten wir die Zeitreihe. Dazu berechnen wir
einen **gleitenden Mittelwert**. Wir legen ein Fenster mit fester Länge über
die Zeitreihe, berechnen den Mittelwert der Werte im Fenster und schieben das
Fenster dann Schritt für Schritt weiter. In Pandas bildet die Methode
`.rolling(168)` Fenster aus jeweils 168 aufeinanderfolgenden Werten.
Anschließend berechnet `.mean()` für jedes Fenster den Mittelwert. Er steht
jeweils beim letzten Zeitpunkt des Fensters.

Die Fensterlänge 168 Stunden haben wir bewusst gewählt. Ein Fenster von genau
einer Woche enthält jede Uhrzeit und jeden Wochentag gleich oft. Die
Schwankungen zwischen Tag und Nacht und zwischen Werktag und Wochenende
gleichen sich darin aus, und übrig bleibt im Wesentlichen der Trend. Dabei
zählt `.rolling()` Zeilen, nicht Stunden. 168 Zeilen entsprechen nur deshalb
genau einer Woche, weil in unserer Zeitreihe keine Stunde fehlt.

```{code-cell} python
daten['Wochenmittel (C)'] = # TODO: ???  (gleitender Mittelwert der Lagertemperatur über eine Woche)

fig = px.line(daten, y=['Lagertemperatur (C)', 'Wochenmittel (C)'],
              title='Lagertemperatur und gleitender Mittelwert über eine Woche',
              labels={'variable': 'Merkmal', 'value': 'Temperatur (C)'})
fig.show()
```

Für die ersten 167 Stunden fehlt der gleitende Mittelwert (`NaN`), weil das
Fenster dort noch nicht voll ist. Danach steigt das Wochenmittel von etwa 26 °C
auf etwa 30 °C. Die Spindel ist also im Mittel um rund 4 K wärmer geworden. Ein
solcher Trend kann verschiedene Ursachen haben, zum Beispiel eine wärmere Halle,
mehr Aufträge oder mehr Reibung durch Verschleiß im Lager. Der gleitende
Mittelwert zeigt uns, dass sich etwas verändert, aber nicht warum.

## Saisonalität

Wir schauen uns die erste Woche genauer an. Bei einem Zeitindex dürfen wir die
Grenzen für `.loc[]` als Text im Format Jahr-Monat-Tag angeben. Die Obergrenze
`'2026-02-08'` gehört dabei mit allen 24 Stunden dazu.

```{code-cell} python
erste_woche = # TODO: ???  (Zeilen vom 2. bis zum 8. Februar 2026 auswählen)

fig = px.line(erste_woche, y='Lagertemperatur (C)',
              title='Lagertemperatur in der ersten Woche')
fig.show()
```

Von Montag bis Freitag steigt die Temperatur jeden Morgen kurz nach 6 Uhr von
etwa 18 °C auf 34 °C bis 37 °C. Nach 22 Uhr fällt sie wieder ab. Die
Fräsmaschine läuft im Zweischichtbetrieb von 6 bis 22 Uhr, und durch die
Reibung erwärmt sich das Lager. Am Samstag und Sonntag steht die Maschine
still, und das Lager bleibt etwa auf Hallentemperatur.

Ein Muster, das sich in festen Zeitabständen wiederholt, nennen wir
**Saisonalität**. Den Zeitabstand, nach dem sich das Muster wiederholt, nennen
wir **Periode**. Der Begriff kommt von den Jahreszeiten (Saisons), meint aber
jede feste Periode. Bei der Spindel gibt es zwei Muster: einen Tagesgang mit
der Periode 24 Stunden und einen Wochengang mit der Periode 168 Stunden. Im
Maschinenbau entstehen solche Muster oft durch Schichtpläne, Wochenenden,
Betriebsferien oder die Jahreszeiten.

Wie sieht ein typischer Tag aus? Dazu berechnen wir für jede Uhrzeit den
Mittelwert über alle 56 Tage. Ein Zeitindex kennt die Bestandteile seiner
Zeitstempel. `daten.index.hour` liefert die Stunde von 0 bis 23 und
`daten.index.dayofweek` den Wochentag als Zahl, wobei 0 für Montag und 6 für
Sonntag steht. Wir speichern beides als neue Spalten. Dann gruppieren wir mit
`.groupby()` nach der Stunde und berechnen den Mittelwert der Temperatur.

```{code-cell} python
daten['Stunde'] = # TODO: ???  (Stunde von 0 bis 23 aus den Zeitstempeln)
daten['Wochentag'] = daten.index.dayofweek

daten_nach_stunde = daten.groupby('Stunde')
tagesprofil = daten_nach_stunde['Lagertemperatur (C)'].mean()

fig = px.line(tagesprofil, title='Mittlere Lagertemperatur je Uhrzeit',
              labels={'variable': 'Merkmal', 'value': 'Temperatur (C)'})
fig.show()
```

Zwischen 2 und 6 Uhr liegt die mittlere Temperatur bei etwa 19 °C bis 20 °C.
Ab 7 Uhr steigt sie an und erreicht ab etwa 11 Uhr rund 32 °C bis 33 °C. Nach
22 Uhr fällt sie wieder. Das Lager braucht einige Stunden, bis es nach dem
Schichtbeginn warm ist. Tagsüber liegt das Tagesprofil niedriger als die
Werktage im Diagramm der ersten Woche. In den Mittelwert gehen nämlich auch die
Wochenenden ein, an denen das Lager kalt bleibt. Den Wochengang sehen wir, wenn
wir nach dem Wochentag gruppieren.

```{code-cell} python
daten_nach_wochentag = daten.groupby('Wochentag')
wochenprofil = daten_nach_wochentag['Lagertemperatur (C)'].mean()
print(wochenprofil)
```

Von Montag bis Freitag liegt die mittlere Temperatur bei etwa 31 °C, am
Wochenende bei etwa 20 °C bis 21 °C. Der Samstag ist etwas wärmer als der
Sonntag. Am Samstag kühlt das Lager nach der Spätschicht vom Freitag noch ab,
und am 14. März gab es eine Sonderschicht.

Wir können uns eine Zeitreihe aus drei Teilen zusammengesetzt vorstellen: dem
Trend, der Saisonalität und einem Rest aus unregelmäßigen Schwankungen. Zum
Rest gehören bei der Spindel das Messrauschen und Abweichungen vom Schichtplan.
Am Freitag, 20. Februar, ist zum Beispiel die Spätschicht ausgefallen.

## Autokorrelation

Die Temperatur des Lagers ändert sich nur langsam. Kennen wir die Temperatur
jetzt, wissen wir schon recht genau, wie warm das Lager in einer Stunde sein
wird. Messwerte, die zeitlich nah beieinander liegen, hängen also zusammen. Wie
stark ein linearer Zusammenhang ist, messen wir mit dem
Korrelationskoeffizienten. Dazu brauchen wir zu jedem Messwert den Messwert
der Stunde davor. Die Methode `.shift(1)` verschiebt alle Werte einer Spalte um
eine Zeile nach unten. Für die erste Stunde gibt es keinen Vorgänger, dort
steht `NaN`.

```{code-cell} python
daten['Temperatur vor 1 h (C)'] = # TODO: ???  (Lagertemperatur der Stunde davor)
daten.head()
```

Jetzt stehen in jeder Zeile zwei Temperaturen: die aktuelle und die der Stunde
davor. Wir stellen sie in einem Streudiagramm gegenüber und berechnen den
Korrelationskoeffizienten mit `.corr()`.

```{code-cell} python
fig = px.scatter(daten, x='Temperatur vor 1 h (C)', y='Lagertemperatur (C)',
                 title='Lagertemperatur und Temperatur eine Stunde vorher')
fig.show()

daten[['Lagertemperatur (C)', 'Temperatur vor 1 h (C)']].corr()
```

Die Punkte liegen nahe an einer Geraden, und der Korrelationskoeffizient
beträgt rund 0.96. Die Temperatur hängt also stark mit der Temperatur eine Stunde
vorher zusammen. Die Korrelation einer Zeitreihe mit einer verschobenen Kopie
von sich selbst nennen wir **Autokorrelation**. Die Vorsilbe "auto" kommt aus
dem Griechischen und bedeutet "selbst". Um wie viele Zeitschritte wir
verschieben, gibt die Verschiebung an, auf Englisch Lag.

Pandas berechnet die Autokorrelation auch direkt mit der Methode
`.autocorr()`. Die Verschiebung übergeben wir mit dem Argument `lag`. So müssen
wir nicht für jede Verschiebung eine neue Spalte anlegen.

```{code-cell} python
temperatur = daten['Lagertemperatur (C)']

print(f'Autokorrelation bei Verschiebung um 1 h: {temperatur.autocorr(lag=1):.2f}')
print(f'Autokorrelation bei Verschiebung um 12 h: {temperatur.autocorr(lag=12):.2f}')
print(f'Autokorrelation bei Verschiebung um 24 h: {temperatur.autocorr(lag=24):.2f}')
print(f'Autokorrelation bei Verschiebung um 168 h: {temperatur.autocorr(lag=168):.2f}')
```

Bei einer Verschiebung um 1 Stunde erhalten wir wieder 0.96. Nach 12 Stunden
liegt die Autokorrelation nahe null. Ein warmes Lager ist zwölf Stunden
später manchmal noch warm und manchmal schon kalt. Nach 24 Stunden ist die
Autokorrelation mit 0.61 wieder deutlich positiv. Der Tagesrhythmus ist aber
nicht perfekt, denn auf jeden Freitag folgt ein Samstag ohne Betrieb und auf
jeden Sonntag ein Montag mit Betrieb. Fast so hoch wie nach einer Stunde ist
die Autokorrelation nach 168 Stunden mit 0.90. Eine Woche später läuft die
Maschine zur selben Uhrzeit fast immer im gleichen Zustand.

Statt einzelne Verschiebungen auszuprobieren, berechnen wir die Autokorrelation
mit einer for-Schleife für alle Verschiebungen von 1 bis 336 Stunden, also bis
zu zwei Wochen. Das Ergebnis stellen wir in einem Diagramm dar. Ein Diagramm,
das die Autokorrelation in Abhängigkeit von der Verschiebung zeigt, heißt
**Korrelogramm**.

```{code-cell} python
verschiebungen = []
autokorrelationen = []
for verschiebung in range(1, 337):
    verschiebungen.append(verschiebung)
    autokorrelationen.append(temperatur.autocorr(lag=verschiebung))

fig = px.line(x=verschiebungen, y=autokorrelationen,
              title='Korrelogramm der Lagertemperatur',
              labels={'x': 'Verschiebung (h)', 'y': 'Autokorrelation'})
fig.show()
```

Im Korrelogramm gibt es alle 24 Stunden eine kleinere Spitze. Nach 168 und 336
Stunden, also nach einer und nach zwei Wochen, kommen große Spitzen mit fast
0.9. Die Spitzen verraten die Perioden der Saisonalität. Mit einem Korrelogramm
finden wir die Periode also auch dann, wenn wir den Schichtplan nicht kennen.

Die Autokorrelation hat zwei Folgen für das maschinelle Lernen. Erstens sind
vergangene Messwerte gute Merkmale für eine Prognose. Wollen wir die Temperatur
in der nächsten Stunde vorhersagen, helfen uns die aktuelle Temperatur und die
Temperatur zur selben Uhrzeit eine Woche vorher. Zweitens dürfen wir eine
Zeitreihe nicht zufällig in Trainings- und Testdaten aufteilen. Sonst liegen
zu fast jeder Stunde in den Testdaten die Stunde davor und die Stunde danach in
den Trainingsdaten. Das Modell kennt dann schon Messwerte aus der Zukunft. Die
Prognosequalität auf den
Testdaten wirkt dadurch besser, als sie bei einer echten Prognose für die
nächste Woche wäre. Bei Zeitreihen verwenden wir deshalb die früheren
Messwerte als Trainingsdaten und die spätesten Messwerte als Testdaten.

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir Zeitreihen kennengelernt. Mit `parse_dates=True`
lesen wir die Zeitstempel als Datum und Uhrzeit ein und stellen die Zeitreihe
als Liniendiagramm dar. Einen Trend machen wir mit einem gleitenden Mittelwert
sichtbar. Ist das Fenster genau eine Periode lang, gleicht sich die
Saisonalität darin aus. Die Saisonalität beschreiben wir mit Mittelwerten je
Stunde oder Wochentag. Die Autokorrelation zeigt, wie stark eine Zeitreihe mit
ihrer eigenen Vergangenheit zusammenhängt. Die Spitzen im Korrelogramm
verraten die Perioden. Für das maschinelle Lernen bedeutet das: Vergangene
Werte sind gute Merkmale, und Trainings- und Testdaten teilen wir nach der Zeit
auf.

Im nächsten Kapitel berechnen wir aus Zeitfenstern Merkmale, mit denen wir
ML-Modelle trainieren können. Dazu betrachten wir die Schwingungen von
Spindeln desselben Typs.

## Mini-Übungen

### Mini-Übung 1

Eine 3D-Druckerei betreibt eine Druckfarm mit vielen Druckern. Die Datei
`3ddruck_stromverbrauch.csv` enthält den Stromverbrauch der Druckfarm in kWh
für jeden Tag eines halben Jahres.

1. Lesen Sie die Datei so ein, dass das Datum als Zeitstempel im Index steht.
   Wählen Sie für die Daten einen anderen Namen als im Fließtext, damit Sie die
   Beispieldaten nicht überschreiben. Wie viele Tage umfasst die Zeitreihe, und
   an welchen Tagen beginnt und endet sie?
2. Stellen Sie den Stromverbrauch als Liniendiagramm dar.
3. Machen Sie den Trend mit einem gleitenden Mittelwert sichtbar. Welche
   Fensterlänge ist bei Tageswerten sinnvoll? Um wie viel kWh steigt der
   gleitende Mittelwert vom ersten bis zum letzten Wert?

```{code-cell} python
# Code-Zelle
```

### Mini-Übung 2

Setzen Sie die vorherige Mini-Übung fort.

1. Stellen Sie den Stromverbrauch der ersten vier Wochen dar. Welches Muster
   wiederholt sich, und wie lang ist seine Periode?
2. Berechnen Sie den mittleren Stromverbrauch für jeden Wochentag. An welchem
   Tag ist er am niedrigsten? Um wie viel Prozent liegt der Verbrauch am Samstag
   und am Sonntag ungefähr unter dem eines Werktags?
3. Lässt sich mit diesen Daten auch ein Tagesgang des Stromverbrauchs
   untersuchen? Begründen Sie.

```{code-cell} python
# Code-Zelle
```

### Mini-Übung 3

Setzen Sie die vorherige Mini-Übung fort.

1. Berechnen Sie die Autokorrelation des Stromverbrauchs bei einer Verschiebung
   um 1, 3 und 7 Tage.
2. Erstellen Sie ein Korrelogramm für Verschiebungen von 1 bis 28 Tagen. Bei
   welchen Verschiebungen liegen die Spitzen, und was bedeuten sie?
3. Die Druckerei möchte den Stromverbrauch für den kommenden Montag schätzen.
   Welcher bisherige Wert ist dafür der bessere Anhaltspunkt: der Verbrauch am
   Sonntag davor oder der Verbrauch am Montag der Vorwoche? Begründen Sie mit
   der Autokorrelation.

```{code-cell} python
# Code-Zelle
```
