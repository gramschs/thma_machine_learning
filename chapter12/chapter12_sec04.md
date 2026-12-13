---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: ../notebooks/chapter12/chapter12_sec04.ipynb
    title: chapter12_sec04.ipynb
  - file: freibadpumpe_verlauf.csv
    title: freibadpumpe_verlauf.csv
  - file: freibadpumpe_schwingung.csv
    title: freibadpumpe_schwingung.csv
  - file: chapter12_sec04.md
    title: chapter12_sec04.md
---

# 12.4 Übungen

Diese Aufgaben sind für das Selbststudium zuhause gedacht und wiederholen den
Stoff der Kapitel 12.1 bis 12.3. Rechnen Sie mit etwa 45 Minuten
Bearbeitungszeit. Diesmal gibt es nur ein kleines Projekt, denn danach beginnt
die Projektarbeit. Sie überwachen eine Pumpe, suchen die Ursache für ihr
auffälliges Verhalten und geben am Ende eine Empfehlung ab.

Bei jedem Teil finden Sie einen Kontrollwert. Damit können Sie prüfen, ob Ihr
Zwischenergebnis stimmt, bevor Sie weiterarbeiten.

Beide Datensätze stehen über das Download-Symbol rechts oben zur Verfügung.
Speichern Sie sie in denselben Ordner wie dieses Jupyter Notebook. Die Daten
sind simuliert.

* `freibadpumpe_verlauf.csv`: tägliche Messwerte einer Pumpe vom 1. Mai bis zum
  31. Juli 2026
* `freibadpumpe_schwingung.csv`: zwei Schwingungsmessungen an derselben Pumpe

## Projekt 12.1: Hält die Pumpe bis zum Saisonende?

In einem Freibad fördert eine Pumpe das Beckenwasser Tag und Nacht durch die
Filter. Fällt sie aus, muss das Freibad schließen. Vor der Saison wurde die
Pumpe gewartet. Seit dem Saisonstart am 1. Mai werden jeden Tag um 14 Uhr drei
Werte gespeichert:

* die Lufttemperatur in °C,
* der Förderstrom in m³/h, also wie viel Wasser die Pumpe pro Stunde fördert,
  und
* die Temperatur am Lager der Pumpe in °C.

Die Spalte `Tag` zählt die Tage seit dem Saisonstart, der 1. Mai ist Tag 0.
Heute ist Freitag, der 31. Juli. Die Saison dauert noch bis zum 13. September.

```{admonition} Teil 1: Daten kennenlernen
:class: tip
Lesen Sie die Datei `freibadpumpe_verlauf.csv` so ein, dass das Datum als
Zeitstempel im Index steht.

1. Stellen Sie die Lagertemperatur und die Lufttemperatur gemeinsam in einem
   Liniendiagramm dar. Was fällt Ihnen auf?
2. Berechnen Sie den mittleren Förderstrom für jeden Wochentag. An welchen
   Tagen ist er am höchsten? Nennen Sie einen möglichen Grund.
3. Die Betriebsleitung schlägt vor, Alarm auszulösen, sobald die
   Lagertemperatur über 55 °C steigt. An welchen Tagen im Juni hätte es dann
   einen Alarm gegeben? Was halten Sie von dem Vorschlag?

Zur Kontrolle: Die Zeitreihe umfasst 92 Tage.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 1
:class: tip
:class: dropdown
```python
import pandas as pd
import plotly.express as px

pumpe = pd.read_csv('freibadpumpe_verlauf.csv', index_col=0, parse_dates=True)
pumpe.info()

fig = px.line(pumpe, y=['Lagertemperatur (C)', 'Lufttemperatur (C)'],
              title='Lagertemperatur und Lufttemperatur',
              labels={'variable': 'Merkmal', 'value': 'Temperatur (C)'})
fig.show()
```
1. Die Lagertemperatur folgt der Lufttemperatur. An warmen Tagen ist auch das
   Lager wärmer. Besonders deutlich ist das in der zweiten Junihälfte, als die
   Lufttemperatur auf bis zu 36 °C steigt. In dieser Hitzewelle wird das Lager
   bis zu 65.2 °C warm.

```python
pumpe['Wochentag'] = pumpe.index.dayofweek

pumpe_nach_wochentag = pumpe.groupby('Wochentag')
wochenprofil = pumpe_nach_wochentag['Foerderstrom (m3/h)'].mean()
print(wochenprofil.round(1))
```
Ausgabe:
```
Wochentag
0    359.3
1    361.8
2    350.9
3    360.7
4    365.8
5    404.8
6    399.8
Name: Foerderstrom (m3/h), dtype: float64
```
2. Am Samstag und am Sonntag ist der Förderstrom mit rund 400 m³/h am höchsten.
   An den Werktagen sind es etwa 350 m³/h bis 366 m³/h. Am Wochenende kommen
   vermutlich mehr Badegäste, und das Wasser muss stärker gefiltert werden.

```python
juni = pumpe.loc['2026-06-01':'2026-06-30']
juni_ueber_55 = juni[juni['Lagertemperatur (C)'] > 55]
print(juni_ueber_55[['Lufttemperatur (C)', 'Lagertemperatur (C)']])
```
Ausgabe:
```
            Lufttemperatur (C)  Lagertemperatur (C)
Datum                                              
2026-06-19                35.8                 64.7
2026-06-20                33.8                 64.0
2026-06-21                33.6                 63.8
2026-06-22                34.2                 61.8
2026-06-23                36.0                 65.2
2026-06-24                32.1                 59.6
2026-06-25                33.3                 60.4
2026-06-26                32.6                 61.8
2026-06-27                33.4                 60.8
2026-06-28                35.2                 64.9
```
3. Im Juni hätte es vom 19. bis zum 28. Juni an jedem Tag einen Alarm gegeben,
   also genau in der Hitzewelle. Danach geht die Lagertemperatur wieder zurück.
   Das spricht für Fehlalarme. Eine feste Grenze von 55 °C ist ungeeignet, weil
   die Lagertemperatur auch vom Wetter abhängt.
````

```{admonition} Teil 2: Anomalie erkennen
:class: tip
Direkt nach der Wartung war die Pumpe in Ordnung. Verwenden Sie den Mai als
Referenzzeitraum. Trainieren Sie nur mit den Tagen im Mai ein lineares Modell,
das die Lagertemperatur aus der Lufttemperatur und dem Förderstrom
prognostiziert.

Berechnen Sie für alle 92 Tage das Residuum, also die Differenz zwischen
gemessener und prognostizierter Lagertemperatur. Bestimmen Sie aus den
Residuen im Mai die Warngrenze: den Mittelwert plus dreimal die
Standardabweichung. Berechnen Sie außerdem den gleitenden Mittelwert der
Residuen über eine Woche. Stellen Sie die Residuen, den gleitenden Mittelwert
und die Warngrenze in einem Diagramm dar.

1. Wann überschreitet der gleitende Mittelwert die Warngrenze zum ersten Mal?
   Hätte auch die Hitzewelle im Juni einen Alarm ausgelöst?
2. Vom 27. bis zum 29. Juli war es kühl. Schauen Sie sich für diese drei Tage
   die Lagertemperatur und das Residuum an. Hätte der Vorschlag der
   Betriebsleitung aus Teil 1 an diesen Tagen Alarm ausgelöst? Was zeigen die
   Residuen?

Zur Kontrolle: Die Warngrenze für die Residuen liegt bei 1.30 K.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 2
:class: tip
:class: dropdown
```python
from sklearn.linear_model import LinearRegression

mai = pumpe.loc['2026-05-01':'2026-05-31']
X_mai = mai[['Lufttemperatur (C)', 'Foerderstrom (m3/h)']]
y_mai = mai['Lagertemperatur (C)']

modell = LinearRegression()
modell.fit(X_mai, y_mai)

X = pumpe[['Lufttemperatur (C)', 'Foerderstrom (m3/h)']]
pumpe['Prognose (C)'] = modell.predict(X)
pumpe['Residuum (K)'] = pumpe['Lagertemperatur (C)'] - pumpe['Prognose (C)']

# pumpe hat neue Spalten, deshalb den Mai noch einmal auswählen
mai = pumpe.loc['2026-05-01':'2026-05-31']
warngrenze = mai['Residuum (K)'].mean() + 3 * mai['Residuum (K)'].std()
print(f'Warngrenze: {warngrenze:.2f} K')

pumpe['Wochenmittel (K)'] = pumpe['Residuum (K)'].rolling(7).mean()

fig = px.line(pumpe, y=['Residuum (K)', 'Wochenmittel (K)'],
              title='Residuen der Lagertemperatur und Warngrenze',
              labels={'variable': 'Merkmal', 'value': 'Residuum (K)'})
fig.add_hline(y=warngrenze)
fig.show()

alarme = pumpe[pumpe['Wochenmittel (K)'] > warngrenze]
print(alarme[['Residuum (K)', 'Wochenmittel (K)']].head(3).round(2))
```
Ausgabe:
```
Warngrenze: 1.30 K
            Residuum (K)  Wochenmittel (K)
Datum                                     
2026-07-18          1.66              1.32
2026-07-19          1.77              1.36
2026-07-20          2.12              1.66
```
1. Am 18. Juli überschreitet der gleitende Mittelwert die Warngrenze zum ersten
   Mal und bleibt danach darüber. In der Hitzewelle im Juni schwanken die
   Residuen dagegen um null. Das Lager war so warm, wie es bei dieser
   Lufttemperatur und diesem Förderstrom sein sollte. Die Hitzewelle hätte also
   keinen Alarm ausgelöst.

```python
kuehle_tage = pumpe.loc['2026-07-27':'2026-07-29']
print(kuehle_tage[['Lufttemperatur (C)', 'Lagertemperatur (C)', 'Residuum (K)']].round(2))
```
Ausgabe:
```
            Lufttemperatur (C)  Lagertemperatur (C)  Residuum (K)
Datum                                                            
2026-07-27                20.6                 51.3          3.27
2026-07-28                19.5                 51.1          3.79
2026-07-29                22.5                 53.8          3.65
```
2. Nein. Die Lagertemperatur liegt an allen drei Tagen unter 55 °C und wirkt
   unauffällig. Das Lager ist aber mehr als 3 K wärmer, als es an so kühlen
   Tagen sein sollte. Die feste Grenze von 55 °C führt also nicht nur zu
   Fehlalarmen, sie übersieht auch eine echte Auffälligkeit.
````

```{admonition} Teil 3: Ursache finden
:class: tip
Nach dem Alarm misst ein Technikteam die Schwingungen der Pumpe. Eine Messung
vom Saisonstart liegt zum Vergleich vor. Die Datei
`freibadpumpe_schwingung.csv` enthält beide Messungen: Messung 1 vom
Saisonstart und Messung 2 nach dem Alarm. Jede Messung besteht aus 400
Messwerten, die mit einer Abtastrate von 4000 Hz aufgenommen wurden.

Während der Messungen dreht sich die Pumpe mit 3000 Umdrehungen pro Minute. Ihr
Laufrad hat 6 Schaufeln. Jede Schaufel stößt beim Vorbeilaufen das Wasser an.
Die Überrollfrequenz des Lagers beträgt laut Datenblatt 180 Hz.

1. Berechnen Sie für beide Messungen den Effektivwert, den Spitzenwert und den
   Scheitelfaktor. Wie haben sich die Kennwerte verändert?
2. Berechnen Sie das Amplitudenspektrum von Messung 1 und stellen Sie es dar.
   Bei welchen beiden Frequenzen liegen die Spitzen, und woher kommen sie?
3. Stellen Sie auch das Amplitudenspektrum von Messung 2 dar. Hat die Pumpe
   eine Unwucht oder einen Lagerschaden? Begründen Sie mit dem Spektrum.

Zur Kontrolle: Der Scheitelfaktor von Messung 1 beträgt 2.89.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 3
:class: tip
:class: dropdown
```python
schwingung = pd.read_csv('freibadpumpe_schwingung.csv')
schwingung['Betrag (m/s2)'] = schwingung['Beschleunigung (m/s2)'].abs()
schwingung_nach_messung = schwingung.groupby('Messung')

effektivwert = schwingung_nach_messung['Beschleunigung (m/s2)'].std()
spitzenwert = schwingung_nach_messung['Betrag (m/s2)'].max()
scheitelfaktor = spitzenwert / effektivwert
print(effektivwert.round(2))
print(spitzenwert.round(2))
print(scheitelfaktor.round(2))
```
Ausgabe:
```
Messung
1    0.56
2    0.82
Name: Beschleunigung (m/s2), dtype: float64
Messung
1    1.62
2    4.16
Name: Betrag (m/s2), dtype: float64
Messung
1    2.89
2    5.10
dtype: float64
```
1. Alle drei Kennwerte sind gestiegen. Der Effektivwert ist knapp 1.5-mal so
   groß wie am Saisonstart, der Spitzenwert sogar rund 2.6-mal so groß. Deshalb
   ist der Scheitelfaktor von 2.89 auf 5.10 gestiegen. Das deutet auf Stöße
   hin.

```python
import numpy as np

frequenzen = np.fft.rfftfreq(400, d=1/4000)

messung_1 = schwingung[schwingung['Messung'] == 1]
amplituden_1 = np.abs(np.fft.rfft(messung_1['Beschleunigung (m/s2)'])) * 2 / 400

fig = px.line(x=frequenzen, y=amplituden_1,
              title='Amplitudenspektrum von Messung 1 (Saisonstart)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```
2. Die Spitzen liegen bei 50 Hz mit 0.36 m/s² und bei 300 Hz mit 0.51 m/s². Die
   Drehfrequenz der Pumpe beträgt $3000 / 60 = 50$ Hz. Die Spitze bei 50 Hz ist
   die Restunwucht. Bei jeder Umdrehung laufen 6 Schaufeln vorbei, deshalb
   gehört die Spitze bei $6 \cdot 50 = 300$ Hz zum Laufrad. Beide Spitzen sind
   bei einer intakten Pumpe normal.

```python
messung_2 = schwingung[schwingung['Messung'] == 2]
amplituden_2 = np.abs(np.fft.rfft(messung_2['Beschleunigung (m/s2)'])) * 2 / 400

fig = px.line(x=frequenzen, y=amplituden_2,
              title='Amplitudenspektrum von Messung 2 (nach dem Alarm)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```
3. Das Spektrum spricht für einen Lagerschaden. Es gibt neue Spitzen bei
   180 Hz, 360 Hz, 540 Hz, 720 Hz und weiteren Vielfachen von 180 Hz. Das ist
   die Überrollfrequenz des Lagers. Eine Unwucht würde sich durch eine höhere
   Spitze bei der Drehfrequenz 50 Hz zeigen. Diese Spitze ist mit 0.38 m/s² aber
   fast so hoch wie am Saisonstart.
````

```{admonition} Teil 4: Restnutzungsdauer und Empfehlung
:class: tip
Der Hersteller der Pumpe schreibt vor, das Lager spätestens dann zu tauschen,
wenn es 8 K wärmer ist als bei einer intakten Pumpe, wenn also das Residuum 8 K
erreicht. Ein Ersatzlager wird eine Woche nach der Bestellung geliefert. Für den
Tausch muss das Freibad einen Tag schließen.

1. Legen Sie eine Trendgerade durch die Residuen seit dem Alarm aus Teil 2 bis
   heute. Verwenden Sie `Tag` als einziges Merkmal. Wie groß ist die
   Restnutzungsdauer, und an welchem Datum erreicht die Trendgerade den
   Grenzwert?
2. Hält das Lager bis zum Saisonende am 13. September durch? Ist Ihre Schätzung
   vermutlich eher zu optimistisch oder eher zu pessimistisch?
3. Wann soll das Lager getauscht werden? Schreiben Sie der Betriebsleitung eine
   Empfehlung in drei bis vier Sätzen. Erklären Sie darin auch, was mit der
   Pumpe nicht stimmt. Verwenden Sie nur Begriffe, die auch ohne diese
   Vorlesung verständlich sind.

Zur Kontrolle: Die Steigung der Trendgeraden beträgt 0.19 K pro Tag.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung Teil 4
:class: tip
:class: dropdown
```python
grenzwert = 8
seit_alarm = pumpe.loc['2026-07-18':'2026-07-31']

modell_trend = LinearRegression()
modell_trend.fit(seit_alarm[['Tag']], seit_alarm['Residuum (K)'])
print(f'Steigung: {modell_trend.coef_[0]:.2f} K pro Tag')

tag_grenzwert = (grenzwert - modell_trend.intercept_) / modell_trend.coef_[0]
tag_heute = seit_alarm['Tag'].max()
print(f'Heute ist Tag {tag_heute}.')
print(f'Grenzwert erreicht an Tag {tag_grenzwert:.0f}.')
print(f'Restnutzungsdauer: {tag_grenzwert - tag_heute:.0f} Tage')
```
Ausgabe:
```
Steigung: 0.19 K pro Tag
Heute ist Tag 91.
Grenzwert erreicht an Tag 111.
Restnutzungsdauer: 20 Tage
```
1. Die Restnutzungsdauer beträgt etwa 20 Tage. Vom 31. Juli aus gerechnet
   erreicht die Trendgerade den Grenzwert am 20. August.
2. Nein. Bis zum Saisonende sind es noch 44 Tage, also mehr als doppelt so
   viele. Die Schätzung ist vermutlich sogar zu optimistisch. Lagerschäden
   wachsen meist immer schneller, die Trendgerade steigt dagegen gleichmäßig an.
   Außerdem beruht sie nur auf 14 Messwerten.
3. Wird das Ersatzlager heute bestellt, ist es am 7. August da. Spätestens am
   20. August muss es eingebaut sein, besser einige Tage früher. An Werktagen
   kommen vermutlich weniger Badegäste als am Wochenende. Ein kühler Werktag in
   der Woche vom 10. bis zum 14. August ist deshalb ein guter Zeitpunkt. Eine
   mögliche Empfehlung:

   "Das Lager der Pumpe ist beschädigt und wird von Tag zu Tag wärmer. Bis zum
   Saisonende hält es voraussichtlich nicht durch. Wir empfehlen, das
   Ersatzlager sofort zu bestellen und es in der Woche vom 10. bis zum
   14. August einzubauen, am besten an einem kühlen Tag mit wenigen Gästen. So
   schließt das Freibad nur einen Tag, statt mitten in der Saison ungeplant
   auszufallen."

   Auch ein anderer Termin ist richtig, wenn er nach der Lieferung und mit
   Sicherheitsabstand vor dem 20. August liegt. Bis zum Tausch verfolgen wir die
   Residuen weiter und schätzen die Restnutzungsdauer regelmäßig neu.
````
