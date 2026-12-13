---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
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

### Teil 1: Daten kennenlernen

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

```{code-cell} python
# Code-Zelle
```

### Teil 2: Anomalie erkennen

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

```{code-cell} python
# Code-Zelle
```

### Teil 3: Ursache finden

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

```{code-cell} python
# Code-Zelle
```

### Teil 4: Restnutzungsdauer und Empfehlung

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

```{code-cell} python
# Code-Zelle
```
