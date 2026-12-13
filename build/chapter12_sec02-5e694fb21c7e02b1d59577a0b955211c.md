---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: ../notebooks/chapter12/chapter12_sec02.ipynb
    title: chapter12_sec02.ipynb
  - file: spindel_schwingung.csv
    title: spindel_schwingung.csv
  - file: spindel_zustand.csv
    title: spindel_zustand.csv
  - file: 3ddruck_luefter_schwingung.csv
    title: 3ddruck_luefter_schwingung.csv
  - file: 3ddruck_luefter_zustand.csv
    title: 3ddruck_luefter_zustand.csv
  - file: chapter12_sec02.md
    title: chapter12_sec02.md
---

# 12.2 Merkmalsextraktion aus Zeitreihen

Bisher haben wir die Temperatur der Spindel einmal pro Stunde betrachtet. Ein
Schaden am Lager zeigt sich aber oft zuerst in den Schwingungen, lange bevor das
Lager warm wird. Schwingungen messen wir tausende Male pro Sekunde. Mit so
vielen Rohwerten können unsere bisherigen ML-Modelle wenig anfangen. Heute
verdichten wir deshalb kurze Zeitfenster zu wenigen Merkmalen, zum Beispiel zum
Effektivwert oder zu Amplituden aus dem Spektrum, das wir mit der FFT
berechnen. Mit diesen Merkmalen trainieren wir einen Random Forest, der Unwucht
und Lagerschäden erkennt.

## Lernziele

```{admonition} Lernziele
:class: attention
* [ ] Sie wissen, was ein **Zeitfenster** ist, und können für jedes Zeitfenster
  den **Effektivwert**, den **Spitzenwert** und den **Scheitelfaktor**
  berechnen.
* [ ] Sie können mit der **FFT** das **Amplitudenspektrum** eines Signals
  berechnen und Spitzen im Spektrum einer Unwucht oder einem Lagerschaden
  zuordnen.
* [ ] Sie wissen, was **Merkmalsextraktion** ist, und können mit Merkmalen aus
  Zeitfenstern ein ML-Modell trainieren.
```

## Zeitfenster und Kennwerte

Der Hersteller der Spindel hat an 120 Spindeln desselben Typs die Schwingungen
gemessen. Dazu sitzt ein Beschleunigungssensor am Gehäuse der Spindel. Er
misst, wie stark das Gehäuse beim Schwingen beschleunigt wird. Gemessen wurde
immer bei 6000 Umdrehungen pro Minute. Die Datei `spindel_schwingung.csv`
enthält in der Spalte `Messung` die Nummer der Messung, in der Spalte
`Zeit (s)` die Zeit seit Beginn der Messung und in der Spalte
`Beschleunigung (m/s2)` den Messwert.

```{code-cell} python
import pandas as pd

daten = pd.read_csv('spindel_schwingung.csv')
daten.info()
daten.head()
```

Die Datei hat 60 000 Zeilen, also 500 Messwerte für jede der 120 Messungen. Von
Zeile zu Zeile wächst die Zeit um 0.0001 s. Der Sensor misst also 10 000-mal
pro Sekunde. Wie oft pro Sekunde ein Signal gemessen wird, nennen wir
**Abtastrate**. Wir geben sie in Hertz (Hz) an, hier also 10 000 Hz. Eine
Messung dauert damit $500 \cdot 0.0001\,\text{s} = 0.05\,\text{s}$. Einen
Ausschnitt fester Länge aus einem Signal nennen wir **Zeitfenster**. Beim
gleitenden Mittelwert haben wir das Fenster Schritt für Schritt
weitergeschoben, sodass sich die Fenster überlappt haben. Hier zeichnet das
Messsystem dagegen einzelne Zeitfenster auf, eines je Messung.

Nach der Messung wurde jede Spindel auf einer Auswuchtmaschine geprüft, zerlegt
und begutachtet. Die Datei `spindel_zustand.csv` enthält für jede Messung den
Zustand der Spindel: in Ordnung, Unwucht oder Lagerschaden. Wir lesen sie mit
der Nummer der Messung als Index ein.

```{code-cell} python
messungen = pd.read_csv('spindel_zustand.csv', index_col=0)
messungen['Zustand'].value_counts()
```

Zu jedem Zustand gibt es 40 Messungen. Wir schauen uns zuerst Messung 25 an,
eine Spindel in Ordnung. Mit einer Bedingung filtern wir ihre 500 Zeilen heraus
und stellen sie als Liniendiagramm dar.

```{code-cell} python
import plotly.express as px

fenster_ok = daten[daten['Messung'] == 25]

fig = px.line(fenster_ok, x='Zeit (s)', y='Beschleunigung (m/s2)',
              title='Messung 25: Spindel in Ordnung')
fig.show()
```

Die Beschleunigung schwankt unregelmäßig um null, zwischen etwa -2 m/s² und
2 m/s². Ein Muster ist nicht zu erkennen. Zum Vergleich stellen wir Messung 74
dar, eine Spindel mit Lagerschaden.

```{code-cell} python
fenster_lager = daten[daten['Messung'] == 74]

fig = px.line(fenster_lager, x='Zeit (s)', y='Beschleunigung (m/s2)',
              title='Messung 74: Spindel mit Lagerschaden')
fig.show()
```

Hier ragen in kurzen, regelmäßigen Abständen Spitzen bis über 4 m/s² heraus.
Die Kugeln des Lagers rollen ständig über die beschädigte Stelle am Außenring.
Jedes Mal entsteht ein kurzer Stoß, der das Gehäuse anregt.

Ein ML-Modell braucht für jede Messung eine Zeile mit wenigen Merkmalen. Wir
fassen deshalb jedes Zeitfenster mit Kennwerten zusammen. Der Mittelwert hilft
dabei nicht weiter, denn die Beschleunigung schwankt immer um null. Ein Maß für
die Stärke einer Schwingung ist der **Effektivwert**. Wir kennen ihn aus der
Elektrotechnik von Wechselspannungen. Für Messwerte, die um null schwanken,
stimmt der Effektivwert fast genau mit der Standardabweichung überein. Wir
berechnen ihn deshalb mit der Methode `.std()`. Der **Spitzenwert** ist der
größte Betrag der Messwerte im Zeitfenster. Den Betrag berechnet die Methode
`.abs()`. Der **Scheitelfaktor** ist der Spitzenwert geteilt durch den
Effektivwert. Er gibt an, wie weit die höchste Spitze über der typischen Stärke
der Schwingung liegt. Bei einer reinen Sinusschwingung
beträgt er etwa 1.4, bei zufälligem Rauschen in unseren Zeitfenstern etwa 3.
Stöße erhöhen den Spitzenwert viel stärker als den Effektivwert, deshalb
steigt der Scheitelfaktor.

Wir berechnen die Kennwerte für alle Messungen auf einmal. Dazu gruppieren wir
die Messwerte mit `.groupby()` nach der Nummer der Messung. Die Ergebnisse
speichern wir als neue Spalten in `messungen`. Pandas ordnet sie dabei über den
Index der richtigen Messung zu.

```{code-cell} python
daten['Betrag (m/s2)'] = daten['Beschleunigung (m/s2)'].abs()
daten_nach_messung = daten.groupby('Messung')

messungen['Effektivwert (m/s2)'] = daten_nach_messung['Beschleunigung (m/s2)'].std()
messungen['Spitzenwert (m/s2)'] = daten_nach_messung['Betrag (m/s2)'].max()
messungen['Scheitelfaktor'] = messungen['Spitzenwert (m/s2)'] / messungen['Effektivwert (m/s2)']

messungen.loc[[25, 23, 74]]
```

Der Lagerschaden erhöht den Scheitelfaktor von 2.97 bei der intakten Spindel
aus Messung 25 auf 4.94 bei Messung 74. Messung 23 stammt von einer Spindel mit
Unwucht. Ihre Kennwerte unterscheiden sich aber kaum von denen der intakten
Spindel. Aus jedem Zeitfenster mit 500 Messwerten sind drei Zahlen geworden.
Das Berechnen von Merkmalen aus Rohdaten nennen wir **Merkmalsextraktion**.

```{admonition} Mini-Übung
:class: tip
Die Drucker der 3D-Druckfarm haben einen Beschleunigungssensor am Druckkopf.
Damit hat die Druckerei den Lüfter vermessen, der den Druckkopf kühlt. Fällt
dieser Lüfter aus, wird das Filament schon oberhalb der Düse weich und der
Druck misslingt. Die Datei `3ddruck_luefter_schwingung.csv` enthält Messungen
an 90 Lüftern mit einer Abtastrate von 8000 Hz. Die Datei
`3ddruck_luefter_zustand.csv` enthält den Zustand jedes Lüfters, der nach der
Messung begutachtet wurde.

1. Lesen Sie beide Dateien ein. Wählen Sie dabei andere Namen als im
   Fließtext, damit Sie die Beispieldaten nicht überschreiben. Wie viele
   Messwerte enthält ein Zeitfenster, und wie lange dauert es?
2. Stellen Sie die Zeitfenster von Lüfter 61 (in Ordnung) und Lüfter 9
   (Lagerschaden) als Liniendiagramm dar. Worin unterscheiden sich die beiden
   Signale?
3. Berechnen Sie für jeden Lüfter den Effektivwert, den Spitzenwert und den
   Scheitelfaktor. Vergleichen Sie die Kennwerte von Lüfter 61, Lüfter 4
   (Unwucht) und Lüfter 9. Woran erkennen Sie den Lagerschaden? Erkennen Sie
   auch die Unwucht?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
luefter_daten = pd.read_csv('3ddruck_luefter_schwingung.csv')
luefter_daten.info()

luefter = pd.read_csv('3ddruck_luefter_zustand.csv', index_col=0)
print(luefter['Zustand'].value_counts())
```

Zu 1. Die Datei hat 36 000 Zeilen für 90 Lüfter, also 400 Messwerte je
Zeitfenster. Bei 8000 Messwerten pro Sekunde dauert ein Zeitfenster
$400 / 8000\,\text{s} = 0.05\,\text{s}$. Zu jedem Zustand gibt es 30 Lüfter.

```python
luefter_ok = luefter_daten[luefter_daten['Messung'] == 61]

fig = px.line(luefter_ok, x='Zeit (s)', y='Beschleunigung (m/s2)',
              title='Lüfter 61: in Ordnung')
fig.show()

luefter_lager = luefter_daten[luefter_daten['Messung'] == 9]

fig = px.line(luefter_lager, x='Zeit (s)', y='Beschleunigung (m/s2)',
              title='Lüfter 9: Lagerschaden')
fig.show()
```

Zu 2. Bei Lüfter 61 schwankt die Beschleunigung gleichmäßig zwischen etwa
-0.6 m/s² und 0.6 m/s². Bei Lüfter 9 ragen in regelmäßigen Abständen Spitzen
bis 2.5 m/s² heraus. Das sind die Stöße durch den Lagerschaden.

```python
luefter_daten['Betrag (m/s2)'] = luefter_daten['Beschleunigung (m/s2)'].abs()
luefter_nach_messung = luefter_daten.groupby('Messung')

luefter['Effektivwert (m/s2)'] = luefter_nach_messung['Beschleunigung (m/s2)'].std()
luefter['Spitzenwert (m/s2)'] = luefter_nach_messung['Betrag (m/s2)'].max()
luefter['Scheitelfaktor'] = luefter['Spitzenwert (m/s2)'] / luefter['Effektivwert (m/s2)']

luefter.loc[[61, 4, 9]]
```

Zu 3. Lüfter 9 hat mit 4.37 einen deutlich höheren Scheitelfaktor als
Lüfter 61 mit 2.43. Der Spitzenwert ist bei Lüfter 9 mit 2.54 m/s² sogar
viermal so groß. Die Unwucht erkennen wir dagegen nicht. Lüfter 4 schwingt mit
einem Effektivwert von 0.23 m/s² etwa so stark wie Lüfter 61 mit 0.25 m/s², und
auch Spitzenwert und Scheitelfaktor sind ähnlich.
````

## Frequenzanalyse mit der FFT

Warum zeigt sich die Unwucht aus Messung 23 nicht in den Kennwerten? Bei einer
Unwucht liegt der Schwerpunkt des drehenden Teils nicht genau auf der
Drehachse. Die Fliehkraft zieht das Gehäuse dann bei jeder Umdrehung einmal
ringsum. Daraus entsteht eine Sinusschwingung mit genau der Frequenz, mit der
sich die Spindel dreht. Diese Frequenz nennen wir **Drehfrequenz**. Bei 6000
Umdrehungen pro Minute sind das $6000 / 60 = 100$ Umdrehungen pro Sekunde,
also 100 Hz. Im Zeitsignal geht diese Sinusschwingung im Rauschen unter. Sie
erhöht zwar den Effektivwert etwas. Das Rauschen ist aber je nach Spindel
unterschiedlich stark und überdeckt diesen Unterschied. Wir brauchen eine
Darstellung, die zeigt, welche Frequenzen in einem Signal stecken.

Ein Vergleich aus der Musik hilft weiter. Ein Akkord auf dem Klavier klingt wie
ein einziger Klang, besteht aber aus mehreren Tönen. Ein geübtes Ohr hört die
einzelnen Töne heraus und auch, wie laut jeder Ton ist. Genauso können wir ein
Schwingungssignal in Sinusschwingungen mit verschiedenen Frequenzen zerlegen.
Das Rechenverfahren dafür heißt **FFT**, kurz für Fast Fourier Transform. Wie
die FFT im Inneren rechnet, brauchen wir nicht zu wissen. Die folgenden Zeilen
verwenden wir als Rezept. Die Funktion `np.fft.rfft()` zerlegt die Messwerte.
Mit `np.abs()`, mal 2 und geteilt durch die Anzahl der Messwerte erhalten wir
daraus die Amplitude jeder Frequenz. Die Funktion `np.fft.rfftfreq()` liefert
die zugehörigen Frequenzen. Ihr übergeben wir die Anzahl der Messwerte und mit
dem Argument `d` den zeitlichen Abstand zweier Messwerte, also 1/10000 s.

```{code-cell} python
import numpy as np

signal_ok = fenster_ok['Beschleunigung (m/s2)']
amplituden_ok = np.abs(np.fft.rfft(signal_ok)) * 2 / 500
frequenzen = np.fft.rfftfreq(500, d=1/10000)

fig = px.line(x=frequenzen, y=amplituden_ok,
              title='Amplitudenspektrum von Messung 25 (in Ordnung)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```

Ein Diagramm, das die Amplitude über der Frequenz zeigt, nennen wir
**Amplitudenspektrum** oder kurz Spektrum. Bei 100 Hz ragt eine Spitze mit
0.38 m/s² heraus. Das ist die Restunwucht, die jede Spindel hat, weil kein
Bauteil perfekt ausgewuchtet ist. Im Zeitsignal war sie nicht zu sehen. Alle
anderen Frequenzen bleiben unter 0.15 m/s². Sie stammen vom Rauschen, das sich
auf alle Frequenzen verteilt.

```{admonition} Hinweis: Welche Frequenzen enthält das Spektrum?
:class: warning
Die Frequenzen im Spektrum liegen im Abstand von 20 Hz, weil das Zeitfenster
0.05 s lang ist. Ein längeres Zeitfenster ergäbe ein feineres Raster. In
unseren Daten liegen alle gesuchten Frequenzen genau auf diesem Raster. Bei
echten Messungen verteilt sich eine Spitze oft auf benachbarte Frequenzen.

Das Spektrum endet bei 5000 Hz, der halben Abtastrate. Höhere Frequenzen kann
die FFT bei 10 000 Messwerten pro Sekunde nicht richtig erfassen. Sie würden
als falsche, niedrigere Frequenzen im Spektrum auftauchen. Das Messsystem
filtert sie deshalb vor dem Abtasten heraus.
```

Jetzt berechnen wir das Spektrum von Messung 23. Die Spindel mit Unwucht
schwingt mit einem Effektivwert von 0.70 m/s² genauso stark wie die intakte
Spindel aus Messung 25.

```{code-cell} python
signal_unwucht = daten[daten['Messung'] == 23]['Beschleunigung (m/s2)']
amplituden_unwucht = np.abs(np.fft.rfft(signal_unwucht)) * 2 / 500

fig = px.line(x=frequenzen, y=amplituden_unwucht,
              title='Amplitudenspektrum von Messung 23 (Unwucht)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```

Die Spitze bei 100 Hz ist mit 0.73 m/s² fast doppelt so hoch wie bei der
intakten Spindel. Sonst sieht das Spektrum ähnlich aus. Am Effektivwert hätten
wir diesen Unterschied nicht bemerkt. Wie sieht das Spektrum beim Lagerschaden
aus?

```{code-cell} python
signal_lager = fenster_lager['Beschleunigung (m/s2)']
amplituden_lager = np.abs(np.fft.rfft(signal_lager)) * 2 / 500

fig = px.line(x=frequenzen, y=amplituden_lager,
              title='Amplitudenspektrum von Messung 74 (Lagerschaden)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```

Die Spitze bei 100 Hz ist hier klein. Dafür gibt es viele neue Spitzen bei
440 Hz, 880 Hz, 1320 Hz und so weiter bis fast 5000 Hz. Sie liegen alle im
Abstand von 440 Hz. Die Kugeln des Lagers rollen 440-mal pro Sekunde über die
beschädigte Stelle. Diese Frequenz nennen wir **Überrollfrequenz**. Sie lässt
sich aus der Drehfrequenz und den Abmessungen des Lagers berechnen, zum
Beispiel aus der Anzahl der Kugeln. Die Stöße sind keine Sinusschwingung.
Deshalb tauchen im Spektrum auch die Vielfachen der Überrollfrequenz auf.

Das Spektrum zeigt also nicht nur, dass mit einer Spindel etwas nicht stimmt,
sondern auch, was nicht stimmt. Eine hohe Spitze bei der Drehfrequenz deutet
auf eine Unwucht hin, Spitzen bei der Überrollfrequenz und ihren Vielfachen auf
einen Lagerschaden.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung fort.

1. Berechnen Sie das Amplitudenspektrum von Lüfter 61 (in Ordnung) und stellen
   Sie es dar. Beachten Sie, dass ein Zeitfenster hier 400 Messwerte hat und
   der Sensor 8000-mal pro Sekunde misst. Bei welchen Frequenzen liegen die
   beiden höchsten Spitzen?
2. Der Lüfter hat 7 Flügel. Jeder Flügel stößt beim Vorbeilaufen die Luft an.
   Welche der beiden Spitzen gehört zur Drehfrequenz? Mit wie vielen
   Umdrehungen pro Minute dreht sich der Lüfter?
3. Berechnen Sie die Spektren von Lüfter 4 (Unwucht) und Lüfter 9
   (Lagerschaden). Welche Spitze wird bei der Unwucht höher? Wie groß ist die
   Überrollfrequenz des Lüfterlagers?
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
import numpy as np

signal_luefter_ok = luefter_ok['Beschleunigung (m/s2)']
amplituden_luefter_ok = np.abs(np.fft.rfft(signal_luefter_ok)) * 2 / 400
frequenzen_luefter = np.fft.rfftfreq(400, d=1/8000)

fig = px.line(x=frequenzen_luefter, y=amplituden_luefter_ok,
              title='Amplitudenspektrum von Lüfter 61 (in Ordnung)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```

Zu 1. Die höchste Spitze liegt bei 840 Hz mit 0.30 m/s², die zweithöchste bei
120 Hz mit 0.07 m/s².

Zu 2. Es gilt $840 = 7 \cdot 120$. Bei jeder Umdrehung laufen 7 Flügel vorbei,
deshalb entsteht eine Schwingung mit der siebenfachen Drehfrequenz. Die
Drehfrequenz beträgt also 120 Hz. Der Lüfter dreht sich mit
$120 \cdot 60 = 7200$ Umdrehungen pro Minute.

```python
luefter_unwucht = luefter_daten[luefter_daten['Messung'] == 4]
signal_luefter_unwucht = luefter_unwucht['Beschleunigung (m/s2)']
amplituden_luefter_unwucht = np.abs(np.fft.rfft(signal_luefter_unwucht)) * 2 / 400

fig = px.line(x=frequenzen_luefter, y=amplituden_luefter_unwucht,
              title='Amplitudenspektrum von Lüfter 4 (Unwucht)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()

signal_luefter_lager = luefter_lager['Beschleunigung (m/s2)']
amplituden_luefter_lager = np.abs(np.fft.rfft(signal_luefter_lager)) * 2 / 400

fig = px.line(x=frequenzen_luefter, y=amplituden_luefter_lager,
              title='Amplitudenspektrum von Lüfter 9 (Lagerschaden)',
              labels={'x': 'Frequenz (Hz)', 'y': 'Amplitude (m/s2)'})
fig.show()
```

Zu 3. Bei Lüfter 4 ist die Spitze bei der Drehfrequenz 120 Hz mit 0.21 m/s²
rund dreimal so hoch wie bei Lüfter 61. Sie ist jetzt sogar höher als die
Spitze bei 840 Hz. Bei Lüfter 9 kommen Spitzen bei 340 Hz,
680 Hz, 1020 Hz, 1360 Hz und weiteren Vielfachen von 340 Hz hinzu. Die
Überrollfrequenz des Lüfterlagers beträgt also 340 Hz. Die Spitze bei 840 Hz
haben alle drei Lüfter.
````

## Merkmale für ein ML-Modell

Wie gut trennen die drei Kennwerte aus dem Zeitsignal die drei Zustände? Wir
stellen Effektivwert und Scheitelfaktor aller Messungen in einem Streudiagramm
dar.

```{code-cell} python
fig = px.scatter(messungen, x='Effektivwert (m/s2)', y='Scheitelfaktor',
                 color='Zustand', title='Kennwerte der 120 Messungen')
fig.show()
```

Die meisten Spindeln mit Lagerschaden haben einen Scheitelfaktor über 4 und
heben sich nach oben ab. Bei einem beginnenden Schaden sind die Stöße aber
noch schwach, und diese Spindeln liegen zwischen den anderen. Spindeln mit
Unwucht schwingen im Mittel etwas stärker als intakte Spindeln. Wie stark eine
Spindel schwingt, hängt aber auch von den Betriebsbedingungen ab, zum Beispiel
vom Kühlmittel oder von benachbarten Maschinen. Deshalb überlappen sich die
Spindeln mit Unwucht und die intakten Spindeln stark.

Jetzt berechnen wir für alle 120 Messungen die Amplitude bei der Drehfrequenz
100 Hz und bei der Überrollfrequenz 440 Hz. Damit wir die Amplitude bei einer
bestimmten Frequenz ablesen können, speichern wir das Spektrum als Series mit
den Frequenzen als Index. Dann liefert zum Beispiel `spektrum.loc[100]` die
Amplitude bei 100 Hz. Wie beim Korrelogramm sammeln wir die Ergebnisse mit
einer for-Schleife in Listen. Die Schleife durchläuft dabei die Nummern im
Index von `messungen`. Pandas speichert eine Liste nämlich der Reihe nach als
Spalte, und so landet jedes Ergebnis in der Zeile der richtigen Messung.

```{code-cell} python
amplituden_100hz = []
amplituden_440hz = []
for nummer in messungen.index:
    fenster = daten[daten['Messung'] == nummer]
    amplituden = np.abs(np.fft.rfft(fenster['Beschleunigung (m/s2)'])) * 2 / 500
    spektrum = pd.Series(amplituden, index=frequenzen)
    amplituden_100hz.append(spektrum.loc[100])
    amplituden_440hz.append(spektrum.loc[440])

messungen['Amplitude 100 Hz (m/s2)'] = amplituden_100hz
messungen['Amplitude 440 Hz (m/s2)'] = amplituden_440hz

fig = px.scatter(messungen, x='Amplitude 100 Hz (m/s2)', y='Amplitude 440 Hz (m/s2)',
                 color='Zustand', title='Merkmale aus dem Spektrum')
fig.show()
```

Anders als bei den Kennwerten bilden die drei Zustände jetzt fast getrennte
Gruppen. Die Spindeln mit Unwucht liegen rechts, weil ihre Amplitude bei
100 Hz groß ist. Die Spindeln mit Lagerschaden liegen oben, weil ihre
Amplitude bei 440 Hz groß ist. Die intakten Spindeln liegen unten links.

Nun trainieren wir einen Random Forest, der den Zustand vorhersagt. Bei einer
Zeitreihe dürfen wir die Daten nicht zufällig in Trainings- und Testdaten
aufteilen. Hier ist das anders. Jede Zeile von `messungen` stammt von einer
anderen Spindel, die Zeilen hängen also nicht voneinander ab. Die zeitliche
Reihenfolge steckt nur innerhalb der Zeitfenster, und die haben wir in
Merkmale übersetzt. Wir dürfen deshalb wie gewohnt zufällig aufteilen. Zuerst
verwenden wir nur die drei Kennwerte aus dem Zeitsignal.

```{code-cell} python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

y = messungen['Zustand']
X = messungen[['Effektivwert (m/s2)', 'Spitzenwert (m/s2)', 'Scheitelfaktor']]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

modell = RandomForestClassifier(random_state=0)
modell.fit(X_train, y_train)
accuracy_test = modell.score(X_test, y_test)
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Das Modell ordnet 73 % der 30 Testmessungen richtig zu. Das ist besser als
Raten mit 33 %, aber für eine Überwachung zu unsicher. Jetzt nehmen wir die
beiden Amplituden aus dem Spektrum dazu. Mit demselben Wert für
`random_state` landen dieselben Messungen in den Testdaten wie eben. So können
wir die beiden Modelle fair vergleichen.

```{code-cell} python
X = messungen[['Effektivwert (m/s2)', 'Spitzenwert (m/s2)', 'Scheitelfaktor',
               'Amplitude 100 Hz (m/s2)', 'Amplitude 440 Hz (m/s2)']]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

modell = RandomForestClassifier(random_state=0)
modell.fit(X_train, y_train)
accuracy_test = modell.score(X_test, y_test)
print(f'Accuracy Testdaten: {accuracy_test:.2f}')
```

Jetzt ordnet das Modell 97 % der Testmessungen richtig zu, nur eine von 30
Messungen ist falsch. Bei Schwingungen sind Merkmale aus dem Spektrum oft
aussagekräftiger als Kennwerte aus dem Zeitsignal, weil sich verschiedene
Ursachen häufig bei verschiedenen Frequenzen zeigen. Die Frequenzen 100 Hz und
440 Hz hat dabei nicht das Modell gefunden. Wir haben sie aus dem Aufbau der
Spindel abgeleitet. Bei der Merkmalsextraktion ist dieses Wissen über die
Maschine oft entscheidend.

Bei nur 30 Testmessungen ist die Accuracy allerdings nur ein grober
Anhaltspunkt. Eine Kreuzvalidierung würde die Schätzung verlässlicher machen.
Außerdem verrät die Accuracy nicht, welche Zustände das Modell verwechselt. Die
eine falsche Messung ist ein Lagerschaden, den das Modell für in Ordnung hält.
Bei einer Überwachung wiegt ein übersehener Schaden schwerer als ein
Fehlalarm.

```{admonition} Mini-Übung
:class: tip
Setzen Sie die vorherige Mini-Übung fort.

1. Berechnen Sie für jeden Lüfter die Amplituden bei der Drehfrequenz und bei
   der Überrollfrequenz. Stellen Sie die beiden Amplituden in einem
   Streudiagramm dar. Trennen sie die drei Zustände?
2. Nur mit den drei Kennwerten aus dem Zeitsignal erreicht ein Random Forest
   auf den Testdaten eine Accuracy von 0.57. Trainieren Sie einen Random Forest
   mit den drei Kennwerten und den beiden Amplituden. Teilen Sie die Daten
   stratifiziert auf. Verwenden Sie für die Aufteilung und für den Random
   Forest `random_state=0`, damit Ihre Ergebnisse mit der Lösung
   übereinstimmen. Wie ändert sich die Accuracy auf den Testdaten?
3. Alle Lüfter haben eine hohe Spitze bei 840 Hz. Würde die Amplitude bei
   840 Hz als zusätzliches Merkmal helfen? Begründen Sie.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown

```python
amplituden_luefter_120hz = []
amplituden_luefter_340hz = []
for nummer in luefter.index:
    luefter_fenster = luefter_daten[luefter_daten['Messung'] == nummer]
    amplituden_luefter = np.abs(np.fft.rfft(luefter_fenster['Beschleunigung (m/s2)'])) * 2 / 400
    spektrum_luefter = pd.Series(amplituden_luefter, index=frequenzen_luefter)
    amplituden_luefter_120hz.append(spektrum_luefter.loc[120])
    amplituden_luefter_340hz.append(spektrum_luefter.loc[340])

luefter['Amplitude 120 Hz (m/s2)'] = amplituden_luefter_120hz
luefter['Amplitude 340 Hz (m/s2)'] = amplituden_luefter_340hz

fig = px.scatter(luefter, x='Amplitude 120 Hz (m/s2)', y='Amplitude 340 Hz (m/s2)',
                 color='Zustand', title='Merkmale aus dem Spektrum der Lüfter')
fig.show()
```

Zu 1. Die Lüfter mit Unwucht liegen rechts, die Lüfter mit Lagerschaden oben
und die intakten Lüfter unten links. Die drei Gruppen sind klar getrennt.

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

y_luefter = luefter['Zustand']
X_luefter = luefter[['Effektivwert (m/s2)', 'Spitzenwert (m/s2)', 'Scheitelfaktor',
                     'Amplitude 120 Hz (m/s2)', 'Amplitude 340 Hz (m/s2)']]
X_luefter_train, X_luefter_test, y_luefter_train, y_luefter_test = train_test_split(
    X_luefter, y_luefter, random_state=0, stratify=y_luefter
)

modell_luefter = RandomForestClassifier(random_state=0)
modell_luefter.fit(X_luefter_train, y_luefter_train)
accuracy_test_luefter = modell_luefter.score(X_luefter_test, y_luefter_test)
print(f'Accuracy Testdaten: {accuracy_test_luefter:.2f}')
```

Zu 2. Mit den beiden Amplituden aus dem Spektrum erkennt das Modell alle 23
Testlüfter richtig. Die Accuracy steigt von 0.57 auf 1.00.

Zu 3. Nein. Die Spitze bei 840 Hz entsteht durch die Flügel und ist bei allen
Lüftern ungefähr gleich hoch, egal in welchem Zustand sie sind. Ein Merkmal,
das sich zwischen den Zuständen nicht unterscheidet, hilft dem Modell nicht
beim Unterscheiden.
````

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir aus Schwingungssignalen Merkmale für ein ML-Modell
gewonnen. Ein Zeitfenster ist ein Ausschnitt fester Länge aus einem Signal.
Aus dem Zeitsignal berechnen wir Kennwerte wie den Effektivwert, den
Spitzenwert und den Scheitelfaktor. Stöße, zum Beispiel durch einen
Lagerschaden, erhöhen den Scheitelfaktor. Die FFT zerlegt ein Signal in
Sinusschwingungen. Das Amplitudenspektrum zeigt, welche Frequenzen in dem
Signal stecken. Eine Unwucht erkennen wir an der Drehfrequenz, einen
Lagerschaden an der Überrollfrequenz und ihren Vielfachen. Mit den Amplituden
bei diesen Frequenzen erkennt ein Random Forest den Zustand deutlich besser als
nur mit den Kennwerten aus dem Zeitsignal.

Im nächsten Kapitel kehren wir zu einer einzelnen Spindel zurück. Wir verfolgen
ihre Merkmale über viele Wochen, erkennen Anomalien und schätzen, wie lange das
Lager noch hält.
