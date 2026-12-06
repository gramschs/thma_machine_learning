---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
downloads:
  - file: ../notebooks/chapter11/chapter11_sec01.ipynb
    title: chapter11_sec01.ipynb
  - file: chapter11_sec01.md
    title: chapter11_sec01.md
---

# 11.1 Perzeptron = Grundbaustein neuronaler Netze

Eine Maschine überwacht sich selbst: Aus Messwerten wie Temperatur und
Schwingung soll sie entscheiden, ob eine Wartung nötig ist oder nicht. Das ist
eine binäre Klassifikationsaufgabe, und das einfachste Modell dafür ist das
Perzeptron, ein einzelnes künstliches Neuron. Bisher haben wir solche Aufgaben
mit Entscheidungsbäumen und Random Forests gelöst. In diesem Kapitel lernen wir
mit dem Perzeptron den Grundbaustein neuronaler Netze kennen.

## Lernziele

```{admonition} Lernziele
:class: attention
* [ ] Sie können das Perzeptron als mathematische Funktion formulieren und in diesem
  Zusammenhang die folgenden Begriffe erklären:
    * **gewichtete Summe** (Weighted Sum),
    * **Bias** oder Bias-Einheit (Bias),
    * **Schwellenwert** (Threshold)  
    * **Heaviside-Funktion** (Heaviside Function) und
    * **Aktivierungsfunktion** (Activation Function).
* [ ] Sie können das Perzeptron als ein binäres Klassifikationsproblem des
  überwachten Lernens einordnen.
```

## Vom biologischen Neuron zur mathematischen Ungleichung

1943 haben die Forscher Warren McCulloch und Walter Pitts das erste Modell einer
vereinfachten Hirnzelle präsentiert. Zu Ehren der beiden Forscher heißt dieses
Modell **MCP-Neuron**. Inspiriert wurden die Forscher dabei durch den Aufbau des
Gehirns und der Verknüpfung der Nervenzellen. Darauf aufbauend publizierte Frank
Rosenblatt 1958 seine Idee einer Lernregel für das künstliche Neuron. Das
sogenannte **Perzeptron** bildet die Grundlage der künstlichen neuronalen Netze.

```{figure} https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec01_neuron_wikipedia.svg
---
width: 75%
name: fig11_sec01_neuron_wikipedia
---
Schematische Darstellung einer Nervenzelle: Elektrische und chemische
Eingabesignale kommen bei den Dendriten an und laufen im Zellkörper zusammen.
Sobald ein bestimmter Schwellwert überschritten wird, wird ein Ausgabesignal
erzeugt und über das Axon weitergeleitet. Mehr Details zu Nervenzellen finden
Sie auf [Wikipedia/Nervenzelle](https://de.wikipedia.org/wiki/Nervenzelle).
(Quelle:
[Wikimedia](https://commons.wikimedia.org/wiki/File:Neuron_(deutsch)-1.svg);
Lizenz: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/))
```

Das einfachste künstliche Neuron besteht aus zwei Inputs und einem Output. Dabei
sind für die beiden Inputs nur zwei Zustände zugelassen und auch der Output
besteht nur aus zwei verschiedenen Zuständen. In der Sprache des maschinellen
Lernens liegt also eine **binäre Klassifikationsaufgabe** innerhalb des
**Supervised Learnings** vor.

Beispiel:

* Input 1: Es regnet oder es regnet nicht.
* Input 2: Der Rasensprenger ist an oder nicht.
* Output: Der Rasen wird nass oder nicht.

Den Zusammenhang zwischen Regen, Rasensprenger und nassem Rasen können wir in
einer Tabelle abbilden:

Regnet es? | Ist Sprenger an? | Wird Rasen nass?
-----------|------------------|-----------------
nein       | nein             | nein
ja         | nein             | ja
nein       | ja               | ja
ja         | ja               | ja

+++

```{admonition} Mini-Übung
:class: tip
Schreiben Sie ein kurzes Python-Programm, das abfragt, ob es regnet und ob der
Rasensprenger eingeschaltet ist. Dann soll der Python-Interpreter ausgeben, ob
der Rasen nass wird oder nicht.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown
```python
# Eingabe
x1 = input('Regnet es (j/n)?')
x2 = input('Ist der Rasensprenger eingeschaltet? (j/n)')

# Verarbeitung
y = (x1 == 'j') or (x2 == 'j')

# Ausgabe
if y == True:
    print('Der Rasen wird nass.')
else:
    print('Der Rasen wird nicht nass.')
```
````

+++

Für das maschinelle Lernen müssen die Daten als Zahlen aufbereitet werden, damit
die maschinellen Lernverfahren in der Lage sind, Muster in den Daten zu
erlernen. Anstatt "Regnet es? Nein." oder Variablen mit True/False setzen wir
jetzt Zahlen ein. Die Eingabewerte bezeichnen wir mit x1 für Regen und x2 für
Rasensprenger. Die 1 steht für ja, die 0 für nein. Den Output bezeichnen wir mit
y. Dann lautet die obige Tabelle für das "Ist-der-Rasen-nass-Problem":

x1 | x2 | y
---|----|---
0  | 0  | 0
1  | 0  | 1
0  | 1  | 1
1  | 1  | 1

Verwenden wir 0 und 1 für die Eingaben, erhalten wir folgenden Python-Code.

```python
# Eingabe
x1 = int(input('Regnet es (ja = 1 | nein = 0)?'))
x2 = int(input('Ist der Rasensprenger eingeschaltet? (ja = 1 | nein = 0)'))

# Verarbeitung
y = (x1 == 1) or (x2 == 1)

# Ausgabe
if y == True:
    print('Der Rasen wird nass.')
else:
    print('Der Rasen wird nicht nass.')
```

Nun ersetzen wir das logische ODER durch ein mathematisches Konstrukt:
Wenn die Ungleichung

\begin{equation*}
x_1 w_1  +  x_2 w_2 \geq \theta
\end{equation*}

erfüllt ist, dann ist $y = 1$ oder anders ausgedrückt, der Rasen wird nass. Und
ansonsten ist $y = 0$, der Rasen wird nicht nass. Allerdings müssen wir noch die
**Gewichte** $w_1$ und $w_2$ (auf Englisch: weights) geschickt wählen. Die Zahl
$\theta$ ist der griechische Buchstabe Theta und steht als Abkürzung für den
sogenannten **Schwellenwert** (auf Englisch: threshold).

Beispielsweise würde $w_1 = 0.3$, $w_2=0.3$ und $\theta = 0.2$ passen:

* $0 \cdot 0.3 + 0 \cdot 0.3 = 0.0 \geq 0.2$ nicht erfüllt
* $0 \cdot 0.3 + 1 \cdot 0.3 = 0.3 \geq 0.2$ erfüllt
* $1 \cdot 0.3 + 0 \cdot 0.3 = 0.3 \geq 0.2$ erfüllt
* $1 \cdot 0.3 + 1 \cdot 0.3 = 0.6 \geq 0.2$ erfüllt

Wir haben hier die Gewichte von Hand gewählt. Beim überwachten Lernen berechnet
ein Lernalgorithmus sie aus den Trainingsdaten.

```{admonition} Mini-Übung
:class: tip
Schreiben Sie Ihren Programm-Code der letzten Mini-Übung um. Ersetzen Sie das
logische ODER durch die linke Seite der Ungleichung und vergleichen Sie
anschließend mit $0.2$, um zu entscheiden, ob der Rasen nass wird oder nicht.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown
```python
# Eingabe
x1 = int(input('Regnet es (ja = 1 | nein = 0)?'))
x2 = int(input('Ist der Rasensprenger eingeschaltet? (ja = 1 | nein = 0)'))

# Verarbeitung
z = 0.3 * x1 + 0.3 * x2

# Ausgabe
if z >= 0.2:
    print('Der Rasen wird nass.')
else:
    print('Der Rasen wird nicht nass.')
```
````

+++

## Die Heaviside-Funktion ersetzt die Ungleichungsprüfung

Noch sind wir aber nicht fertig, denn auch die Frage "Ist die Ungleichung
erfüllt oder nicht?" muss noch in eine mathematische Funktion umgeschrieben
werden. Dazu subtrahieren wir zuerst auf beiden Seiten der Ungleichung den
Schwellenwert $\theta$:

$$-\theta + x_1 w_1  +  x_2 w_2 \geq 0.$$

Damit haben wir jetzt nicht mehr einen Vergleich mit dem Schwellenwert, sondern
müssen nur noch entscheiden, ob der Ausdruck $-\theta + x_1 w_1 + x_2 w_2$
negativ oder positiv ist. Bei negativen Werten, soll $y = 0$ sein und bei
positiven Werten (inklusive der Null) soll $y = 1$ sein. Dafür gibt es in der
Mathematik eine passende Funktion, die sogenannte
[Heaviside-Funktion](https://de.wikipedia.org/wiki/Heaviside-Funktion) (manchmal
auch Theta-, Stufen- oder Treppenfunktion genannt).

```{figure} https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec01_heaviside_wikipedia.svg
---
name: fig11_sec01_heaviside_wikipedia
---
Schaubild der Heaviside-Funktion
(Quelle: [Wikimedia](https://commons.wikimedia.org/wiki/File:Heaviside.svg) von
Lennart Kudling; Lizenz: gemeinfrei)
```

Definiert ist die Heaviside-Funktion folgendermaßen:

$$H(x) = \begin{cases}
0:&x<0\\
1:&x> 0\\
\end{cases}$$

Welchen Wert die Funktion genau an der Sprungstelle $x = 0$ annimmt, ist
Konvention. Das untersuchen wir in der folgenden Mini-Übung. In der obigen
Abbildung ist an der Sprungstelle der Wert 1 gewählt.

Wir brauchen die Heaviside-Funktion nicht selbst implementieren, in NumPy ist
sie schon hinterlegt, siehe [Dokumentation →
Heaviside](https://numpy.org/doc/stable/reference/generated/numpy.heaviside.html).

+++

```{admonition} Mini-Übung
:class: tip
Visualisieren Sie die Heaviside-Funktion auf dem Intervall $[-3, 3]$. Wählen Sie
eine ungerade Anzahl an Punkten, damit die Stelle $x = 0$ dabei ist und der
Sprung gut sichtbar wird.

Untersuchen Sie, welchen Funktionswert die Funktion genau an der Sprungstelle
$x = 0$ annimmt und ob Sie diesen Wert beeinflussen können. Ein Blick in die
Dokumentation hilft.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown
Die NumPy-Funktion `np.heaviside` erwartet ein zweites Argument. Wir probieren
zwei verschiedene Werte aus:

```python
import pandas as pd
import plotly.express as px
import numpy as np

x = np.linspace(-3, 3, 101)
y0 = np.heaviside(x, 0)  # an der Stelle x=0 ist y=0
y1 = np.heaviside(x, 2)  # an der Stelle x=0 ist y=2

# Daten für Plotly Express vorbereiten
df = pd.DataFrame({'x': x, 'y0': y0, 'y1': y1})

# Visualisierung
fig = px.scatter(df, x='x', y=['y0', 'y1'], title='Heaviside-Funktion')
fig.update_layout(
    xaxis_title='x',
    yaxis_title='y'
)
fig.show()
```
````

Das zweite Argument der Funktion `heaviside` in NumPy gibt an, welchen
Funktionswert die Heaviside-Funktion an der Stelle $x=0$ hat. Damit legen wir die
Konvention für die Sprungstelle fest. Für das Perzeptron wählen wir den Wert 1,
damit auch die gewichtete Summe 0 zur Ausgabe $y = 1$ führt.

Mit der Heaviside-Funktion können wir nun den Vergleich in der
Programmverzweigung mit $0.2$ durch eine direkte Berechnung ersetzen. Betrachten
wir den folgenden Programm-Code, der zeigt, wie wir ohne logisches Oder bzw.
ohne Programmverzweigung if-else auskommen.

```python
# Import der notwendigen Module
import numpy as np

# Eingabe
x1 = int(input('Regnet es (ja = 1 | nein = 0)?'))
x2 = int(input('Ist der Rasensprenger eingeschaltet? (ja = 1 | nein = 0)'))

# Verarbeitung
z = -0.2 + 0.3 * x1 + 0.3 * x2
y_prognose = np.heaviside(z, 1.0)

# Ausgabe
ergebnis_als_text = ['Der Rasen wird nicht nass.', 'Der Rasen wird nass.']
print(ergebnis_als_text[int(y_prognose)])
```

+++

## Das Perzeptron mit mehreren Eingabewerten

Das Perzeptron für zwei Eingabewerte lässt sich in sehr natürlicher Weise auf
viele Eingabewerte verallgemeinern, die auch mehrere Zustände annehmen können.
Bei den Outputs bleiben wir jedoch dabei, dass nur zwei Zustände angenommen
werden können, die wir mit 0 und 1 bezeichnen. Wir betrachten also weiterhin
binäre Klassifikationsaufgaben.

Wenn wir nicht nur zwei, sondern $n$ Eingabewerte $x_i$ haben, brauchen wir
entsprechend auch $n$ Gewichte $w_i$. Um die Notation zu vereinfachen, fassen
wir die Eingabewerte in einem Spaltenvektor zusammen, also

\begin{equation*}
\mathbf{x} = \begin{pmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{pmatrix}.
\end{equation*}

Auch die Gewichte fassen wir in einem Spaltenvektor zusammen, also

\begin{equation*}
\mathbf{w} =
\begin{pmatrix} w_1 \\ w_2 \\ \vdots \\ w_n\end{pmatrix}.
\end{equation*}

Nun lässt sich die Ungleichung recht einfach durch das Skalarprodukt abkürzen:

\begin{equation*}
\mathbf{x}^{T}\mathbf{w} =
x_1 w_1 +  x_2 w_2 + \ldots + x_n w_n \geq \theta.
\end{equation*}

Wie bei dem Perzeptron mit zwei Eingängen wird der Schwellenwert $\theta$ durch
Subtraktion auf die linke Seite gebracht. Wenn wir jetzt bei dem Vektor
$\mathbf{w}$ mit den Gewichten vorne den Vektor um das Element $w_0 = -\theta$
ergänzen und den Vektor $\mathbf{x}$ mit $x_0 = 1$ erweitern, dann erhalten wir

\begin{equation*}
\mathbf{x}^{T}\mathbf{w} =
1 \cdot (-\theta) + x_1 w_1 + x_2 w_2 + \ldots + x_n w_n \geq 0.
\end{equation*}

Genaugenommen hätten wir jetzt natürlich für die Vektoren $\mathbf{w}$ und
$\mathbf{x}$ neue Bezeichnungen einführen müssen, aber ab sofort gehen wir immer
davon aus, dass ab jetzt immer die erweiterten Vektoren gemeint sind, die um den
negativen Schwellenwert $-\theta$ bzw. die 1 ergänzt wurden. Der negative
Schwellenwert wird in der ML-Community **Bias** genannt und der dazugehörige
konstante Input $x_0=1$ **Bias-Einheit (Bias Unit)**.

Um jetzt klassifizieren zu können, wird auf die **gewichtete Summe**
$\mathbf{x}^{T}\mathbf{w}$ die Heaviside-Funktion angewendet. In späteren
Kapiteln werden wir sehen, dass auch andere Funktionstypen anstatt der
Heaviside-Funktion verwendet werden, die bessere mathematische Eigenschaften
haben. Im Folgenden nennen wir die Funktion, die auf die gewichtete Summe
angewendet wird, **Aktivierungsfunktion**.

```{admonition} Was ist ... ein Perzeptron?
:class: note
Das Perzeptron ist ein Modell, das Eingaben verarbeitet, indem es erst eine
gewichtete Summe der Eingaben bildet und dann darauf eine Aktivierungsfunktion
anwendet.
```

Eine typische Visualisierung des Perzeptrons zeigt die folgende Abbildung. Wir
lesen sie von links nach rechts:

* Links stehen die Eingaben $x_1, x_2, \ldots, x_n$ als hellblaue Kreise. Der
  etwas nach rechts eingerückte Kreis ist die Bias-Einheit $x_0 = 1$.
* Die Kanten stehen für die Multiplikation der Eingaben $x_j$ mit den Gewichten
  $w_j$.
* Im ersten weißen Kreis laufen die Summanden $x_j w_j$ zur gewichteten Summe
  $\sum_{j=0}^{n} x_j w_j$ zusammen.
* Im zweiten weißen Kreis wird darauf die Aktivierungsfunktion angewendet. Die
  beiden Kreise sind weiß, weil hier gerechnet wird.
* Rechts steht das Ergebnis als dunkelblauer Kreis, die Ausgabe $\hat{y}$.

Für die Bias-Einheit gibt es unterschiedliche Konventionen. Manche Darstellungen
zeigen sie als weiteren Kreis in einer Reihe mit den Merkmalen, manche lassen
sie ganz weg. Wir stellen sie als eigenen, etwas eingerückten Kreis dar.

Berechnete Ausgaben kennzeichnen wir mit einem Dach über dem Buchstaben. Aus $y$
wird so $\hat{y}$.

```{figure} https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec01_topology_perceptron.svg
---
name: fig11_sec01_topology_perceptron
---
Schematische Darstellung eines Perzeptrons (Quelle: eigene Darstellung; Lizenz
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))
```

Selbstverständlich können die Farben in anderen Abbildungen anders gewählt sein.
Wichtig ist die Darstellung mit Kreisen und Kanten.

+++

```{admonition} Mini-Übung
:class: tip
Wir erweitern das Rasen-Beispiel um einen dritten Eingang $x_3$: Es ist heiß und
windig. Dann verdunstet das Wasser des Rasensprengers, bevor es den Boden
erreicht. Wenn es dagegen regnet, wird der Rasen trotz Hitze und Wind nass.

Für die drei Eingänge soll das Perzeptron folgende Ausgabe liefern:

$x_1$ (Regen) | $x_2$ (Sprenger) | $x_3$ (heiß und windig) | $y$ (Rasen nass)
--------------|------------------|-------------------------|-----------------
0             | 0                | 0                       | 0
0             | 0                | 1                       | 0
0             | 1                | 0                       | 1
0             | 1                | 1                       | 0
1             | 0                | 0                       | 1
1             | 0                | 1                       | 1
1             | 1                | 0                       | 1
1             | 1                | 1                       | 1

Suchen Sie Gewichte $w_1$, $w_2$, $w_3$ und einen Schwellenwert $\theta$, mit
denen das Perzeptron diese Tabelle richtig wiedergibt. Das Gewicht $w_3$ muss
negativ sein, weil Hitze und Wind gegen einen nassen Rasen wirken. Erweitern Sie
anschließend das Programm vom Ende des vorigen Abschnitts um den dritten Eingang.
```

```{code-cell} python
# Code-Zelle
```

````{admonition} Lösung
:class: tip
:class: dropdown
Ein passender Satz Zahlen ist $w_1 = 0.5$, $w_2 = 0.3$, $w_3 = -0.2$ und
$\theta = 0.2$. Der Bias ist dann $w_0 = -\theta = -0.2$ und die Bias-Einheit
$x_0 = 1$. Für die gewichtete Summe
$z = -0.2 + 0.5 \, x_1 + 0.3 \, x_2 - 0.2 \, x_3$ ergibt sich:

* $\mathbf{x} = (0, 0, 0)$: $z = -0.2 < 0$, also $y = 0$
* $\mathbf{x} = (0, 0, 1)$: $z = -0.4 < 0$, also $y = 0$
* $\mathbf{x} = (0, 1, 0)$: $z = 0.1 \geq 0$, also $y = 1$
* $\mathbf{x} = (0, 1, 1)$: $z = -0.1 < 0$, also $y = 0$
* $\mathbf{x} = (1, 0, 0)$: $z = 0.3 \geq 0$, also $y = 1$
* $\mathbf{x} = (1, 0, 1)$: $z = 0.1 \geq 0$, also $y = 1$
* $\mathbf{x} = (1, 1, 0)$: $z = 0.6 \geq 0$, also $y = 1$
* $\mathbf{x} = (1, 1, 1)$: $z = 0.4 \geq 0$, also $y = 1$

Das stimmt mit der Tabelle überein. Als Programm:

```python
# Import der notwendigen Module
import numpy as np

# Eingabe
x1 = int(input('Regnet es (ja = 1 | nein = 0)?'))
x2 = int(input('Ist der Rasensprenger eingeschaltet? (ja = 1 | nein = 0)'))
x3 = int(input('Ist es heiß und windig? (ja = 1 | nein = 0)'))

# Verarbeitung
z = -0.2 + 0.5 * x1 + 0.3 * x2 - 0.2 * x3
y_prognose = np.heaviside(z, 1.0)

# Ausgabe
ergebnis_als_text = ['Der Rasen wird nicht nass.', 'Der Rasen wird nass.']
print(ergebnis_als_text[int(y_prognose)])
```
````

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir gelernt, wie ein Perzeptron aufgebaut ist und wie
aus den Daten mit Hilfe von Gewichten und einer Aktivierungsfunktion der binäre
Zustand prognostiziert wird. Unsere Rasen-Beispiele waren alle vom Typ "das eine
oder das andere". Hängt das Ergebnis von einer komplizierteren Kombination der
Eingaben ab, reicht ein einzelnes Perzeptron nicht mehr aus. Deshalb verbinden
wir in Kapitel 11.2 mehrere Perzeptrons zu einem mehrschichtigen Netz. Die von
Rosenblatt vorgeschlagene Lernregel, mit der ein Perzeptron seine Gewichte
selbst aus Daten bestimmt, behandeln wir nicht im Detail. Ab Kapitel 11.3
übernimmt das die Bibliothek Scikit-Learn für uns.
