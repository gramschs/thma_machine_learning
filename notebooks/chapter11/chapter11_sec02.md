---
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 11.2 Mehrschichtiges Perzeptron

In Kapitel 11.1 hat ein einzelnes Perzeptron entschieden, ob eine Maschine
gewartet werden muss. Ein Perzeptron kann die beiden Klassen aber nur mit einer
geraden Linie trennen. Für die Rasen-Beispiele aus 11.1 hat das gereicht. Oft
liegen die Messwerte jedoch so, dass keine gerade Linie die beiden Zustände
trennt. Ein kritischer Zustand tritt zum Beispiel nur bei mittlerer Last auf,
nicht bei niedriger und nicht bei hoher. Für solche Fälle schalten wir in diesem
Kapitel viele künstliche Neuronen zu einem mehrschichtigen Perzeptron zusammen
und lernen den Begriff Deep Learning kennen.

+++

## Künstliche Neuronen

Im letzten Kapitel haben wir das Perzeptron kennengelernt. Schematisch können
wir es folgendermaßen darstellen:

![fig11 sec01 topology perceptron](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec01_topology_perceptron.svg)

Schematische Darstellung eines Perzeptrons (Quelle: eigene Darstellung; Lizenz:
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

Kurz zusammengefasst funktioniert ein Perzeptron ähnlich wie ein biologisches
Neuron. Jedes Eingangssignal wird mit einem Gewicht multipliziert. Anschließend
werden die gewichteten Eingangssignale summiert. Übersteigt die gewichtete Summe
einen Schwellenwert, feuert sozusagen das Neuron. Das Ausgabesignal wird
aktiviert.

Mathematisch gesehen laufen dabei zwei Rechenschritte ab:

1. Wir bilden die gewichtete Summe der Eingaben.
2. Wir wenden darauf eine Aktivierungsfunktion an (hier die Heaviside-Funktion).

Dieses Prinzip behalten wir bei. Die gewichtete Summe bleibt gleich. Für die
Aktivierungsfunktion lassen wir jetzt aber auch andere Funktionen als die
Heaviside-Funktion zu. Damit verallgemeinern wir das
Perzeptron zum sogenannten **künstlichen Neuron**. Später werden wir die
künstlichen Neuronen in einem Netz zusammensetzen.

## Was ist ... ein künstliches Neuron?

Ein künstliches Neuron verarbeitet Informationen, indem es

1. Eingaben mit Gewichten multipliziert und zusammenaddiert,
2. eine Aktivierungsfunktion auf die gewichtete Summe anwendet und
3. das Ergebnis ausgibt.

Bei neuronalen Netzen werden vor allem die
[ReLU-Funktion](https://de.wikipedia.org/wiki/Rectifier_(neuronale_Netzwerke))
(rectified linear unit) und der [Tangens
hyperbolicus](https://de.wikipedia.org/wiki/Tangens_hyperbolicus_und_Kotangens_hyperbolicus)
als Aktivierungsfunktion verwendet, die im Folgenden dargestellt werden.

**ReLU-Funktion:**

![fig11 sec02 plot relu function](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec02_plot_relu_function.svg)

ReLU-Funktion (Quelle: eigene Darstellung; Lizenz:
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

**Tangens hyperbolicus:**

![fig11 sec02 plot tanh function](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec02_plot_tanh_function.svg)

Tangens hyperbolicus (Quelle: eigene Darstellung; Lizenz:
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

Anders als die Heaviside-Funktion machen diese beiden Funktionen keinen harten
Sprung. Bei der Heaviside-Funktion ändert sich die Ausgabe fast nie, wenn wir die
Gewichte ein wenig verändern. Das Optimierungsverfahren erkennt dadurch nicht, ob
eine Änderung der Gewichte in die richtige Richtung geht. Bei der ReLU-Funktion
und beim Tangens hyperbolicus wirkt sich eine kleine Änderung der Gewichte
dagegen meist direkt auf die Ausgabe aus. Über die Steigung dieser Funktionen
kann das Optimierungsverfahren berechnen, wie es die Gewichte anpassen muss.
Deshalb lassen sich die Gewichte $w_0, w_1, \ldots, w_n$ mit mathematischen
Optimierungsverfahren besser bestimmen als beim klassischen Perzeptron mit der
Heaviside-Funktion. Im nächsten Kapitel werden wir sehen, wie das in der Praxis
mit Scikit-Learn funktioniert. Vorher beschäftigen wir uns mit dem
Zusammensetzen von vielen Perzeptronen zu einem neuronalen Netz.

## Aus Neuronen wird ein Netz

Neuronale Netze sind Netze aus einzelnen künstlichen Neuronen. Im Folgenden
werden wir auf eine mathematisch präzise Beschreibung von neuronalen Netzen
verzichten und stattdessen das Konzept eines neuronalen Netzes anhand von
Schemazeichnungen erläutern. Dazu vereinfachen wir zunächst die schematische
Darstellung des künstlichen Neurons. Wir fassen die beiden Rechenschritte, die
gewichtete Summe und die Aktivierungsfunktion, in einem gemeinsamen Kreis in der
Mitte zusammen. Die Bias-Einheit lassen wir in der Darstellung ebenfalls weg.

![fig11 sec02 neuron with annotations](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec02_neuron_with_annotations.svg)

Vereinfachte schematische Darstellung eines künstlichen Neurons (Quelle: eigene
Darstellung; Lizenz: [CC BY-NC-SA
4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

Tatsächlich sind sogar häufig Darstellungen verbreitet, bei denen die
Beschriftungen komplett weggelassen werden.

![fig11 sec02 neuron without annotations](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec02_neuron_without_annotations.svg)

Symbolbild eines künstlichen Neurons (Quelle: eigene Darstellung;
Lizenz: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

Mit Hilfe dieser stark vereinfachten Darstellung eines künstlichen Neurons
zeigen wir nun, wie aus vielen künstlichen Neuronen ein neuronales Netz
zusammengesetzt wird. In einem ersten Schritt werden die Eingaben für jedes
Merkmal (in diesem Beispiel vier Merkmale, symbolisiert durch hellblaue Kreise)
gewichtet, aufsummiert und dann wird darauf eine Aktivierungsfunktion angewendet
(weißer Kreis oben). Diesen Vorgang wiederholen wir mit anderen Gewichten oder
einer anderen Aktivierungsfunktion, also mit einem zweiten künstlichen Neuron
(weißer Kreis unten). In einem zweiten Schritt werden die beiden Ergebnisse der
einzelnen künstlichen Neuronen wiederum verrechnet, um daraus die finale Ausgabe
zu prognostizieren (dunkelblauer Kreis). Die folgende Schemazeichnung
verdeutlicht diese Vorgehensweise für vier Merkmale (die Bias-Einheit wurde
wieder weggelassen).

![fig11 sec02 multi layer perceptron](https://gramschs.github.io/thma_machine_learning_assets/pics/chapter11/fig11_sec02_multi_layer_perceptron.svg)

Ein mehrschichtiges Perzeptron (Multilayer Perceptron) (Quelle: eigene
Darstellung; Lizenz: [CC BY-NC-SA
4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))

## Schichten und Tiefe

Wir schauen uns das mehrschichtige Perzeptron aus
{numref}`fig11_sec02_multi_layer_perceptron` noch einmal genauer an. Bei dieser
Architektur unterscheiden wir drei Arten von Schichten.

1. Die **Eingabeschicht** (auf Englisch: Input Layer) nimmt die Eingabedaten
   entgegen. Jedes Neuron in der Eingabeschicht entspricht einem Merkmal oder
   einer Eigenschaft der Eingabedaten.
2. Die **Ausgabeschicht** (auf Englisch: Output Layer) liefert das Ergebnis der
   Berechnung. Bei einer binären Klassifikationsaufgabe besteht die
   Ausgabeschicht beispielsweise aus einem einzigen Neuron.
3. Zwischen Eingabe- und Ausgabeschicht liegen die **versteckten Schichten**
   (auf Englisch: Hidden Layers). Diese Schichten heißen versteckt, weil wir von
   außen nur die Eingabe und die Ausgabe sehen, nicht aber die
   Zwischenergebnisse in diesen Schichten. Die versteckten Schichten ermöglichen
   es dem neuronalen Netz, komplexe nichtlineare Zusammenhänge zwischen Eingabe
   und Ausgabe zu erlernen. Je mehr versteckte Schichten ein neuronales Netz
   hat, desto komplexere Muster kann es prinzipiell erfassen.

## Was ist ... ein mehrschichtiges Perzeptron?

Ein mehrschichtiges Perzeptron (Multilayer Perceptron, MLP) ist ein neuronales
Netz aus künstlichen Neuronen, die in Schichten angeordnet sind:

1. Die Eingabeschicht nimmt die Merkmale entgegen.
2. Eine oder mehrere versteckte Schichten verarbeiten die Werte weiter.
3. Die Ausgabeschicht liefert die Prognose.

Jedes Neuron einer Schicht ist mit allen Neuronen der nächsten Schicht
verbunden. Die Informationen fließen von links nach rechts durch das Netz.

Damit lösen wir das Problem aus der Einleitung. Ein einzelnes Perzeptron kann
zwei Klassen nur mit einer geraden Linie trennen. Solche Daten nennen wir
**linear trennbar**. Liegen die Klassen so, dass keine gerade Linie sie trennt,
scheitert ein einzelnes Perzeptron. Ein Netz mit versteckten Schichten kann
dagegen krumme Trennlinien ziehen. Möglich wird das erst durch nichtlineare
Aktivierungsfunktionen wie die ReLU-Funktion oder den Tangens hyperbolicus.
Würden alle Neuronen nur gewichtete Summen bilden, ließe sich das gesamte Netz
wieder zu einer einzigen gewichteten Summe zusammenfassen. In Kapitel 11.3
werden wir solche Trennlinien für ein Beispiel zeichnen lassen.

Hat ein neuronales Netz mehr als eine versteckte Schicht, sprechen wir von einem
**tiefen neuronalen Netz** und von **Deep Learning**. Eine feste Grenze, ab wie
vielen Schichten ein Netz als tief gilt, gibt es nicht. Die heutigen KI-Systeme
für Sprache oder Bilder bestehen aus sehr vielen versteckten Schichten.

Das folgende Video fasst die Struktur eines neuronalen Netzes noch einmal zusammen.

## Zusammenfassung und Ausblick

In diesem Kapitel haben wir das Perzeptron zum künstlichen Neuron
verallgemeinert. Ein künstliches Neuron bildet die gewichtete Summe seiner
Eingaben und wendet darauf eine Aktivierungsfunktion an. Viele Neuronen in
Schichten ergeben ein mehrschichtiges Perzeptron. Die versteckten Schichten
erlauben dem Netz, auch nicht linear trennbare Zusammenhänge zu lernen. Ab
mehreren versteckten Schichten sprechen wir von Deep Learning.

Im nächsten Kapitel trainieren wir ein neuronales Netz mit Scikit-Learn und
sehen, wie es die passenden Gewichte automatisch aus den Daten findet.

## Mini-Übungen

### Mini-Übung 1

Ein künstliches Neuron hat zwei Eingänge mit den Gewichten $w_1 = 1$ und
$w_2 = -0.5$ sowie den Bias $w_0 = -1$.

1. Berechnen Sie die gewichtete Summe für die Eingaben $x_1 = 2$ und $x_2 = 1$.
2. Wenden Sie die ReLU-Funktion auf das Ergebnis an.
3. Berechnen Sie die gewichtete Summe erneut für $x_1 = 0$ und $x_2 = 3$ und
   wenden Sie diesmal den Tangens hyperbolicus an. Ein Taschenrechner hilft.
4. Was fällt Ihnen im Vergleich der beiden Aktivierungsfunktionen auf?

### Mini-Übung 2

1. Zeichnen Sie die Schemazeichnung für ein Netz mit drei Merkmalen, einer
   versteckten Schicht mit zwei Neuronen und einem Ausgabeneuron. Nutzen Sie
   Kreise für die Neuronen und Kanten für die Gewichte.
2. Zählen Sie die Kanten in Ihrer Zeichnung.
3. Ein einzelner Messwert am Eingang ändert sich. Beschreiben Sie Schritt für
   Schritt, über welche Neuronen sich diese Änderung bis zur Ausgabe
   fortpflanzt.

### Mini-Übung 3

Betrachten Sie das mehrschichtige Perzeptron aus
{numref}`fig11_sec02_multi_layer_perceptron`. Es hat vier Eingabeneuronen, eine
versteckte Schicht mit zwei Neuronen und ein Ausgabeneuron.

1. Wie viele Gewichte verbinden die Eingabeschicht mit der versteckten Schicht?
2. Wie viele Gewichte verbinden die versteckte Schicht mit der Ausgabeschicht?
3. Jedes Neuron in der versteckten Schicht und in der Ausgabeschicht hat wie das
   Perzeptron aus Kapitel 11.1 einen eigenen Bias. Wie viele Bias-Werte hat das
   Netz insgesamt?
4. Berechnen Sie die Gesamtzahl aller Parameter des Netzes. Mit "Parameter"
   meinen wir alle Zahlen, die das Netz lernen muss, also alle Gewichte und alle
   Bias-Werte zusammen.
