"""
Generator fuer Schwingungsmessungen an Fraesspindeln (Kapitel 12.2).

Der Hersteller der Spindel aus Kapitel 12.1 hat an vielen Spindeln desselben
Typs die Schwingungen am Spindelgehaeuse gemessen. Ein Beschleunigungssensor
nimmt bei jeder Messung ein Zeitfenster von 0.05 s mit einer Abtastrate von
10000 Hz auf (500 Messwerte). Gemessen wird immer bei 6000 Umdrehungen pro
Minute, also bei einer Drehfrequenz von 100 Hz. Bei einer Inspektion wurde
anschliessend der Zustand jeder Spindel festgestellt.

Modell je Messung:

  - Grundrauschen:  Je nach Betriebsbedingungen (Kuehlmittel, Antrieb,
                    Nachbarmaschinen) unterschiedlich stark,
                    Standardabweichung 0.4 bis 1.2 m/s2.
  - Unwucht:        Sinusschwingung mit der Drehfrequenz 100 Hz. Jede Spindel
                    hat eine kleine Restunwucht (Amplitude 0.1 bis 0.3 m/s2),
                    bei Zustand "Unwucht" ist die Amplitude 0.5 bis 1.5 m/s2.
  - Lagerschaden:   Ein Schaden am Aussenring des Lagers erzeugt bei jeder
                    Ueberrollung durch eine Kugel einen Stoss, also 440 Stoesse
                    pro Sekunde (Ueberrollfrequenz 440 Hz). Jeder Stoss regt
                    das Gehaeuse zu einer kurzen, stark gedaempften Schwingung
                    an. Die Staerke der Stoesse haengt davon ab, wie weit der
                    Schaden fortgeschritten ist. Ein Anti-Aliasing-Filter
                    entfernt Anteile ab der halben Abtastrate.
  - Messung:        Kein Gleichanteil (Mittelwert je Fenster wird abgezogen),
                    Aufloesung 0.01 m/s2.

Die Reihenfolge der Messungen ist zufaellig. Die drei Beispielmessungen fuer
den Fliesstext werden nach dem Erzeugen ausgewaehlt, siehe Kapiteltext.

Aufruf:
    python generate_spindel_schwingung.py --seed 1203 --out-signal ../spindel_schwingung.csv --out-zustand ../spindel_zustand.csv
"""

import argparse

import numpy as np
import pandas as pd

ABTASTRATE = 10000
ANZAHL_WERTE = 500
ANZAHL_JE_ZUSTAND = 40
DREHFREQUENZ = 100.0
UEBERROLLFREQUENZ = 440.0
EIGENFREQUENZ = 1200.0
ABKLINGZEIT = 0.2e-3
STOSS_MIN = 2.0
STOSS_MAX = 10.0
UEBERABTASTUNG = 4
ZUSTAENDE = ["in Ordnung", "Unwucht", "Lagerschaden"]


def stoesse(rng):
    """Stoesse eines Lagerschadens, mit Anti-Aliasing-Filter abgetastet.

    Die Stoesse enthalten auch Frequenzen ueber der halben Abtastrate. Ein
    echtes Messsystem filtert sie vor der Abtastung heraus, sonst tauchen sie
    als falsche Spitzen im Spektrum auf. Wir berechnen die Stoesse deshalb
    mit vierfacher Abtastrate, entfernen alle Frequenzen ab der halben
    Abtastrate und behalten jeden vierten Wert.
    """
    t_fein = np.arange(UEBERABTASTUNG * ANZAHL_WERTE) / (UEBERABTASTUNG * ABTASTRATE)
    stoss_signal = np.zeros(len(t_fein))
    staerke = rng.uniform(STOSS_MIN, STOSS_MAX)
    erster_stoss = rng.uniform(0, 1 / UEBERROLLFREQUENZ)
    # Stoesse auch kurz vor Fensterbeginn, damit das Fenster nicht mit Ruhe beginnt
    stosszeiten = np.arange(erster_stoss - 2 / UEBERROLLFREQUENZ, t_fein[-1], 1 / UEBERROLLFREQUENZ)
    for zeitpunkt in stosszeiten:
        dt = t_fein - zeitpunkt
        nach_stoss = dt >= 0
        hoehe = staerke * rng.uniform(0.8, 1.2)
        stoss_signal[nach_stoss] += (hoehe * np.exp(-dt[nach_stoss] / ABKLINGZEIT)
                                     * np.cos(2 * np.pi * EIGENFREQUENZ * dt[nach_stoss]))
    spektrum = np.fft.rfft(stoss_signal)
    frequenzen = np.fft.rfftfreq(len(t_fein), d=1 / (UEBERABTASTUNG * ABTASTRATE))
    spektrum[frequenzen >= ABTASTRATE / 2] = 0
    gefiltert = np.fft.irfft(spektrum, n=len(t_fein))
    return gefiltert[::UEBERABTASTUNG]


def zeitfenster(zustand, rng):
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE

    rauschen = rng.uniform(0.4, 1.2)
    signal = rng.normal(0, rauschen, ANZAHL_WERTE)

    amplitude_unwucht = rng.uniform(0.1, 0.3)
    if zustand == "Unwucht":
        amplitude_unwucht = rng.uniform(0.5, 1.5)
    phase = rng.uniform(0, 2 * np.pi)
    signal += amplitude_unwucht * np.sin(2 * np.pi * DREHFREQUENZ * t + phase)

    if zustand == "Lagerschaden":
        signal += stoesse(rng)

    # Ein Beschleunigungssensor misst keinen Gleichanteil
    signal = signal - signal.mean()
    return np.round(signal, 2)


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    zustaende = []
    for zustand in ZUSTAENDE:
        zustaende += [zustand] * ANZAHL_JE_ZUSTAND
    rng.shuffle(zustaende)

    zeit = np.round(np.arange(ANZAHL_WERTE) / ABTASTRATE, 4)
    teile = []
    for nummer, zustand in enumerate(zustaende, start=1):
        teile.append(pd.DataFrame({
            "Messung": nummer,
            "Zeit (s)": zeit,
            "Beschleunigung (m/s2)": zeitfenster(zustand, rng),
        }))
    signal = pd.concat(teile, ignore_index=True)
    zustand = pd.DataFrame({
        "Messung": np.arange(1, len(zustaende) + 1),
        "Zustand": zustaende,
    })
    return signal, zustand


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--out-signal", default="../spindel_schwingung.csv")
    parser.add_argument("--out-zustand", default="../spindel_zustand.csv")
    args = parser.parse_args()
    signal, zustand = erzeuge(args.seed)
    signal.to_csv(args.out_signal, index=False)
    zustand.to_csv(args.out_zustand, index=False)
    print(f"{len(signal)} Zeilen nach {args.out_signal} geschrieben")
    print(f"{len(zustand)} Zeilen nach {args.out_zustand} geschrieben")


if __name__ == "__main__":
    main()
