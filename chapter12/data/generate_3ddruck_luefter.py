"""
Generator fuer Schwingungsmessungen an Druckkopf-Luefter (Kapitel 12.2, Mini-Uebungen).

Die Drucker der 3D-Druckfarm aus Kapitel 12.1 haben einen
Beschleunigungssensor am Druckkopf. Die Druckerei hat 90 Luefter am Druckkopf
vermessen und anschliessend begutachtet. Jede Messung ist ein Zeitfenster von
0.05 s mit einer Abtastrate von 8000 Hz (400 Messwerte). Der Luefter dreht mit
7200 Umdrehungen pro Minute (Drehfrequenz 120 Hz) und hat 7 Fluegel.

Modell je Messung:

  - Grundrauschen:  Standardabweichung 0.12 bis 0.36 m/s2 (Druckbewegungen).
  - Fluegel:        Jeder Fluegel stoesst beim Vorbeilaufen Luft an. Daraus
                    entsteht bei allen Lueftern eine Sinusschwingung mit
                    7 * 120 Hz = 840 Hz (Amplitude 0.15 bis 0.30 m/s2).
  - Unwucht:        Sinusschwingung mit der Drehfrequenz 120 Hz. Restunwucht
                    0.03 bis 0.09 m/s2, bei Zustand "Unwucht" (z.B.
                    Filamentreste am Fluegel) 0.15 bis 0.45 m/s2.
  - Lagerschaden:   Stoesse mit der Ueberrollfrequenz 340 Hz, jeder Stoss regt
                    eine kurze, stark gedaempfte Schwingung bei 1000 Hz an.
                    Ein Anti-Aliasing-Filter entfernt Anteile ab der halben
                    Abtastrate.
  - Messung:        Kein Gleichanteil, Aufloesung 0.01 m/s2.

Aufruf:
    python generate_3ddruck_luefter.py --seed 1204 --out-signal ../3ddruck_luefter_schwingung.csv --out-zustand ../3ddruck_luefter_zustand.csv
"""

import argparse

import numpy as np
import pandas as pd

ABTASTRATE = 8000
ANZAHL_WERTE = 400
ANZAHL_JE_ZUSTAND = 30
DREHFREQUENZ = 120.0
ANZAHL_FLUEGEL = 7
UEBERROLLFREQUENZ = 340.0
EIGENFREQUENZ = 1000.0
ABKLINGZEIT = 0.25e-3
STOSS_MIN = 0.6
STOSS_MAX = 3.0
UEBERABTASTUNG = 4
ZUSTAENDE = ["in Ordnung", "Unwucht", "Lagerschaden"]


def stoesse(rng):
    """Stoesse eines Lagerschadens, mit Anti-Aliasing-Filter abgetastet.

    Berechnung mit vierfacher Abtastrate, dann alle Frequenzen ab der halben
    Abtastrate entfernen und jeden vierten Wert behalten. Sonst tauchen die
    hohen Vielfachen der Ueberrollfrequenz als falsche Spitzen im Spektrum auf.
    """
    t_fein = np.arange(UEBERABTASTUNG * ANZAHL_WERTE) / (UEBERABTASTUNG * ABTASTRATE)
    stoss_signal = np.zeros(len(t_fein))
    staerke = rng.uniform(STOSS_MIN, STOSS_MAX)
    erster_stoss = rng.uniform(0, 1 / UEBERROLLFREQUENZ)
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

    rauschen = rng.uniform(0.12, 0.36)
    signal = rng.normal(0, rauschen, ANZAHL_WERTE)

    amplitude_fluegel = rng.uniform(0.15, 0.30)
    phase = rng.uniform(0, 2 * np.pi)
    signal += amplitude_fluegel * np.sin(2 * np.pi * ANZAHL_FLUEGEL * DREHFREQUENZ * t + phase)

    amplitude_unwucht = rng.uniform(0.03, 0.09)
    if zustand == "Unwucht":
        amplitude_unwucht = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 2 * np.pi)
    signal += amplitude_unwucht * np.sin(2 * np.pi * DREHFREQUENZ * t + phase)

    if zustand == "Lagerschaden":
        signal += stoesse(rng)

    signal = signal - signal.mean()
    return np.round(signal, 2)


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    zustaende = []
    for zustand in ZUSTAENDE:
        zustaende += [zustand] * ANZAHL_JE_ZUSTAND
    rng.shuffle(zustaende)

    zeit = np.round(np.arange(ANZAHL_WERTE) / ABTASTRATE, 5)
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
    parser.add_argument("--seed", type=int, default=1204)
    parser.add_argument("--out-signal", default="../3ddruck_luefter_schwingung.csv")
    parser.add_argument("--out-zustand", default="../3ddruck_luefter_zustand.csv")
    args = parser.parse_args()
    signal, zustand = erzeuge(args.seed)
    signal.to_csv(args.out_signal, index=False)
    zustand.to_csv(args.out_zustand, index=False)
    print(f"{len(signal)} Zeilen nach {args.out_signal} geschrieben")
    print(f"{len(zustand)} Zeilen nach {args.out_zustand} geschrieben")


if __name__ == "__main__":
    main()
