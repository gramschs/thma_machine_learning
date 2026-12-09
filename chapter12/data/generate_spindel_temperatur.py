"""
Generator fuer die Lagertemperatur einer Fraesspindel (Kapitel 12.1).

Eine CNC-Fraesmaschine laeuft im Zweischichtbetrieb (Montag bis Freitag, 6 bis
22 Uhr). Ein Sensor misst jede Stunde die Temperatur am Spindellager. Der
Fliesstext von Kapitel 12.1 zeigt daran Trend, Saisonalitaet und
Autokorrelation. Die Spindel soll in 12.2 (Schwingungen) und 12.3
(Zustandsueberwachung, Restnutzungsdauer) weiterverwendet werden.

Modell:

  - Hallentemperatur:  etwa 20 C, leichter Tagesgang (1 K Amplitude, Maximum
                       am Nachmittag) und langsame Schwankung von Tag zu Tag.
  - Betrieb:           Waehrend einer Schicht erwaermt sich das Lager um 13
                       bis 17 K ueber die Hallentemperatur (zufaellige
                       Auslastung je Schicht). Einzelne Schichten fallen aus,
                       an einem Samstag gibt es eine Sonderschicht.
  - Traegheit:         Die Temperatur folgt dem Zielwert verzoegert
                       (Zeitkonstante 1.5 h, Simulation im Minutentakt).
  - Verschleiss:       Die Reibung im Lager nimmt zu. Im Betrieb steigt die
                       Erwaermung linear um insgesamt 5 K ueber 8 Wochen.
  - Messung:           Messrauschen (Standardabweichung 0.3 K), Aufloesung
                       0.1 K, ein Messwert pro volle Stunde.

Aufruf:
    python generate_spindel_temperatur.py --seed 1201 --out ../spindel_temperatur.csv
"""

import argparse

import numpy as np
import pandas as pd

START = "2026-02-02"  # ein Montag
WOCHEN = 8
SCHICHTEN = [(6, 14), (14, 22)]  # Frueh- und Spaetschicht
ZEITKONSTANTE_MIN = 90
VERSCHLEISS_K = 5.0

# Abweichungen vom regulaeren Schichtplan: (Datum, Schichtbeginn) faellt aus
AUSGEFALLENE_SCHICHTEN = [("2026-02-20", 14), ("2026-03-11", 6), ("2026-03-27", 14)]
# Sonderschicht an einem Samstag: (Datum, Schichtbeginn)
SONDERSCHICHTEN = [("2026-03-14", 6)]


def schichtplan(tage, rng):
    """Erwaermung (K) je Tag und Schicht; 0 bedeutet keine Schicht."""
    plan = {}
    for tag in tage:
        for beginn, _ in SCHICHTEN:
            plan[(tag.strftime("%Y-%m-%d"), beginn)] = 0.0
            if tag.dayofweek < 5:
                plan[(tag.strftime("%Y-%m-%d"), beginn)] = rng.uniform(13, 17)
    for datum, beginn in AUSGEFALLENE_SCHICHTEN:
        plan[(datum, beginn)] = 0.0
    for datum, beginn in SONDERSCHICHTEN:
        plan[(datum, beginn)] = rng.uniform(13, 17)
    return plan


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    minuten = pd.date_range(START, periods=WOCHEN * 7 * 24 * 60, freq="min")
    tage = pd.date_range(START, periods=WOCHEN * 7, freq="D")

    # Hallentemperatur: Tagesgang plus langsame Schwankung von Tag zu Tag
    stunde = minuten.hour + minuten.minute / 60
    tagesgang = 1.0 * np.sin(2 * np.pi * (stunde - 9) / 24)
    tageswerte = np.cumsum(rng.normal(0, 0.3, len(tage)))
    tageswerte = tageswerte - tageswerte.mean()
    tag_nr = np.arange(len(minuten)) / (24 * 60)
    schwankung = np.interp(tag_nr, np.arange(len(tage)) + 0.5, tageswerte)
    halle = 20.0 + tagesgang + schwankung

    # Erwaermung im Betrieb, inklusive Verschleiss
    plan = schichtplan(tage, rng)
    erwaermung = np.zeros(len(minuten))
    datum_text = minuten.strftime("%Y-%m-%d")
    for beginn, ende in SCHICHTEN:
        in_schicht = (minuten.hour >= beginn) & (minuten.hour < ende)
        for i in np.flatnonzero(in_schicht & (minuten.minute == 0)):
            k = plan[(datum_text[i], beginn)]
            erwaermung[i:i + 60] = k
    verschleiss = VERSCHLEISS_K * tag_nr / tag_nr[-1]
    erwaermung = np.where(erwaermung > 0, erwaermung + verschleiss, 0.0)

    # Traegheit: Verzoegerung erster Ordnung im Minutentakt
    ziel = halle + erwaermung
    alpha = 1 - np.exp(-1 / ZEITKONSTANTE_MIN)
    temperatur = np.empty(len(minuten))
    temperatur[0] = ziel[0]
    for i in range(1, len(minuten)):
        temperatur[i] = temperatur[i - 1] + alpha * (ziel[i] - temperatur[i - 1])

    # Messung zur vollen Stunde
    volle_stunde = minuten.minute == 0
    messwerte = temperatur[volle_stunde] + rng.normal(0, 0.3, volle_stunde.sum())
    daten = pd.DataFrame({
        "Zeitpunkt": minuten[volle_stunde].strftime("%Y-%m-%d %H:%M"),
        "Lagertemperatur (C)": np.round(messwerte, 1),
    })
    return daten


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--out", default="../spindel_temperatur.csv")
    args = parser.parse_args()
    daten = erzeuge(args.seed)
    daten.to_csv(args.out, index=False)
    print(f"{len(daten)} Zeilen nach {args.out} geschrieben")


if __name__ == "__main__":
    main()
