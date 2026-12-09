"""
Generator fuer den taeglichen Stromverbrauch einer 3D-Druckfarm (Kapitel 12.1).

Die Mini-Uebungen in Kapitel 12.1 ueben Trend, Saisonalitaet und
Autokorrelation an einer Zeitreihe mit Tageswerten. Die Periode ist hier eine
Woche (7 Tage), waehrend der Fliesstext stuendliche Werte mit Tages- und
Wochenrhythmus verwendet. So muessen die Studierenden die Fenster- und
Verschiebungslaengen selbst uebertragen.

Modell:

  - Wachstum:   Die Farm wird nach und nach um weitere Drucker erweitert. Der
                Verbrauch an einem Werktag steigt dadurch linear von etwa 120
                auf etwa 185 kWh.
  - Wochengang: Montag bis Freitag volle Auslastung, samstags 60 %, sonntags
                45 % (es laufen nur lange Druckauftraege weiter).
  - Rest:       zufaellige Schwankung (Standardabweichung 6 kWh) und ein paar
                Tage mit Wartung (Verbrauch 30 % niedriger).

Aufruf:
    python generate_3ddruck_stromverbrauch.py --seed 1202 --out ../3ddruck_stromverbrauch.csv
"""

import argparse

import numpy as np
import pandas as pd

START = "2026-02-02"  # ein Montag
WOCHEN = 26
WERKTAG_START_KWH = 120.0
WERKTAG_ENDE_KWH = 185.0
FAKTOR_WOCHENTAG = [1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.45]
WARTUNGSTAGE = ["2026-03-03", "2026-04-23", "2026-06-08", "2026-07-17"]


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    tage = pd.date_range(START, periods=WOCHEN * 7, freq="D")
    basis = np.linspace(WERKTAG_START_KWH, WERKTAG_ENDE_KWH, len(tage))
    faktor = np.array(FAKTOR_WOCHENTAG)[tage.dayofweek]
    wartung = np.where(tage.strftime("%Y-%m-%d").isin(WARTUNGSTAGE), 0.7, 1.0)
    verbrauch = basis * faktor * wartung + rng.normal(0, 6, len(tage))
    daten = pd.DataFrame({
        "Datum": tage.strftime("%Y-%m-%d"),
        "Stromverbrauch (kWh)": np.round(verbrauch, 1),
    })
    return daten


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1202)
    parser.add_argument("--out", default="../3ddruck_stromverbrauch.csv")
    args = parser.parse_args()
    daten = erzeuge(args.seed)
    daten.to_csv(args.out, index=False)
    print(f"{len(daten)} Zeilen nach {args.out} geschrieben")


if __name__ == "__main__":
    main()
