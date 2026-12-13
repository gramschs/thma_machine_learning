"""
Generator fuer die Umwaelzpumpe eines Freibads (Kapitel 12.4, Uebungen).

Eine Kreiselpumpe foerdert das Beckenwasser eines Freibads durch die Filter. Sie
laeuft seit dem Saisonstart am 1. Mai 2026 jeden Tag. Jeden Tag um 14 Uhr werden
die Lufttemperatur, der Foerderstrom und die Temperatur am Pumpenlager
gespeichert. Die Daten enden "heute", am Freitag, 31. Juli 2026. Die Saison
dauert bis zum 13. September.

Datei 1, freibadpumpe_verlauf.csv, eine Zeile je Tag:

  - Lufttemperatur: Jahresgang von etwa 17 C Anfang Mai bis 27 C Ende Juli,
                    Wetter von Tag zu Tag, Hitzewelle vom 19. bis 28. Juni.
  - Foerderstrom:   steigt mit der Zahl der Badegaeste, also bei warmem Wetter
                    und am Wochenende.
  - Lagertemperatur: 18 + 0.8 * Lufttemperatur + 0.04 * Foerderstrom
                    + Zusatzerwaermung durch den Lagerschaden + Messrauschen.
  - Lagerschaden:   Beginnt unbemerkt Anfang Juli, die Zusatzerwaermung waechst
                    proportional zu t^1.5, also immer schneller.

Datei 2, freibadpumpe_schwingung.csv, zwei Zeitfenster von 0.1 s mit einer
Abtastrate von 4000 Hz (400 Messwerte, Frequenzraster 10 Hz) bei
3000 Umdrehungen pro Minute. Messung 1 stammt vom Saisonstart, Messung 2 wurde
kurz nach dem Alarm aufgenommen:

  - Restunwucht bei der Drehfrequenz 50 Hz und Laufrad mit 6 Schaufeln bei
    300 Hz, in beiden Messungen gleich stark.
  - Messung 2 zusaetzlich: Stoesse mit der Ueberrollfrequenz 180 Hz, jeder
    Stoss regt eine kurze, stark gedaempfte Schwingung bei 500 Hz an. Ein
    Anti-Aliasing-Filter entfernt Anteile ab der halben Abtastrate.

Aufruf:
    python generate_freibadpumpe.py --seed 1309 --out-verlauf ../freibadpumpe_verlauf.csv --out-signal ../freibadpumpe_schwingung.csv
"""

import argparse

import numpy as np
import pandas as pd

START = "2026-05-01"            # Saisonstart (Freitag)
ENDE = "2026-07-31"             # "heute" (Freitag)
HITZEWELLE = ("2026-06-19", "2026-06-28")
SCHADEN_BEGINN = "2026-07-03"
ERWAERMUNG_28_TAGE = 4.2        # Zusatzerwaermung in K am 31. Juli
EXPONENT = 1.5
RAUSCHEN_LAGER = 0.5

ABTASTRATE = 4000
ANZAHL_WERTE = 400
DREHFREQUENZ = 50.0
ANZAHL_SCHAUFELN = 6
UEBERROLLFREQUENZ = 180.0
EIGENFREQUENZ = 500.0
ABKLINGZEIT = 0.5e-3
STOSS_STAERKE = 4.0
UEBERABTASTUNG = 4


def erzeuge_verlauf(rng):
    tage = pd.date_range(START, ENDE, freq="D")
    nummer = np.arange(len(tage))

    jahresgang = 17.0 + 10.0 * nummer / (len(tage) - 1)
    wetter = np.zeros(len(tage))
    wetter[0] = rng.normal(0, 2.5)
    for i in range(1, len(tage)):
        wetter[i] = 0.6 * wetter[i - 1] + rng.normal(0, 2.0)
    hitze = np.zeros(len(tage))
    hitze[(tage >= HITZEWELLE[0]) & (tage <= HITZEWELLE[1])] = 10.0
    luft = np.round(jahresgang + wetter + hitze, 1)

    wochenende = (tage.dayofweek >= 5).astype(int)
    foerderstrom = 220 + 6.0 * luft + 40 * wochenende + rng.normal(0, 20, len(tage))
    foerderstrom = np.round(foerderstrom).astype(int)

    tage_seit_beginn = np.clip((tage - pd.Timestamp(SCHADEN_BEGINN)).days.to_numpy(), 0, None)
    erwaermung = ERWAERMUNG_28_TAGE * (tage_seit_beginn / 28) ** EXPONENT

    lager = (18 + 0.8 * luft + 0.04 * foerderstrom + erwaermung
             + rng.normal(0, RAUSCHEN_LAGER, len(tage)))

    return pd.DataFrame({
        "Datum": tage.strftime("%Y-%m-%d"),
        "Tag": nummer,
        "Lufttemperatur (C)": luft,
        "Foerderstrom (m3/h)": foerderstrom,
        "Lagertemperatur (C)": np.round(lager, 1),
    })


def stoesse(rng):
    """Stoesse eines Lagerschadens mit Anti-Aliasing-Filter (wie in 12.2)."""
    t_fein = np.arange(UEBERABTASTUNG * ANZAHL_WERTE) / (UEBERABTASTUNG * ABTASTRATE)
    stoss_signal = np.zeros(len(t_fein))
    erster_stoss = rng.uniform(0, 1 / UEBERROLLFREQUENZ)
    stosszeiten = np.arange(erster_stoss - 2 / UEBERROLLFREQUENZ, t_fein[-1], 1 / UEBERROLLFREQUENZ)
    for zeitpunkt in stosszeiten:
        dt = t_fein - zeitpunkt
        nach_stoss = dt >= 0
        hoehe = STOSS_STAERKE * rng.uniform(0.8, 1.2)
        stoss_signal[nach_stoss] += (hoehe * np.exp(-dt[nach_stoss] / ABKLINGZEIT)
                                     * np.cos(2 * np.pi * EIGENFREQUENZ * dt[nach_stoss]))
    spektrum = np.fft.rfft(stoss_signal)
    frequenzen = np.fft.rfftfreq(len(t_fein), d=1 / (UEBERABTASTUNG * ABTASTRATE))
    spektrum[frequenzen >= ABTASTRATE / 2] = 0
    gefiltert = np.fft.irfft(spektrum, n=len(t_fein))
    return gefiltert[::UEBERABTASTUNG]


def zeitfenster(beschaedigt, rng):
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE
    signal = rng.normal(0, 0.35, ANZAHL_WERTE)
    signal += 0.35 * np.sin(2 * np.pi * DREHFREQUENZ * t + rng.uniform(0, 2 * np.pi))
    signal += 0.50 * np.sin(2 * np.pi * ANZAHL_SCHAUFELN * DREHFREQUENZ * t + rng.uniform(0, 2 * np.pi))
    if beschaedigt:
        signal += stoesse(rng)
    signal = signal - signal.mean()
    return np.round(signal, 2)


def erzeuge_signal(rng):
    zeit = np.round(np.arange(ANZAHL_WERTE) / ABTASTRATE, 5)
    teile = []
    for nummer, beschaedigt in [(1, False), (2, True)]:
        teile.append(pd.DataFrame({
            "Messung": nummer,
            "Zeit (s)": zeit,
            "Beschleunigung (m/s2)": zeitfenster(beschaedigt, rng),
        }))
    return pd.concat(teile, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1309)
    parser.add_argument("--out-verlauf", default="../freibadpumpe_verlauf.csv")
    parser.add_argument("--out-signal", default="../freibadpumpe_schwingung.csv")
    args = parser.parse_args()
    verlauf = erzeuge_verlauf(np.random.default_rng(args.seed))
    signal = erzeuge_signal(np.random.default_rng(args.seed + 1))
    verlauf.to_csv(args.out_verlauf, index=False)
    signal.to_csv(args.out_signal, index=False)
    print(f"{len(verlauf)} Zeilen nach {args.out_verlauf} geschrieben")
    print(f"{len(signal)} Zeilen nach {args.out_signal} geschrieben")


if __name__ == "__main__":
    main()
