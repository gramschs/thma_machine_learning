"""
Generator fuer den Verlauf eines einzelnen Druckkopf-Luefters (Kapitel 12.3, Mini-Uebungen).

Am Sonntag, 1. Maerz 2026, bekommt ein Drucker der 3D-Druckfarm einen neuen
Druckkopf-Luefter. Die Druckfarm laeuft jeden Tag. Vor dem ersten Druckauftrag
des Tages laesst der Drucker den Luefter kurz laufen. Der Beschleunigungssensor
am Druckkopf zeichnet dabei ein Zeitfenster auf (wie in Kapitel 12.2: 0.05 s,
8000 Hz, 400 Messwerte), daraus werden Merkmale berechnet. Ausserdem speichert
der Drucker fuer jeden Tag die mittlere Raumtemperatur, die mittlere
Drucktemperatur (Duese) und die mittlere Temperatur am Kuehlkoerper des
Druckkopfs, den der Luefter kuehlt.

Modell je Tag:

  - Schwingung:     Signalmodell aus generate_3ddruck_luefter.py. Rauschen
                    0.20 bis 0.26 m/s2, Fluegel 840 Hz (0.22 m/s2),
                    Restunwucht 120 Hz (0.06 m/s2).
  - Lagerschaden:   Beginnt unbemerkt um den 20. Mai, Stossstaerke waechst
                    proportional zu t^1.5 und schwankt von Tag zu Tag um 8 %.
  - Stoerung:       An einem Tag im April stoesst jemand an den Drucker, der
                    Rahmen schwingt kurz nahe 340 Hz aus.
  - Raumtemperatur: Bis Anfang Mai geheizt auf etwa 21 C, im Sommer waermer,
                    warme Tage Mitte Mai, Wetter von Tag zu Tag.
  - Drucktemperatur: Mittel der Druckauftraege des Tages, 200 bis 250 C.
  - Kuehlkoerper:   Raumtemperatur + 0.09 * (Drucktemperatur - Raumtemperatur)
                    + Zusatzerwaermung, weil der beschaedigte Luefter
                    langsamer dreht (waechst mit dem Quadrat der
                    Stossstaerke) + Messrauschen 0.3 K.

Aufruf:
    python generate_3ddruck_luefter_verlauf.py --seed 1290 --out ../3ddruck_luefter_verlauf.csv
"""

import argparse

import numpy as np
import pandas as pd

ABTASTRATE = 8000
ANZAHL_WERTE = 400
DREHFREQUENZ = 120.0
ANZAHL_FLUEGEL = 7
UEBERROLLFREQUENZ = 340.0
EIGENFREQUENZ = 1000.0
ABKLINGZEIT = 0.25e-3
UEBERABTASTUNG = 4

START = "2026-03-02"            # erster Tag mit neuem Luefter (Montag)
ENDE = "2026-07-19"             # Sonntag, danach wird der Luefter getauscht
SCHADEN_BEGINN = "2026-05-20"
STAERKE_30_TAGE = 1.6           # Stossstaerke 30 Tage nach Schadensbeginn
EXPONENT = 1.5
STOERUNGEN = ["2026-04-23"]
STOERUNG_HOEHE = 1.0
WARME_TAGE = ("2026-05-11", "2026-05-17")
KUEHLKOERPER_ANTEIL = 0.09
REIBUNG_K = 0.2                 # Zusatzerwaermung = REIBUNG_K * Staerke**2


def tiefpass(signal_fein):
    spektrum = np.fft.rfft(signal_fein)
    frequenzen = np.fft.rfftfreq(len(signal_fein), d=1 / (UEBERABTASTUNG * ABTASTRATE))
    spektrum[frequenzen >= ABTASTRATE / 2] = 0
    gefiltert = np.fft.irfft(spektrum, n=len(signal_fein))
    return gefiltert[::UEBERABTASTUNG]


def stoesse(staerke, rng):
    """Stoesse eines Lagerschadens mit Anti-Aliasing-Filter (wie in 12.2)."""
    t_fein = np.arange(UEBERABTASTUNG * ANZAHL_WERTE) / (UEBERABTASTUNG * ABTASTRATE)
    stoss_signal = np.zeros(len(t_fein))
    erster_stoss = rng.uniform(0, 1 / UEBERROLLFREQUENZ)
    stosszeiten = np.arange(erster_stoss - 2 / UEBERROLLFREQUENZ, t_fein[-1], 1 / UEBERROLLFREQUENZ)
    for zeitpunkt in stosszeiten:
        dt = t_fein - zeitpunkt
        nach_stoss = dt >= 0
        hoehe = staerke * rng.uniform(0.8, 1.2)
        stoss_signal[nach_stoss] += (hoehe * np.exp(-dt[nach_stoss] / ABKLINGZEIT)
                                     * np.cos(2 * np.pi * EIGENFREQUENZ * dt[nach_stoss]))
    return tiefpass(stoss_signal)


def stoerung(rng):
    """Stoss gegen den Drucker: Rahmen schwingt nahe 340 Hz kurz aus."""
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE
    zeitpunkt = rng.uniform(0.005, 0.02)
    frequenz = rng.uniform(335, 350)
    dt = t - zeitpunkt
    nach_stoss = dt >= 0
    signal = np.zeros(ANZAHL_WERTE)
    signal[nach_stoss] = (STOERUNG_HOEHE * np.exp(-dt[nach_stoss] / 8e-3)
                          * np.sin(2 * np.pi * frequenz * dt[nach_stoss]))
    return signal


def zeitfenster(staerke, gestoert, rng):
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE
    signal = rng.normal(0, rng.uniform(0.20, 0.26), ANZAHL_WERTE)
    signal += 0.22 * np.sin(2 * np.pi * ANZAHL_FLUEGEL * DREHFREQUENZ * t + rng.uniform(0, 2 * np.pi))
    signal += 0.06 * np.sin(2 * np.pi * DREHFREQUENZ * t + rng.uniform(0, 2 * np.pi))
    if staerke > 0:
        signal += stoesse(staerke, rng)
    if gestoert:
        signal += stoerung(rng)
    signal = signal - signal.mean()
    return np.round(signal, 2)


def merkmale(signal):
    effektivwert = signal.std(ddof=1)
    spitzenwert = np.abs(signal).max()
    amplituden = np.abs(np.fft.rfft(signal)) * 2 / ANZAHL_WERTE
    frequenzen = np.fft.rfftfreq(ANZAHL_WERTE, d=1 / ABTASTRATE)
    spektrum = pd.Series(amplituden, index=frequenzen)
    return effektivwert, spitzenwert / effektivwert, spektrum.loc[120], spektrum.loc[340]


def raumtemperatur(tage, rng):
    tag_im_jahr = tage.dayofyear.to_numpy()
    jahresgang = 21.0 + 5.0 * np.exp(-((tag_im_jahr - 200) / 45) ** 2)
    wetter = np.zeros(len(tage))
    for i in range(1, len(tage)):
        wetter[i] = 0.7 * wetter[i - 1] + rng.normal(0, 0.7)
    warm = np.zeros(len(tage))
    warm[(tage >= WARME_TAGE[0]) & (tage <= WARME_TAGE[1])] = 5.0
    return jahresgang + wetter + warm


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    tage = pd.date_range(START, ENDE, freq="D")

    raum = raumtemperatur(tage, rng)
    druck = rng.uniform(200, 250, len(tage))

    tage_seit_beginn = (tage - pd.Timestamp(SCHADEN_BEGINN)).days.to_numpy()
    staerke = STAERKE_30_TAGE * (np.clip(tage_seit_beginn, 0, None) / 30) ** EXPONENT
    staerke = staerke * rng.lognormal(0, 0.08, len(tage))

    zeilen = []
    for i, tag in enumerate(tage):
        gestoert = tag.strftime("%Y-%m-%d") in STOERUNGEN
        signal = zeitfenster(staerke[i], gestoert, rng)
        effektivwert, scheitelfaktor, a120, a340 = merkmale(signal)
        kuehlkoerper = (raum[i] + KUEHLKOERPER_ANTEIL * (druck[i] - raum[i])
                        + REIBUNG_K * staerke[i] ** 2 + rng.normal(0, 0.3))
        zeilen.append({
            "Datum": tag.strftime("%Y-%m-%d"),
            "Tag": (tag - pd.Timestamp(START)).days,
            "Effektivwert (m/s2)": round(effektivwert, 3),
            "Scheitelfaktor": round(scheitelfaktor, 2),
            "Amplitude 120 Hz (m/s2)": round(float(a120), 3),
            "Amplitude 340 Hz (m/s2)": round(float(a340), 3),
            "Raumtemperatur (C)": round(raum[i], 1),
            "Drucktemperatur (C)": int(round(druck[i])),
            "Kuehlkoerpertemperatur (C)": round(kuehlkoerper, 1),
        })
    return pd.DataFrame(zeilen)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1290)
    parser.add_argument("--out", default="../3ddruck_luefter_verlauf.csv")
    args = parser.parse_args()
    daten = erzeuge(args.seed)
    daten.to_csv(args.out, index=False)
    print(f"{len(daten)} Zeilen nach {args.out} geschrieben")


if __name__ == "__main__":
    main()
