"""
Generator fuer den Verlauf einer einzelnen Fraesspindel (Kapitel 12.3).

Am Wochenende 28./29. Maerz 2026 wurde das Lager der Spindel aus Kapitel 12.1
getauscht. Ab Montag, 30. Maerz, faehrt die Maschine an jedem Werktag zu
Beginn der Fruehschicht einen kurzen Testlauf bei 6000 Umdrehungen pro Minute.
Das Ueberwachungssystem zeichnet dabei ein Zeitfenster auf (wie in Kapitel
12.2: 0.05 s, 10000 Hz, 500 Messwerte) und speichert daraus Merkmale. Am Ende
der Fruehschicht speichert es ausserdem die Hallentemperatur, die Auslastung
der Schicht und die Lagertemperatur. An Feiertagen (Baden-Wuerttemberg) und am
Wochenende gibt es keine Werte.

Modell je Werktag:

  - Schwingung:     Signalmodell aus generate_spindel_schwingung.py. Rauschen
                    mit Standardabweichung 0.65 bis 0.75 m/s2, Restunwucht
                    0.2 m/s2 bei 100 Hz.
  - Lagerschaden:   Beginnt unbemerkt Ende Juli. Die Staerke der Stoesse
                    waechst immer schneller (proportional zu t^1.5 seit
                    Schadensbeginn) und schwankt von Tag zu Tag um etwa 8 %.
  - Stoerungen:     An zwei Tagen im Juni erschuettert ein Stoss von aussen
                    (z.B. Hallenkran) die Maschine waehrend des Testlaufs.
                    Das Maschinenbett schwingt kurz mit einer Eigenfrequenz
                    nahe 440 Hz aus.
  - Hallentemperatur: Bis in den Mai geheizt auf etwa 19.5 C, im Sommer bis
                    etwa 27.5 C (Ende Juli), Wetter von Tag zu Tag,
                    Hitzewelle im Juli (+4 K).
  - Lagertemperatur: Hallentemperatur + 0.16 K je Prozent Auslastung
                    + Reibungswaerme durch den Schaden (waechst mit dem
                    Quadrat der Stossstaerke) + Messrauschen 0.4 K.

Aufruf:
    python generate_spindel_verlauf.py --seed 1321 --out ../spindel_verlauf.csv
"""

import argparse

import numpy as np
import pandas as pd

ABTASTRATE = 10000
ANZAHL_WERTE = 500
DREHFREQUENZ = 100.0
UEBERROLLFREQUENZ = 440.0
EIGENFREQUENZ = 1200.0
ABKLINGZEIT = 0.2e-3
UEBERABTASTUNG = 4

START = "2026-03-30"            # Montag nach dem Lagerwechsel
ENDE = "2026-10-09"             # Freitag, danach wird das Lager getauscht
FEIERTAGE = ["2026-04-03", "2026-04-06", "2026-05-01", "2026-05-14",
             "2026-05-25", "2026-06-04"]
SCHADEN_BEGINN = "2026-07-22"
STAERKE_30_TAGE = 3.6           # Stossstaerke 30 Tage nach Schadensbeginn
EXPONENT = 1.5
STOERUNGEN = ["2026-06-11", "2026-06-24"]
STOERUNG_HOEHE = 1.2
HITZEWELLE = ("2026-07-13", "2026-07-24")
ERWAERMUNG_JE_PROZENT = 0.16
REIBUNG_K = 0.025               # Zusatzerwaermung = REIBUNG_K * Staerke**2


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


def tiefpass(signal_fein):
    spektrum = np.fft.rfft(signal_fein)
    frequenzen = np.fft.rfftfreq(len(signal_fein), d=1 / (UEBERABTASTUNG * ABTASTRATE))
    spektrum[frequenzen >= ABTASTRATE / 2] = 0
    gefiltert = np.fft.irfft(spektrum, n=len(signal_fein))
    return gefiltert[::UEBERABTASTUNG]


def stoerung(rng):
    """Stoss von aussen: Maschinenbett schwingt nahe 440 Hz kurz aus."""
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE
    zeitpunkt = rng.uniform(0.005, 0.02)
    frequenz = rng.uniform(435, 450)
    dt = t - zeitpunkt
    nach_stoss = dt >= 0
    signal = np.zeros(ANZAHL_WERTE)
    signal[nach_stoss] = (STOERUNG_HOEHE * np.exp(-dt[nach_stoss] / 8e-3)
                          * np.sin(2 * np.pi * frequenz * dt[nach_stoss]))
    return signal


def zeitfenster(staerke, gestoert, rng):
    t = np.arange(ANZAHL_WERTE) / ABTASTRATE
    signal = rng.normal(0, rng.uniform(0.65, 0.75), ANZAHL_WERTE)
    signal += 0.2 * np.sin(2 * np.pi * DREHFREQUENZ * t + rng.uniform(0, 2 * np.pi))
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
    return effektivwert, spitzenwert / effektivwert, spektrum.loc[100], spektrum.loc[440]


def hallentemperatur(tage, rng):
    """Halle wird bis in den Mai auf etwa 19.5 C geheizt, im Sommer wird sie warm."""
    tag_im_jahr = tage.dayofyear.to_numpy()
    jahresgang = 19.5 + 8.0 * np.exp(-((tag_im_jahr - 205) / 45) ** 2)
    wetter = np.zeros(len(tage))
    for i in range(1, len(tage)):
        wetter[i] = 0.7 * wetter[i - 1] + rng.normal(0, 1.0)
    hitze = np.zeros(len(tage))
    in_hitzewelle = (tage >= HITZEWELLE[0]) & (tage <= HITZEWELLE[1])
    hitze[in_hitzewelle] = 4.0
    return jahresgang + wetter + hitze


def erzeuge(seed):
    rng = np.random.default_rng(seed)
    alle_tage = pd.date_range(START, ENDE, freq="D")
    werktage = alle_tage[(alle_tage.dayofweek < 5) & ~alle_tage.isin(pd.to_datetime(FEIERTAGE))]

    halle = hallentemperatur(werktage, rng)
    auslastung = rng.uniform(60, 100, len(werktage))

    tage_seit_beginn = (werktage - pd.Timestamp(SCHADEN_BEGINN)).days.to_numpy()
    staerke = STAERKE_30_TAGE * (np.clip(tage_seit_beginn, 0, None) / 30) ** EXPONENT
    staerke = staerke * rng.lognormal(0, 0.08, len(werktage))

    zeilen = []
    for i, tag in enumerate(werktage):
        gestoert = tag.strftime("%Y-%m-%d") in STOERUNGEN
        signal = zeitfenster(staerke[i], gestoert, rng)
        effektivwert, scheitelfaktor, a100, a440 = merkmale(signal)
        reibung = REIBUNG_K * staerke[i] ** 2
        lager = halle[i] + ERWAERMUNG_JE_PROZENT * auslastung[i] + reibung + rng.normal(0, 0.4)
        zeilen.append({
            "Datum": tag.strftime("%Y-%m-%d"),
            "Tag": (tag - pd.Timestamp(START)).days,
            "Effektivwert (m/s2)": round(effektivwert, 3),
            "Scheitelfaktor": round(scheitelfaktor, 2),
            "Amplitude 100 Hz (m/s2)": round(float(a100), 3),
            "Amplitude 440 Hz (m/s2)": round(float(a440), 3),
            "Hallentemperatur (C)": round(halle[i], 1),
            "Auslastung (%)": int(round(auslastung[i])),
            "Lagertemperatur (C)": round(lager, 1),
        })
    return pd.DataFrame(zeilen)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, default=1321)
    parser.add_argument("--out", default="../spindel_verlauf.csv")
    args = parser.parse_args()
    daten = erzeuge(args.seed)
    daten.to_csv(args.out, index=False)
    print(f"{len(daten)} Zeilen nach {args.out} geschrieben")


if __name__ == "__main__":
    main()
