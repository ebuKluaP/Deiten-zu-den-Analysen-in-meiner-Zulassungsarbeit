# Hier wird die Übereinstimmung der Codierungen auf Basis der Zeitstichprobe analysiert

import os
import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.metrics import cohen_kappa_score
import seaborn as sns
from datetime import datetime
from itertools import product
import numpy as np
from irrCAC.table import CAC
from irrCAC.benchmark import Benchmark

################################################
#----------------------------------------------#
# (1) Vorbereitungen für die folgende Analyse  #
#----------------------------------------------#

# Pfade setzen
basis_pfad = os.path.abspath(os.path.dirname(__file__))
dataframe_pfad = os.path.join(basis_pfad, "Parquet_Dateien_Reliabilitätsprüfung", "gesamt_dataframe.parquet")
latex_pfad = os.path.join(basis_pfad, "LaTex_Dateien_Reliabilitätsprüfung")

# Sicherstellen, dass der Ordner zum speichern der LaTex Dateien existiert
os.makedirs(latex_pfad, exist_ok=True)

# DataFrame laden
df = pd.read_parquet(dataframe_pfad)

# Zeilen, die nur NaN Werte entahlten, entfernen
relevante_cols = [
    "Event ID", "TS-start", "TS-end", "TS-segment",
    "ES-start", "ES-end", "SP - Code", "ELU - Code",
    "ILU - Code", "SM - Code"
]

df = df.dropna(subset=relevante_cols, how="all")

# Dateikern Extrahieren, damit z.B. S322_1_LH_neu und C2_S322_1 als Codierung der gleichen Datei erkannt werden
def extrahiere_dateikern(dateiname):
    match = re.search(r"S\d{3}_\d", dateiname)
    return match.group(0) if match else None

df["Dateiname"] = df["Dateiname"].apply(extrahiere_dateikern)

# Sicherstellen, dass alle verwendeten Dateien von beiden Kodierenden codiert wurden
valid_files = (
    df.groupby("Dateiname")["Codiert von"]
      .nunique()
      .loc[lambda x: x > 1]    # nur Dateinamen mit mehr als 1 Codierer
      .index
)

df = df[df["Dateiname"].isin(valid_files)].reset_index(drop=True)

############################################################
#----------------------------------------------------------#
# (2) Einfache Analyse der Inter-Kodierer-Übereinstimmung  #
#----------------------------------------------------------#

# Hilfsfunktion
# Bereinigt das 'est' Dictionary, dass bei der Berechnung der Reliabilitätskoeffizienten entsteht und alle relevanten statistischen
# Kennzahlen beinhalten, damit dieses in eine LaTex-Tabelle umgewandelt werden kannn.
def clean_est_dict(est_dict):
    clean = {}

    for key, value in est_dict.items():

        # 1-Element-Numpy-Array -> float
        if isinstance(value, np.ndarray) and value.size == 1:
            clean[key] = value.item()

        # Konfidenzintervall: Tuple aus zwei Arrays
        elif (
            isinstance(value, tuple)
            and len(value) == 2
            and all(isinstance(v, np.ndarray) and v.size == 1 for v in value)
        ):
            clean[key] = (value[0].item(), value[1].item())

        else:
            clean[key] = value

    return clean

#-------------------------------------------------------------------------------------#
# (2.1) Analyse der Übereinstimmung auf der Ebene "Initiator der Lernumgebung" (ILU)  #
#-------------------------------------------------------------------------------------#

# nur die hier relevanten Spalten auswählen
df_ilu = df[["Dateiname", "TS-start", "TS-end", "Codiert von", "ILU - Code"]]

#--- Kreuztabelle für ILU erstellen --------------------------------------------------#   

# Erzeugt eine Tabelle in der jedem Zeitslot der ILU-Code der beiden Kodierenden zugeordnet ist   
# und ersetzt alle NaN Werte mit 0.0 dies wird gemacht, da davon ausgegangen werden kann, dass wenn ein NaN Wert vorkommt der Kodierer
# kein Event wargenommen hat.        
wide_ilu = (
    df_ilu
    .pivot_table(
        index=["Dateiname", "TS-start", "TS-end"],
        columns="Codiert von",
        values="ILU - Code",
        aggfunc="first"   # oder z.B. "mode", "max", je nachdem
    )
    .rename(columns={1: "ILU_1", 2: "ILU_2"})
    .fillna(0.0)
)
#anzahl = wide_ilu[["ILU_1", "ILU_2"]].notna().all(axis=1).sum()
#print(anzahl)

print(f"Anzahl der für ILU betrachteten Events: {len(wide_ilu)}")

# Kreuztabelle erzeugen
ilu_crosstab = pd.crosstab(wide_ilu["ILU_1"], wide_ilu["ILU_2"])

# Kreuztabelle als LaTex-Tabelle speichern
ilu_crosstab.to_latex(os.path.join(latex_pfad, "kreuztabelle_ilu.tex"))


#--- Gwets AC1 berechnen -------------------------------------------------------------#

# Um die verschiedenen Reliabilitätskoeffizienten anhand der Kreuztabelle zu berechnen,
# muss zunächst ein CAC-Objekt initialisiert werden.
# Durch die Initialisierung des Objekts enthält es Informationen über die Subjekte, Kategorien und Gewichte.
cac_ilu = CAC(ilu_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_ilu = cac_ilu.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_ilu_stat = pd.DataFrame([clean_est_dict(gwet_ilu["est"])])
# Speichert den Dataframe als LaTex-Tabelle
gwet_ilu_stat.to_latex(os.path.join(latex_pfad, "statwerte_gwet_ilu.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_ilu = Benchmark(gwet_ilu["est"]["coefficient_value"], gwet_ilu["est"]["se"].item())

altman_ilu = benchmark_ilu.altman()
altman_ilu_interp = pd.DataFrame(altman_ilu)
altman_ilu_interp.to_latex(os.path.join(latex_pfad, "benchmark_gwet_ilu.tex"), index=False)

# --- Analyse des ILU wobei nur die Events betrachtet werden, in denen der/die Studierende spricht-------------------------------------------#

# Ausprobieren was passiert wenn alle "Niemand" Entscheidungen entfernt werden, also der Fokus nicht mehr auf gab es ein Event oder nicht
# liegt, sondern tatsächlich darauf, wer hat dieses ausgelöst.

# Entferne alle Zeilen, in den "Niemand" als Initiator Codiert wurde
wide_ilu_ohne_niemand = wide_ilu[(wide_ilu["ILU_1"] != 0) & (wide_ilu["ILU_2"] != 0)]

anzahl = wide_ilu_ohne_niemand[["ILU_1", "ILU_2"]].notna().all(axis=1).sum()

print(f"Anzahl der für ILU_ohne_niemand betrachteten Events: {anzahl}")

# Kreuztabelle erzeugen
ilu_crosstab_ohne_niemand = pd.crosstab(wide_ilu_ohne_niemand["ILU_1"], wide_ilu_ohne_niemand["ILU_2"])

# Kreuztabelle als LaTex-Tabelle speichern
ilu_crosstab_ohne_niemand.to_latex(os.path.join(latex_pfad, "kreuztabelle_ilu_ohne_niemand.tex"))
cac_ilu_ohne_niemand = CAC(ilu_crosstab_ohne_niemand)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_ilu_ohne_niemand = cac_ilu_ohne_niemand.gwet()
# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_ilu_ohne_niemand_stat = pd.DataFrame([clean_est_dict(gwet_ilu_ohne_niemand["est"])])
# Speichert den Dataframe als LaTex-Tabelle
gwet_ilu_ohne_niemand_stat.to_latex(os.path.join(latex_pfad, "statwerte_gwet_ilu_ohne_niemand.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_ilu_ohne_niemand = Benchmark(gwet_ilu_ohne_niemand["est"]["coefficient_value"], gwet_ilu_ohne_niemand["est"]["se"].item())

altman_ilu_ohne_niemand = benchmark_ilu_ohne_niemand.altman()
altman_ilu_ohne_niemand_interp = pd.DataFrame(altman_ilu_ohne_niemand)
altman_ilu_ohne_niemand_interp.to_latex(os.path.join(latex_pfad, "benchmark_gwet_ilu_ohne_niemand.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (2.2) Analyse der Übereinstimmung auf der Ebene "Adressat" (AD)                     #
#-------------------------------------------------------------------------------------#

# Alle Zeilen mit ILU-Code 0 oder NaN entfernen, da bei diesen der AD automatisch niemand ist und keine aktive Kodierentscheidung getroffen wird
keys = ["Dateiname", "TS-start", "TS-end"]

# 1. Unique Events aus wide_ilu_ohne_niemand holen
events_to_keep = wide_ilu_ohne_niemand.reset_index()[keys].drop_duplicates()

# 2. Long-Format df auf genau diese Events filtern
df_kept = df.merge(events_to_keep, on=keys, how="inner")

# nur die hier relevanten Spalten auswählen
df_ad = df_kept[["Dateiname", "TS-start", "TS-end", "Codiert von", "SP - Code"]]

#--- Kreuztabelle für AD erstellen ---------------------------------------------------#   

# Erzeugt eine Tabelle in der jedem Zeitslot der SP-Code der beiden Kodierenden zugeordnet ist          
wide_ad = (
    df_kept
    .pivot_table(
        index=["Dateiname", "TS-start", "TS-end"],
        columns="Codiert von",
        values="SP - Code",
        aggfunc="first"  
    )
    .rename(columns={1: "AD_1", 2: "AD_2"})
    .fillna(0.0)
)
anzahl = wide_ad[["AD_1", "AD_2"]].notna().all(axis=1).sum()

print(f"Anzahl der für AD betrachteten Events: {anzahl}")
print(f"Stimmen die Events von wide_ilu_ohne_niemand mit denen von wide_ad überein: {wide_ilu_ohne_niemand.index.equals(wide_ad.index)}")

# Kreuztabelle erzeugen
ad_crosstab = pd.crosstab(wide_ad["AD_1"], wide_ad["AD_2"])

# Kreuztabelle als LaTex-Tabelle speichern
ad_crosstab.to_latex(os.path.join(latex_pfad, "kreuztabelle_ad.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_ad = CAC(ad_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_ad = cac_ad.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_ad_stat = pd.DataFrame([clean_est_dict(gwet_ad["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_ad_stat.to_latex(os.path.join(latex_pfad, "statwerte_gwet_ad.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_ad = Benchmark(gwet_ad["est"]["coefficient_value"], gwet_ad["est"]["se"].item())

altman_ad = benchmark_ad.altman()
altman_ad_interp = pd.DataFrame(altman_ad)
altman_ad_interp.to_latex(os.path.join(latex_pfad, "benchmark_gwet_ad.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (2.3) Analyse der Übereinstimmung auf der Ebene "Ebene der Lernunterstützung" (ELU) #
#-------------------------------------------------------------------------------------#

# nur die hier relevanten Spalten auswählen
df_elu = df_kept[["Dateiname", "TS-start", "TS-end", "Codiert von", "ELU - Code"]]

# Es wurde der ELU - Code 0 vergeben obwohl ein Initiator vorhanden war
df_elu_null = df_elu[df_elu["ELU - Code"] == 0]
print(f"Anzahl der vergebenen ELU - Codes 0 obwohl ein Initiator vorhanden war: {len(df_elu_null)}")

# Diese Vorkommen entfernen
df_elu = df_elu[df_elu["ELU - Code"] != 0]

#--- Kreuztabelle für AD erstellen ---------------------------------------------------#   

# Erzeugt eine Tabelle in der jedem Zeitslot der SP-Code der beiden Kodierenden zugeordnet ist          
wide_elu = (
    df_elu
    .pivot_table(
        index=["Dateiname", "TS-start", "TS-end"],
        columns="Codiert von",
        values="ELU - Code",
        aggfunc="first"  
    )
    .rename(columns={1: "ELU_1", 2: "ELU_2"})
)
anzahl = wide_elu[["ELU_1", "ELU_2"]].notna().all(axis=1).sum()

print(f"Anzahl der für ELU betrachteten Events: {anzahl}")
print(f"Stimmen die Events von wide_ilu_ohne_niemand mit denen von wide_elu überein: {wide_ilu_ohne_niemand.index.equals(wide_elu.index)}")

# Kreuztabelle erzeugen
elu_crosstab = pd.crosstab(wide_elu["ELU_1"], wide_elu["ELU_2"])

# Kreuztabelle als LaTex-Tabelle speichern
elu_crosstab.to_latex(os.path.join(latex_pfad, "kreuztabelle_elu.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_elu = CAC(elu_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_elu = cac_elu.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_elu_stat = pd.DataFrame([clean_est_dict(gwet_elu["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_elu_stat.to_latex(os.path.join(latex_pfad, "statwerte_gwet_elu.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_elu = Benchmark(gwet_elu["est"]["coefficient_value"], gwet_elu["est"]["se"].item())

altman_elu = benchmark_elu.altman()
altman_elu_interp = pd.DataFrame(altman_elu)
altman_elu_interp.to_latex(os.path.join(latex_pfad, "benchmark_gwet_elu.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (2.4) Analyse der Übereinstimmung auf der Ebene "Scaffolding Move" (SM)             #
#-------------------------------------------------------------------------------------#

df_sm = df_kept[(df_kept["ELU - Code"] != 0) & (df_kept["ELU - Code"] != 5) & (df_kept["ELU - Code"] != 6) & (df_kept["ELU - Code"] != 100)]

# Es wurde der ELU - Code 0 vergeben obwohl ein Initiator vorhanden war
df_sm_null = df_sm[df_sm["SM - Code"] == 0]

print(f"Anzahl der vergebenen SM - Codes 0 obwohl eine Ebene der Lernunterstützung vorhanden war: {len(df_sm_null)}")

df_sm = df_sm[df_sm["SM - Code"] != 0]

# nur die hier relevanten Spalten auswählen
df_sm = df_sm[["Dateiname", "TS-start", "TS-end", "Codiert von", "SM - Code"]]

#--- Kreuztabelle für AD erstellen ---------------------------------------------------#   

# Erzeugt eine Tabelle in der jedem Zeitslot der SP-Code der beiden Kodierenden zugeordnet ist          
wide_sm = (
    df_sm
    .pivot_table(
        index=["Dateiname", "TS-start", "TS-end"],
        columns="Codiert von",
        values="SM - Code",
        aggfunc="first"  
    )
    .rename(columns={1: "SM_1", 2: "SM_2"})
)

anzahl = wide_sm[["SM_1", "SM_2"]].notna().all(axis=1).sum()

print(f"Anzahl der für SM betrachteten Events: {anzahl}")
print(f"Stimmen die Events von wide_ilu_ohne_niemand mit denen von wide_sm überein: {wide_ilu_ohne_niemand.index.equals(wide_sm.index)}")

# Kreuztabelle erzeugen
sm_crosstab = pd.crosstab(wide_sm["SM_1"], wide_sm["SM_2"])

# Sicherstellen, dass die Anzahl der Spalten und Reihen identisch ist
# Muss gemacht werden, da ein Codierer nie den SM - Code 6 vergeben hat
all_codes = [1, 2, 3, 4, 5, 6, 100]
sm_crosstab = sm_crosstab.reindex(index=all_codes, columns=all_codes, fill_value=0)

# Kreuztabelle als LaTex-Tabelle speichern
sm_crosstab.to_latex(os.path.join(latex_pfad, "kreuztabelle_sm.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_sm = CAC(sm_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_sm = cac_sm.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_sm_stat = pd.DataFrame([clean_est_dict(gwet_sm["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_sm_stat.to_latex(os.path.join(latex_pfad, "statwerte_gwet_sm.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_sm = Benchmark(gwet_sm["est"]["coefficient_value"], gwet_sm["est"]["se"].item())

altman_sm = benchmark_sm.altman()
altman_sm_interp = pd.DataFrame(altman_sm)
altman_sm_interp.to_latex(os.path.join(latex_pfad, "benchmark_gwet_sm.tex"), index=False)