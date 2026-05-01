# Hier wird die Übereinstimmung der Codierungen auf Basis der Ereignisstichprobe analysiert 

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

# Events gruppieren für aufeinanderfolgende Zeilen mit gleicher Datei, Coder, Event ID
grp = (
    (df["Dateiname"].ne(df["Dateiname"].shift())) |
    (df["Codiert von"].ne(df["Codiert von"].shift())) |
    (df["Event ID"].ne(df["Event ID"].shift()))
).cumsum()

agg_df = (
    df.groupby(grp).agg({
        "Event ID": "first",
        "TS-start": "first",
        "TS-end": "last",
        "TS-segment": "sum",
        "ES-start": "first",
        "ES-end": "last",
        "SP - Code": "first",
        "ELU - Code": "first",
        "ILU - Code": "first",
        "SM - Code": "first",
        "Dateiname": "first",
        "Codiert von": "first"
    })
    .reset_index(drop=True)
    .dropna()
)

# ES-start & ES-end von Strings zu timedeltas um vernünftig damit weiterarbeiten zu können
agg_df["ES-start"] = pd.to_timedelta(agg_df["ES-start"], errors="coerce")
agg_df["ES-end"]   = pd.to_timedelta(agg_df["ES-end"],   errors="coerce")

##################################################################################################
#------------------------------------------------------------------------------------------------#
# (2) Bereinigung der Daten um die Inter-Kodierer-Reliabilität                                   #
#     in überlappenden, zeitaufgelösten und simultanen Daten zu berechnen                        #
#------------------------------------------------------------------------------------------------#

# -------------------------------------------------------------#
# (2.1) Zeitintervalldiskretisierung der gemeinsamen Matrix    #
#--------------------------------------------------------------#

def transform_group(g):
    # 0) Nur die Start- und Endzeitpunkte verwenden
    m = g[["ES-start", "ES-end"]].dropna().to_numpy()

    # 1) Reshape the time matrix into linear matrix
    flat = m.ravel()

    # 2) Sort the time data into ascending order
    sort = np.sort(flat)
    
    # 3) Delete the repeating time values
    grenzen = np.unique(sort)

    # 5) Reshape the matrix into n*2
    #    auf benachbarte Paare abbilden:
    #    [0,1,5,6,7,8,10] → [[0,1],[1,5],[5,6],[6,7],[7,8],[8,10]]
    new_m = np.column_stack([grenzen[:-1], grenzen[1:]])

    # Als DataFrame zurückgeben (Indizes bleiben über groupby erhalten)
    return pd.DataFrame(new_m, columns=["ES-start-neu", "ES-end-neu"])

# Auf jeden Dateiname anwenden
non_overlapping_time_intervals = (
    agg_df
    .groupby("Dateiname")[["ES-start", "ES-end"]]  # <- nur diese Spalten an apply geben
    .apply(transform_group)
)

#--------------------------------------------------------------#
# (2.2) Den neuen Zeitintervallen die passenden Codes zuordnen #
#--------------------------------------------------------------#
agreement_matrix = non_overlapping_time_intervals.reset_index().rename(columns={"level_1": "segment"})

codes_cols = ["ILU - Code", "SP - Code", "ELU - Code", "SM - Code"]
coders = agg_df["Codiert von"].unique()

# Default: überall 0 für jeden Kodierer
for coder in coders:
    for c in codes_cols:
        agreement_matrix[f"{c} (Coder {coder})"] = 0

# Codes zuordnen
for coder in coders:
    df_coder = agg_df[agg_df["Codiert von"] == coder]

    # pro Datei arbeiten
    for dateiname, df_coder_file in df_coder.groupby("Dateiname"):

        seg_mask = agreement_matrix["Dateiname"] == dateiname
        seg_file = agreement_matrix.loc[seg_mask, ["ES-start-neu", "ES-end-neu"]]

        # jede Codierzeile dieses Kodierers / dieser Datei
        for _, row in df_coder_file.iterrows():
            # Segmente finden, deren Intervall in diesem Codierintervall liegt
            mask = (
                (seg_file["ES-start-neu"] >= row["ES-start"]) &
                (seg_file["ES-end-neu"]   <= row["ES-end"])
            )

            idx_to_fill = seg_file[mask].index

            # Codes in diese Zeitintervalle eintragen
            for c in codes_cols:
                col_name = f"{c} (Coder {coder})"
                agreement_matrix.loc[idx_to_fill, col_name] = row[c]
                
#------------------------------------#
# (2.3) Kurze events (<= 1s) filtern #
#------------------------------------#

# Ersten 16 Zeilen Entfernen, da Luzia hier nicht die genaue Start- und Endzeit mit codiert hat. Somit sind all diese Events automatisch nicht übereinstimmungen, was aber nicht wirklich der Fall ist.
agreement_matrix = agreement_matrix.iloc[16:].reset_index(drop=True)

agreement_matrix["dauer"] = (agreement_matrix["ES-end-neu"] - agreement_matrix["ES-start-neu"]).dt.total_seconds()

# Nur Events die länger als 1s sind behalten
agreement_matrix = agreement_matrix[agreement_matrix["dauer"] > 1]

##############################################################
#------------------------------------------------------------#
# (3) Erweiterte Analyse der Inter-Kodierer-Übereinstimmung  #
#------------------------------------------------------------#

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
# (3.1) Analyse der Übereinstimmung auf der Ebene "Initiator der Lernumgebung" (ILU)  #
#-------------------------------------------------------------------------------------#

print(f"Anzahl der für ILU betrachteten Events: {len(agreement_matrix)}")

#--- Kreuztabelle für ILU erstellen --------------------------------------------------# 

ilu_crosstab = pd.crosstab(agreement_matrix["ILU - Code (Coder 1)"], agreement_matrix["ILU - Code (Coder 2)"])

# Sicherstellen, dass die Anzahl der Spalten und Reihen identisch ist
all_codes = [0, 1, 2, 3]
ilu_crosstab = ilu_crosstab.reindex(index=all_codes, columns=all_codes, fill_value=0)

# Kreuztabelle als LaTex-Tabelle speichern
ilu_crosstab.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_kreuztabelle_ilu.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_ilu = CAC(ilu_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_ilu = cac_ilu.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_ilu_stat = pd.DataFrame([clean_est_dict(gwet_ilu["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_ilu_stat.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_statwerte_gwet_ilu.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_ilu = Benchmark(gwet_ilu["est"]["coefficient_value"], gwet_ilu["est"]["se"].item())

altman_ilu = benchmark_ilu.altman()
altman_ilu_interp = pd.DataFrame(altman_ilu)
altman_ilu_interp.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_benchmark_gwet_ilu.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (3.2) Analyse der Übereinstimmung auf der Ebene "Adressat" (AD)                     #
#-------------------------------------------------------------------------------------#

#--- Filtern
agreement_matrix_ad = agreement_matrix[(agreement_matrix["ILU - Code (Coder 1)"] != 0) & (agreement_matrix["ILU - Code (Coder 2)"] != 0)]
print(f"Anzahl der Events, deren ILU-Code nicht 0 ist: {len(agreement_matrix_ad)}")

agreement_matrix_ad = agreement_matrix_ad[(agreement_matrix_ad["SP - Code (Coder 1)"] != 0) & (agreement_matrix_ad["SP - Code (Coder 2)"] != 0)]
print(f"Anzahl der für AD betrachteten Events: {len(agreement_matrix_ad)}")

#--- Kreuztabelle für AD erstellen --------------------------------------------------# 

ad_crosstab = pd.crosstab(agreement_matrix_ad["SP - Code (Coder 1)"], agreement_matrix_ad["SP - Code (Coder 2)"])

# Sicherstellen, dass die Anzahl der Spalten und Reihen identisch ist
all_codes = [1, 2]
ad_crosstab = ad_crosstab.reindex(index=all_codes, columns=all_codes, fill_value=0)

# Kreuztabelle als LaTex-Tabelle speichern
ad_crosstab.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_kreuztabelle_ad.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_ad = CAC(ad_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_ad = cac_ad.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_ad_stat = pd.DataFrame([clean_est_dict(gwet_ad["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_ad_stat.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_statwerte_gwet_ad.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_ad = Benchmark(gwet_ad["est"]["coefficient_value"], gwet_ad["est"]["se"].item())

altman_ad = benchmark_ad.altman()
altman_ad_interp = pd.DataFrame(altman_ad)
altman_ad_interp.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_benchmark_gwet_ad.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (3.3) Analyse der Übereinstimmung auf der Ebene "Ebene der Lernunterstützung" (ELU) #
#-------------------------------------------------------------------------------------#

#--- Filtern
agreement_matrix_elu = agreement_matrix_ad[(agreement_matrix_ad["ELU - Code (Coder 1)"] != 0) & (agreement_matrix_ad["ELU - Code (Coder 2)"] != 0)]
print(f"Anzahl der für ELU betrachteten Events: {len(agreement_matrix_elu)}")

#--- Kreuztabelle für AD erstellen --------------------------------------------------# 

elu_crosstab = pd.crosstab(agreement_matrix_elu["ELU - Code (Coder 1)"], agreement_matrix_elu["ELU - Code (Coder 2)"])

# Sicherstellen, dass die Anzahl der Spalten und Reihen identisch ist
all_codes = [1, 2, 3, 4, 5, 6, 100]
elu_crosstab = elu_crosstab.reindex(index=all_codes, columns=all_codes, fill_value=0)

# Kreuztabelle als LaTex-Tabelle speichern
elu_crosstab.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_kreuztabelle_elu.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_elu = CAC(elu_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_elu = cac_elu.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_elu_stat = pd.DataFrame([clean_est_dict(gwet_elu["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_elu_stat.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_statwerte_gwet_elu.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_elu = Benchmark(gwet_elu["est"]["coefficient_value"], gwet_elu["est"]["se"].item())

altman_elu = benchmark_elu.altman()
altman_elu_interp = pd.DataFrame(altman_elu)
altman_elu_interp.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_benchmark_gwet_elu.tex"), index=False)

#-------------------------------------------------------------------------------------#
# (3.4) Analyse der Übereinstimmung auf der Ebene "Scaffolding Move" (SM)             #
#-------------------------------------------------------------------------------------#

#--- Filtern
agreement_matrix_sm = agreement_matrix_elu[(agreement_matrix_elu["ELU - Code (Coder 1)"] != 5) & 
                                           (agreement_matrix_elu["ELU - Code (Coder 2)"] != 5) &
                                           (agreement_matrix_elu["ELU - Code (Coder 1)"] != 6) & 
                                           (agreement_matrix_elu["ELU - Code (Coder 2)"] != 6) &
                                           (agreement_matrix_elu["ELU - Code (Coder 1)"] != 100) & 
                                           (agreement_matrix_elu["ELU - Code (Coder 2)"] != 100)]
print(f"Anzahl der Events, deren ELU-Code nicht 5, 6 oder 100 ist: {len(agreement_matrix_sm)}")

agreement_matrix_sm = agreement_matrix_sm[(agreement_matrix_sm["SM - Code (Coder 1)"] != 0) & (agreement_matrix_sm["SM - Code (Coder 2)"] != 0)]
print(f"Anzahl der für SM betrachteten Events: {len(agreement_matrix_sm)}")

#--- Kreuztabelle für AD erstellen --------------------------------------------------# 

sm_crosstab = pd.crosstab(agreement_matrix_sm["SM - Code (Coder 1)"], agreement_matrix_sm["SM - Code (Coder 2)"])

# Sicherstellen, dass die Anzahl der Spalten und Reihen identisch ist
all_codes = [1, 2, 3, 4, 5, 6, 100]
sm_crosstab = sm_crosstab.reindex(index=all_codes, columns=all_codes, fill_value=0)

# Kreuztabelle als LaTex-Tabelle speichern
sm_crosstab.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_kreuztabelle_sm.tex"))

#--- Gwets AC1 berechnen -------------------------------------------------------------#

# CAC-Objekt für die Berechnung der Reliabilitäskoeffizienten instanziieren
cac_sm = CAC(sm_crosstab)

# Berechne Gwets AC1 aus der Kreuztabelle
gwet_sm = cac_sm.gwet()

# Wandelt das Ergebnis in einen Pandas Dataframe um
gwet_sm_stat = pd.DataFrame([clean_est_dict(gwet_sm["est"])])

# Speichert den Dataframe als LaTex-Tabelle
gwet_sm_stat.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_statwerte_gwet_sm.tex"), index=False)

# Benchmark nach der Altman Skala
benchmark_sm = Benchmark(gwet_sm["est"]["coefficient_value"], gwet_sm["est"]["se"].item())

altman_sm = benchmark_sm.altman()
altman_sm_interp = pd.DataFrame(altman_sm)
altman_sm_interp.to_latex(os.path.join(latex_pfad, "erweiterteAnalyse_benchmark_gwet_sm.tex"), index=False)