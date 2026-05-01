# Hier werden alle für die Analyse benötigten Codierungen sowie die Videoinformationen eingelesen 
# und für die weiter Verarbeitung in Paquet-Dateien umgewandelt,
# denen bevor sie gespeichert werden noch die Spalte "Video_ID" hinzugefühgt werden.

import os
import pandas as pd
import re

# Pfade setzen
basis_pfad = os.path.dirname(os.path.abspath(__file__))
eingabe_ordner = os.path.join(basis_pfad, "Datensatz_Analyse")
ausgabe_ordner = os.path.join(basis_pfad, "Parquet_Dateien_Analyse")

# Ausgabeordner erstellen falls dieser noch nicht existiert
os.makedirs(ausgabe_ordner, exist_ok=True)

alle_dfs = []

# Durch den Ordner "Datensatz_Analyse" iterieren und alle darin enthaltenen Dateien einlesen
for dateiname in os.listdir(eingabe_ordner):
    if dateiname.endswith(".csv"):
        dateipfad = os.path.join(eingabe_ordner, dateiname)
        try:
            # Die für die Analyse relevanten Spalten festlegen
            # (Event-ID,TS-start,TS-end,ES-start,ES-end,ILU-Code,SP-Code,ELU-Code,SM-Code)
            zulässige_spalten = [i for i in range(14) if i not in [7, 9, 11, 13]]
            # Versuch, die relevanten Spalten der Datei einzulesen
            df = pd.read_csv(dateipfad, sep=";", engine="python", usecols=zulässige_spalten)

            # Spalten "Video_ID" hinzufügen
            dateiname_ohne_Endung = dateiname.replace(".csv", "")
            video_ID = dateiname_ohne_Endung.replace("C2_", "")
            df["Video_ID"] = video_ID

            # Einzelnen DataFrame als Parquet speichern
            neuer_name = f"{os.path.splitext(dateiname)[0]}.parquet"
            speicherpfad = os.path.join(ausgabe_ordner, neuer_name)
            df.to_parquet(speicherpfad, index=False)

            # Zu Gesamtdatenframe hinzufügen 
            alle_dfs.append(df)

        except Exception as e:
            print(f"Fehler beim Einlesen von: {dateipfad}")
            print(e)
            continue

# Gesamt-DataFrame erstellen und als Parquet speichern
gesamt_df = pd.concat(alle_dfs, ignore_index=True)
gesamt_speicherpfad = os.path.join(ausgabe_ordner, "gesamt_dataframe_analyse.parquet")
gesamt_df.to_parquet(gesamt_speicherpfad, index=False)
print(f"Gesamt-DataFrame gespeichert unter: {gesamt_speicherpfad}")

# Video Informationen Einlesen und als Parquet speichern
dateiname_video = "video_informationen.csv"
dateipfad_video = os.path.join(basis_pfad, dateiname_video)
video_informationen = pd.read_csv(dateipfad_video, sep=";", engine="python")
neuer_name_video = f"{os.path.splitext(dateiname_video)[0]}.parquet"
speicherpfad_video = os.path.join(ausgabe_ordner, neuer_name_video)
video_informationen.to_parquet(speicherpfad_video, index=False)
print(f"Video Informationen gespeichert unter: {speicherpfad_video}")