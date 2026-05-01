# Hier werden alle für die Reliabilitätsprüfung benötigten Codierungen eingelesen 
# und für die weiter Verarbeitung in Parquet-Dateien umgewandelt,
# denen bevor sie gespeichert werden noch die Spalten "Dateiname" und "Codiert von" hinzugefühgt werden.

import os
import pandas as pd

# Pfade setzen
basis_pfad = os.path.dirname(os.path.abspath(__file__))
eingabe_ordner = os.path.join(basis_pfad, "Datensatz_Reliabilitätsprüfung")
ausgabe_ordner = os.path.join(basis_pfad, "Parquet_Dateien_Reliabilitätsprüfung")

# Ausgabeordner erstellen falls dieser noch nicht existiert
os.makedirs(ausgabe_ordner, exist_ok=True)


alle_dfs = []

coder1 = "Paul Kube"
coder2 = "Luzia Hofer"

# Durch die zwei Unterordner iterieren und alle darin enthaltenen Dateien einlesen
for coder_name in [coder1, coder2]:
    unterordner = os.path.join(eingabe_ordner, coder_name)

    for dateiname in os.listdir(unterordner):
        if dateiname.endswith(".csv"):
            dateipfad = os.path.join(unterordner, dateiname)
            try:
                # Die für die Reliabilitätsprüfung relevanten Spalten festlegen
                # (Event-ID,TS-start,TS-end,ES-start,ES-end,SP-Code,ELU-Code,ILU-Code,SM-Code)
                zulässige_spalten = [i for i in range(14) if i not in [7, 9, 11, 13]]
                # Versuch, die relevanten Spalten der Datei einzulesen
                df = pd.read_csv(dateipfad, sep=";", engine="python", usecols=zulässige_spalten)

                # Spalten "Dateiname" & "Codiert von" hinzufügen
                df["Dateiname"] = dateiname
                
                if coder_name==coder1:
                    df["Codiert von"] = 1
                else:
                    df["Codiert von"] = 2

                # Einzelnen DataFrame als Parquet speichern
                neuer_name = f"{coder_name}_{os.path.splitext(dateiname)[0]}.parquet"
                speicherpfad = os.path.join(ausgabe_ordner, neuer_name)
                df.to_parquet(speicherpfad, index=False)

                # Zu Gesamtdatenframe hinzufügen 
                alle_dfs.append(df)

            except Exception as e:
                print(f"Fehler beim Einlesen von: {dateipfad}")
                print(e)
                continue

# Gesamt-DataFrame erstellen & als Parquet speichern
gesamt_df = pd.concat(alle_dfs, ignore_index=True)
gesamt_speicherpfad = os.path.join(ausgabe_ordner, "gesamt_dataframe.parquet")
gesamt_df.to_parquet(gesamt_speicherpfad, index=False)
print(f"Gesamt-DataFrame gespeichert unter: {gesamt_speicherpfad}")
