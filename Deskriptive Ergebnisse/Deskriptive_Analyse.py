import os
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mtick

###################################################################################################
#-------------------------------------------------------------------------------------------------#
# (1) Vorbereitungen für die folgende Analyse                                                     #
#-------------------------------------------------------------------------------------------------#

# Pfade setzen
basis_pfad = os.path.abspath(os.path.dirname(__file__))
pfad_gesamt_codierungen = os.path.join(basis_pfad, "Parquet_Dateien_Analyse", "gesamt_dataframe_analyse.parquet")
pfad_videoInformationen = os.path.join(basis_pfad, "Parquet_Dateien_Analyse", "video_informationen.parquet")
latex_pfad = os.path.join(basis_pfad, "LaTex_Dateien_Analyse")
plot_pfad = os.path.join(basis_pfad, 'Plots')

# Sicherstellen, dass der Ordner zum speichern der LaTex Dateien existiert
os.makedirs(latex_pfad, exist_ok=True)

# Parameter für die Plots festlegen
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 10,
    "pgf.preamble": r"\usepackage{makecell}",
    "text.latex.preamble": r"\usepackage{makecell}"
})

plotBreite = 6
plotHoehe = 4

# DataFrames laden
df_codierungen = pd.read_parquet(pfad_gesamt_codierungen)
df_videoInformationen = pd.read_parquet(pfad_videoInformationen)

# Zeilen, die nur NaN Werte entahlten, entfernen
relevante_cols = [
    "Event ID", "TS-start", "TS-end", "TS-segment",
    "ES-start", "ES-end", "ILU - Code", "SP - Code", 
    "ELU - Code", "SM - Code"
]

df_codierungen = df_codierungen.dropna(subset=relevante_cols, how="all")

# Events gruppieren für aufeinanderfolgende Zeilen mit gleicher Datei, Event ID
grp = (
    (df_codierungen["Video_ID"].ne(df_codierungen["Video_ID"].shift())) |
    (df_codierungen["Event ID"].ne(df_codierungen["Event ID"].shift()))
).cumsum()

df_codierungen_agg = (
    df_codierungen.groupby(grp).agg({
        "Event ID": "first",
        "TS-start": "first",
        "TS-end": "last",
        "TS-segment": "sum",
        "ES-start": "first",
        "ES-end": "last",
        "ILU - Code": "first",
        "SP - Code": "first",
        "ELU - Code": "first",
        "SM - Code": "first",
        "Video_ID": "first"
    })
    .reset_index(drop=True)
    .dropna()
)

# ES-start & ES-end von Strings zu timedeltas um vernünftig damit weiterarbeiten zu können
df_codierungen_agg["ES-start"] = pd.to_timedelta(df_codierungen_agg["ES-start"], errors="coerce")
df_codierungen_agg["ES-end"]   = pd.to_timedelta(df_codierungen_agg["ES-end"],   errors="coerce")

#-------------------------------------------------------------------------------------------------#
# (1.1) Konsistenz der Kodierung überprüfen                                                       #
#-------------------------------------------------------------------------------------------------#

# -- (1.1.1) Überprüfen, ob die Codierung von ES-start und ES-end konsistent ist ------------------
# ES-start muss kleiner als ES-end sein
bad_same_row = df_codierungen_agg["ES-start"] >= df_codierungen_agg["ES-end"]

# Fortlaufend über Zeilen (nächster Start darf nicht vor dem vorherigen Ende liegen)
prev_end = df_codierungen_agg.groupby("Video_ID")["ES-end"].shift(1)
bad_not_continuous = df_codierungen_agg["ES-start"] < prev_end

# alle Problemzeilen markieren
bad_mask = bad_same_row | bad_not_continuous

# alle Zeilen ausgeben, bei denen es nicht passt
bad_rows = df_codierungen_agg.loc[bad_mask, [
    "Video_ID", "Event ID", "ES-start", "ES-end"
]].copy()

if bad_rows.empty:
    print("Die Codierungen der Start- und Endzeiten passen.")
else:
    print("Hier stimmt etwas nicht!")
    print(bad_rows)

# -- (1.1.2) Überprüfe ob immer ein ELU - Code vergeben wurde -------------------------------------
bad_elu = df_codierungen_agg[df_codierungen_agg["ELU - Code"] == 0]
if bad_elu.empty:
    print("Die Codierung der ELU passt")
else:
    print("Hier fehlt ein ELU - Code")
    print(bad_elu)

# -- (1.1.3) Überprüfe ob immer ein SM - Code vergeben wurde --------------------------------------
bad_sm = df_codierungen_agg[df_codierungen_agg["SM - Code"] == 0]
if bad_sm.empty:
    print("Die Codierung der SM passt")
else:
    print("Hier fehlt ein SM - Code")
    print(bad_sm)

#-------------------------------------------------------------------------------------------------#
# (1.2) Für die Analyse benötigte Berechnungen durchführen                                        #
#-------------------------------------------------------------------------------------------------#

# Dauer der Events berechnen
df_codierungen_agg["Dauer_Events"] = df_codierungen_agg["ES-end"] - df_codierungen_agg["ES-start"]

# Dauer zwischen den Events berechnen
df_codierungen_agg["Gap_zum_naechsten_Event"] = (
    df_codierungen_agg.groupby("Video_ID")["ES-start"]
    .shift(-1)                      # Startzeit des nächsten Events
    - df_codierungen_agg["ES-end"]           # minus Endzeit des aktuellen
) 

# Beide Dataframes zu einem zusammenfügen
df_gesamt = pd.merge(df_codierungen_agg, df_videoInformationen, on="Video_ID")

###################################################################################################
#-------------------------------------------------------------------------------------------------#
# (2) Analyse der Länge der Videos                                                                #
#-------------------------------------------------------------------------------------------------#

# Die Verschiedenen Videos mit ihrer jeweiligen Dauer und Station auswählen
videos = (
    df_gesamt
    .groupby("Video_ID", as_index=False)
    .agg(
        Dauer_Video_Sekunden = ("Dauer_Video_Sekunden", "first"),
        Station = ("Station", "first")
    )
)

# Station 4 von S27 Herausfiltern, da diese alle unvollständig sind
mask = videos["Video_ID"].str.match(r"^S27._4$")

unvollständige_Station_4 = videos[mask].copy()
vollständige_Videos = videos[~mask].copy()

# Betrachtung der Dauer für die vollständigen Videos
ergebnis_vollständig = (
    vollständige_Videos
    .groupby("Station", as_index=False)
    .agg(
        Anzahl_Videos = ("Video_ID", "count"),
        Durchschnittsdauer = ("Dauer_Video_Sekunden", "mean"),
        Standardabweichung = ("Dauer_Video_Sekunden", "std"),
        Kürzestes_Video_Dauer = ("Dauer_Video_Sekunden", "min"),
        Längstes_Video_Dauer = ("Dauer_Video_Sekunden", "max")
    )
)

# Betrachtung der Dauer für die unvollständigen Videos
ergebnis_unvollständig = (
    unvollständige_Station_4
    .groupby("Station", as_index=False)
    .agg(
        Anzahl_Videos = ("Video_ID", "count"),
        Durchschnittsdauer = ("Dauer_Video_Sekunden", "mean"),
        Standardabweichung = ("Dauer_Video_Sekunden", "std"),
        Kürzestes_Video_Dauer = ("Dauer_Video_Sekunden", "min"),
        Längstes_Video_Dauer = ("Dauer_Video_Sekunden", "max")
    )
)

# Sekunden in Zeitformat hh:mm:ss umwandeln
def format_time(seconds: float) -> str:
        """Sekunden -> hh:mm:ss"""
        seconds_int = int(round(seconds))
        h = seconds_int // 3600
        m = (seconds_int % 3600) // 60
        s = seconds_int % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

cols_to_format = ["Durchschnittsdauer", "Standardabweichung", "Kürzestes_Video_Dauer", "Längstes_Video_Dauer"]

# Wendet die Funktion "format_time" auf jedes einzelne Element in den ausgewählten Spalten "cols_to_format" an
ergebnis_unvollständig[cols_to_format] = \
    ergebnis_unvollständig[cols_to_format].apply(lambda col: col.map(format_time))
ergebnis_vollständig[cols_to_format] = \
    ergebnis_vollständig[cols_to_format].apply(lambda col: col.map(format_time))

# Ergebnisse als LaTex-Tabellen speichern
ergebnis_vollständig.to_latex(os.path.join(latex_pfad, "Dauer_vollständige_Videos.tex"), index=False)
ergebnis_unvollständig.to_latex(os.path.join(latex_pfad, "Dauer_unvollständige_Videos.tex"), index=False)

###################################################################################################
#-------------------------------------------------------------------------------------------------#
# (3) Analyse der Redezeit                                                                        #
#-------------------------------------------------------------------------------------------------#

#-------------------------------------------------------------------------------------------------#
# (3.1) Benötigte Berechnungen durchführen                                                        #
#-------------------------------------------------------------------------------------------------#

# Alle Events aus einem Video zusammen Gruppieren
werteRedezeit_proVideo = (
    df_gesamt
    .groupby("Video_ID", as_index=False)
    .agg(
        Gruppe = ("Gruppe", "first"),
        Station = ("Station", "first"),
        Studierenden_ID = ("Studierenden_ID", "first"),
        Dauer_Video_Sekunden = ("Dauer_Video_Sekunden", "first"),
        Gesamt_Redezeit = ("Dauer_Events", "sum"),
        Zeit_zwischen_Events = ("Gap_zum_naechsten_Event", "mean"),
        Anzahl_Events = ("Event ID", "last")
    )
)

# Prozentuale Redezeit pro Video Berechnen
werteRedezeit_proVideo["Dauer_Prozentual"] = (
    werteRedezeit_proVideo["Gesamt_Redezeit"].dt.total_seconds()
    / werteRedezeit_proVideo["Dauer_Video_Sekunden"]
) * 100

# Alle Videos von den einzelnen Studierenden zusammen Gruppieren
werteRedezeit_proStudi = werteRedezeit_proVideo.groupby("Studierenden_ID").agg(
    Gesamt_Redezeit_Summe=("Gesamt_Redezeit", "sum"),
    Zeit_zwischen_Events = ("Zeit_zwischen_Events", "mean"),
    Video_Dauer_Summe=("Dauer_Video_Sekunden", "sum"),
    Durchschnitt_Events=("Anzahl_Events", "mean")
).reset_index()

# Durchschnittliche Prozentuale Redezeit über alle Videos berechnen
werteRedezeit_proStudi["Redeanteil_Prozent"] = (
    werteRedezeit_proStudi["Gesamt_Redezeit_Summe"].dt.total_seconds()
    / werteRedezeit_proStudi["Video_Dauer_Summe"]
) * 100

# Exakte Werte in LaTex Tabellen speichern
# Durchschnittliche prozentuale Redezeiten und durchschnittliche Anzahl von Interaktionen Speichern
df_latex = werteRedezeit_proStudi[["Studierenden_ID", "Durchschnitt_Events", "Redeanteil_Prozent"]].copy()
df_latex.to_latex(os.path.join(latex_pfad, "DurchschnitteRedezeitAnzahl.tex"), index=False)

# Einzelwerte der
df_neu = (
    werteRedezeit_proVideo[
        [
            "Studierenden_ID",
            "Station",
            "Gruppe",
            "Video_ID",
            "Anzahl_Events",
            "Dauer_Prozentual"
        ]
    ]
    .sort_values(by=["Studierenden_ID", "Station"])
    .reset_index(drop=True)
)
df_neu.to_latex(os.path.join(latex_pfad, "EinzelwerteRedezeitAnzahl.tex"), index=False)

#-------------------------------------------------------------------------------------------------#
# (3.2) Prozentuale Redezeit Als Plot darstellen                                                  #
#-------------------------------------------------------------------------------------------------#
'''Der Plot zeigt die prozentuale Redezeit für jedes einzelne Video 
   und den Durchschnitt über alle Videos pro Student*in.'''

mittelwerte = werteRedezeit_proStudi.set_index("Studierenden_ID")["Redeanteil_Prozent"]
sortierte_ids = mittelwerte.sort_values(ascending=True).index

fig, ax = plt.subplots(figsize=(5.5, 4))

# Abstand zwischen den Zeilen
spacing = 1.15
y_positionen = {student: i * spacing for i, student in enumerate(sortierte_ids)}

# Einzelwerte, Bereichslinie und Mittelwert pro Studierenden
for student in sortierte_ids:
    group = werteRedezeit_proVideo[werteRedezeit_proVideo["Studierenden_ID"] == student]
    x_values = group["Dauer_Prozentual"].dropna().values
    y_pos = y_positionen[student]

    # Einzelwerte
    ax.scatter(
        x_values,
        [y_pos] * len(x_values),
        color="black",
        s=22,
        zorder=3
    )

    # Horizontale Linie nur zwischen Minimum und Maximum
    if len(x_values) > 1:
        ax.hlines(
            y=y_pos,
            xmin=x_values.min(),
            xmax=x_values.max(),
            colors="0.25",
            linewidth=0.8,
            zorder=1
        )

    # Mittelwert als kurzer vertikaler Marker
    mean_val = mittelwerte[student]
    ax.vlines(
        mean_val,
        y_pos - 0.28,
        y_pos + 0.28,
        colors="black",
        linewidth=1.6,
        zorder=4
    )

# Achsen und Layout
ax.set_yticks([y_positionen[s] for s in sortierte_ids])
ax.set_yticklabels(sortierte_ids)
ax.invert_yaxis()

ax.set_xlabel("Redeanteil")
ax.set_ylabel("Studierende")

# x-Achse formatieren
ax.set_xlim(12, 56)
ax.set_xticks([15, 20, 25, 30, 35, 40, 45, 50, 55])
ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f\%%'))

# Nur dezente vertikale Hilfslinien
ax.grid(axis="x", linestyle="--", linewidth=0.6, color="0.8")
ax.grid(False, axis="y")
ax.set_axisbelow(True)

# Überflüssige Rahmenlinien entfernen
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

# Legende
legend_elements = [
    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='black', markersize=5,
           label='Einzelwerte (Videos)'),
    Line2D([0], [0], marker='|', color='black',
           linestyle='None', markersize=12,
           markeredgewidth=1.6,
           label='Durchschnitt')
]

ax.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=2,
    frameon=False
)

plt.tight_layout()
plt.savefig(os.path.join(plot_pfad,"ProzentualeRedezeit.pdf"))
plt.show()

#-------------------------------------------------------------------------------------------------#
# (3.3) Anzahl der Interaktionen Als Plot darstellen                                              #
#-------------------------------------------------------------------------------------------------#
'''Der Plot zeigt die Anzal der Interaktionen für jedes einzelne Video 
   und den Durchschnitt über alle Videos pro Student*in.'''

mittelwerte = werteRedezeit_proStudi.set_index("Studierenden_ID")["Durchschnitt_Events"]
sortierte_ids = mittelwerte.sort_values(ascending=True).index

fig, ax = plt.subplots(figsize=(5.5, 4))

# Abstand zwischen den Zeilen
spacing = 1.15
y_positionen = {student: i * spacing for i, student in enumerate(sortierte_ids)}

# Einzelwerte, Bereichslinie und Mittelwert pro Studierenden
for i, student in enumerate(sortierte_ids):
    group = werteRedezeit_proVideo[werteRedezeit_proVideo["Studierenden_ID"] == student]
    x_values = group["Anzahl_Events"].dropna().values
    y_pos = y_positionen[student]

    # Einzelwerte
    ax.scatter(
        x_values,
        [y_pos] * len(x_values),
        color="black",
        s=22,
        zorder=3
    )

    # Horizontale Linie nur zwischen Minimum und Maximum
    if len(x_values) > 1:
        ax.hlines(
            y=y_pos,
            xmin=x_values.min(),
            xmax=x_values.max(),
            colors="0.25",
            linewidth=0.8,
            zorder=1
        )

    # Mittelwert als kurzer vertikaler Marker
    mean_val = mittelwerte[student]
    ax.vlines(
        mean_val,
        y_pos - 0.28,
        y_pos + 0.28,
        colors="black",
        linewidth=1.6,
        zorder=4
    )

ax.grid(axis='x', linestyle='--', linewidth=0.6, color="0.8")

ax.set_yticks([y_positionen[s] for s in sortierte_ids])
ax.set_yticklabels(sortierte_ids)
ax.invert_yaxis()

ax.set_xlabel("Anzahl der Interaktionen")
ax.set_ylabel("Studierende")

ax.tick_params(axis='y', length=0)

ax.spines['left'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

legend_elements = [
    Line2D([0], [0], marker='o', color='w',
           label='Einzelwerte (Videos)',
           markerfacecolor='black', markersize=6),
    Line2D([0], [0], marker='|', color='black', lw=0,
           label='Durchschnitt',
           markersize=12, markeredgewidth=2)
]

ax.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(0.5, -0.14),  # unter dem Plot
    ncol=2,                       # nebeneinander
    frameon=False                 # ohne Rahmen
)

plt.tight_layout()
plt.savefig(os.path.join(plot_pfad,"AnzahlDerInteraktionen.pdf"))
plt.show()

#-------------------------------------------------------------------------------------------------#
# (3.4) Scatterplot der prozentualen Redezeit im Vergleich zu der Anzahl der Events erstellen     #
#-------------------------------------------------------------------------------------------------#

fig, ax = plt.subplots(figsize=(5.5,4.5))

ax.scatter(
    werteRedezeit_proStudi["Redeanteil_Prozent"],
    werteRedezeit_proStudi["Durchschnitt_Events"],
    color="black"
)

# Achsenbeschriftungen
ax.set_xlabel("Durchschnittlicher Redeanteil")
ax.set_ylabel("Durchschnittliche Anzahl der Interaktionen")

ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f\%%'))

# Studierenden_ID als Label anzeigen
for i, row in werteRedezeit_proStudi.iterrows():
    plt.text(
        row["Redeanteil_Prozent"] + 0.2,
        row["Durchschnitt_Events"] + 0.2,
        str(row["Studierenden_ID"]),
        fontsize=9
    )

plt.grid(axis='both', linestyle='--', alpha=0.5)

# Legende
legend_elements = [
    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='black', markersize=6,
           label='Studierende mit jeweiliger Studierenden ID'),
]

plt.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(0.5, -0.14),
    ncol=1,
    frameon=False
)

plt.tight_layout()
plt.savefig(os.path.join(plot_pfad,"ProzentualeRedezeitVSAnzahlDerInteraktionen.pdf"))
plt.show()

###################################################################################################
#-------------------------------------------------------------------------------------------------#
# (4) Analyse des Umfangs der Lernunterstützungen auf den unterschiedlichen Ebenen                #
#-------------------------------------------------------------------------------------------------#

# Summe Redezeit pro ELU-Code
df_redezeitProELU = (
    df_gesamt
    .groupby(["Studierenden_ID", "ELU - Code"])["Dauer_Events"]
    .sum()
    .unstack(fill_value=pd.Timedelta(0))  # ELU-Codes werden Spalten
)

# In Prozentanteile je Klasse umrechnen (100%-Stack)
df_prozentualeRedezeitProELU = df_redezeitProELU.div(df_redezeitProELU.sum(axis=1), axis=0) * 100

# Prüfung der Berechnungen
df_prozentualeRedezeitProELU_mit_summe = df_prozentualeRedezeitProELU.copy()

df_prozentualeRedezeitProELU_mit_summe["Summe"] = \
    df_prozentualeRedezeitProELU_mit_summe.sum(axis=1)

df_prozentualeRedezeitProELU_mit_summe.to_latex(os.path.join(latex_pfad, "ProzentualeRedezeitProEbene.tex"))

# --- Dataframe für Plot sortieren nach dem Anteil der fachlichen Lernunterstützung
sort_key = df_prozentualeRedezeitProELU[1.0] + df_prozentualeRedezeitProELU[2.0]

df_prozentualeRedezeitProELU_sortiert = df_prozentualeRedezeitProELU.loc[sort_key.sort_values(ascending=False).index]

# --- Plot erzeugen ---
ax = df_prozentualeRedezeitProELU_sortiert.plot(kind="barh", stacked=True, figsize=(plotBreite, plotHoehe))

ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f\%%'))
ax.set_ylabel("Studierende")
ax.tick_params(axis='y', length=0)

# Grid-Linien zeichnen
for x in [20, 40, 60, 80]:
    ax.axvline(x, linestyle='--', linewidth=0.7, color='0.6', zorder=1)

ax.spines['left'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- Grautöne definieren (Paare gleich) ---
greys = matplotlib.colormaps["Greys"]

color_map = {
    1.0: greys(0.1),
    2.0: greys(0.1),

    3.0: greys(0.4),
    4.0: greys(0.4),

    5.0: greys(0.6),
    6.0: greys(0.6),

    100.0: greys(1.0)
}

# --- Schraffuren definieren (zweiter im Paar) ---
hatch_map = {
    1.0: "",
    2.0: "////",

    3.0: "",
    4.0: "////",

    5.0: "",
    6.0: "////",

    100.0: ""
}

# --- Balken anpassen ---
for i, code in enumerate(df_prozentualeRedezeitProELU_sortiert.columns):

    container = ax.containers[i]

    for patch in container:
        patch.set_facecolor(color_map.get(code, "white"))
        patch.set_hatch(hatch_map.get(code, ""))
        patch.set_edgecolor("black")
        patch.set_linewidth(0.3)

# --- Namen der Ebenen definieren ---
label_map = {
    1.0: "Inhaltsebene",
    2.0: "Strategieebene",
    3.0: "Metakognitions- \& Selbstregulationsebene",
    4.0: "Motivationale- \& Emotionaleebene",
    5.0: "Organisationsebene",
    6.0: "Instruktionsebene",
    100.0: "Sonstiges"
}

# --- Legende neu bauen ---
handles, labels = ax.get_legend_handles_labels()

new_labels = [label_map.get(float(label), label) for label in labels]

ax.legend(
    handles,
    new_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=2,
    frameon=False
)

plt.tight_layout()
plt.savefig(os.path.join(plot_pfad,"Ebenen.pdf"))
plt.show()

###################################################################################################
#-------------------------------------------------------------------------------------------------#
# (5) Analyse der Qualität der Fachlichen Lernunterstützung                                       #
#-------------------------------------------------------------------------------------------------#

df_AnalyseQualität = df_gesamt[df_gesamt["ELU - Code"].isin([1, 2])]

# Prüfen ob hier fälschlicherweise der Scaffolding Move Instruktion vergeben wurde.
print(df_AnalyseQualität[df_AnalyseQualität["SM - Code"]==7])

tab = (
    df_AnalyseQualität
    .groupby(["Studierenden_ID", "SM - Code"])["Dauer_Events"]
    .sum()
    .unstack(fill_value=pd.Timedelta(0))
)

tab_pct = tab.div(tab.sum(axis=1), axis=0) * 100

# Reihenfolge in der die Scaffolding Moves angegeben werden
# [Akt. Unt., Modell, Erkl. ohne, Dirkt. Unt., Eval., Erkl. mit]
order = [3, 6, 5, 2, 1, 4, 100]
tab_pct = tab_pct.reindex(columns=order, fill_value=0)

# Prüfung der Berechnungen
df_prozentualeRedezeitProELU_mit_summe = tab_pct.copy()

df_prozentualeRedezeitProELU_mit_summe["Summe"] = \
    df_prozentualeRedezeitProELU_mit_summe.sum(axis=1)

df_prozentualeRedezeitProELU_mit_summe.to_latex(os.path.join(latex_pfad, "ProzentualeRedezeitProScaffoldingMove.tex"))

sort_key = tab_pct[3.0] + tab_pct[6.0] + tab_pct[5.0]
tab_pct_sorted = tab_pct.loc[sort_key.sort_values(ascending=False).index]

# Plot erstellen
ax = tab_pct_sorted.plot(
    kind="barh",
    stacked=True,
    figsize=(plotBreite, plotHoehe)
)

fig = ax.figure

# Grid-Linien zeichnen
for x in [20, 40, 60, 80]:
    ax.axvline(x, linestyle='--', linewidth=0.7, color='0.6', zorder=1)

ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f\%%'))

ax.set_ylabel("Studierende")
ax.tick_params(axis='y', length=0)

ax.spines['left'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- Grautöne definieren (Paare gleich) ---
greys = matplotlib.colormaps["Greys"]
color_map = {
    3.0: greys(0.1),
    6.0: greys(0.1),
    5.0: greys(0.1),

    2.0: greys(0.5),
    1.0: greys(0.5),
    4.0: greys(0.5),

    100.0: greys(1.0)
}

# --- Schraffuren definieren (zweiter im Paar) ---
hatch_map = {
    3.0: "",
    6.0: "////",
    5.0: "....",

    2.0: "",
    1.0: "////",
    4.0: "....",

    100.0: ""
}

# --- Balken anpassen ---
for i, code in enumerate(tab_pct.columns):

    container = ax.containers[i]

    for patch in container:
        patch.set_facecolor(color_map.get(code, "white"))
        patch.set_hatch(hatch_map.get(code, ""))
        patch.set_edgecolor("black")
        patch.set_linewidth(0.3)

# --- Namen der Ebenen definieren ---
label_map = {
    3.0: "Aktivierende Unterstützung",
    6.0: "Modell",
    5.0: r"\makecell[tl]{Erkl{\"a}rung ohne Bezug \\ zum L{\"o}sungsweg}",
    2.0: "Direktive Unterstützung",
    1.0: "Evaluation",
    4.0: r"\makecell[tl]{Erkl{\"a}rung mit Bezug \\ zum L{\"o}sungsweg}",
    100.0: "Sonstiges"
}

# --- Legende neu bauen ---
handles, labels = ax.get_legend_handles_labels()

new_labels = [label_map.get(float(label), label) for label in labels]

ax.legend(
    handles,
    new_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=2,
    frameon=False
)

plt.tight_layout()
plt.savefig(os.path.join(plot_pfad,"ScaffoldingMoves.pdf"))
plt.show()
