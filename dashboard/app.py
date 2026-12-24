"""Interactive Streamlit dashboard for country life expectancy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "health_data_clean.csv"

st.set_page_config(page_title="Espérance de vie | OWID", page_icon="🌍", layout="wide")
st.title("Espérance de vie dans le monde")
st.caption(
    "Comparaison des pays à partir des données ouvertes "
    "[Our World in Data](https://ourworldindata.org/life-expectancy)."
)


@st.cache_data
def load_data(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    data = pd.read_csv(path)
    required = {"country", "code", "year", "life_expectancy"}
    if not required.issubset(data.columns):
        raise ValueError("Le fichier nettoyé ne contient pas les colonnes attendues.")
    return data


if not DATA_PATH.is_file():
    st.warning(
        "Aucune donnée préparée n'a été trouvée. Lancez "
        "`python -m src.pipeline` depuis la racine du projet, puis actualisez cette page."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except (OSError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Impossible de charger les données : {error}")
    st.stop()

years = sorted(df["year"].dropna().astype(int).unique().tolist())
countries = sorted(df["country"].dropna().unique().tolist())
if not years or not countries:
    st.error("Le fichier ne contient aucune observation exploitable.")
    st.stop()

with st.sidebar:
    st.header("Filtres")
    selected_year = st.select_slider(
        "Année", options=years, value=years[-1], format_func=str
    )
    selected_countries = st.multiselect(
        "Pays à comparer",
        options=countries,
        default=[country for country in ("France", "United States", "Japan") if country in countries],
    )
    show_outliers = st.checkbox("Inclure les valeurs signalées comme atypiques", True)

year_data = df.loc[df["year"].eq(selected_year)].copy()
if not show_outliers and "is_outlier" in year_data:
    year_data = year_data.loc[~year_data["is_outlier"].fillna(False)]
filtered = df.loc[df["country"].isin(selected_countries)].copy()
if not show_outliers and "is_outlier" in filtered:
    filtered = filtered.loc[~filtered["is_outlier"].fillna(False)]

latest_values = year_data["life_expectancy"].dropna()
average = latest_values.mean()
median = latest_values.median()
country_count = year_data["country"].nunique()
best_country = (
    year_data.loc[year_data["life_expectancy"].idxmax(), "country"]
    if not latest_values.empty
    else "—"
)

metric_columns = st.columns(4)
metric_columns[0].metric("Espérance moyenne", f"{average:.1f} ans" if pd.notna(average) else "—")
metric_columns[1].metric("Médiane", f"{median:.1f} ans" if pd.notna(median) else "—")
metric_columns[2].metric("Pays / territoires", f"{country_count:,}")
metric_columns[3].metric("Valeur la plus élevée", best_country)

left, right = st.columns(2)
with left:
    st.subheader(f"Distribution en {selected_year}")
    st.plotly_chart(
        px.histogram(
            year_data,
            x="life_expectancy",
            nbins=30,
            labels={"life_expectancy": "Espérance de vie (ans)"},
        ),
        width="stretch",
    )
with right:
    st.subheader(f"Comparaison des pays en {selected_year}")
    top = year_data.nlargest(15, "life_expectancy").sort_values("life_expectancy")
    st.plotly_chart(
        px.bar(
            top,
            x="life_expectancy",
            y="country",
            orientation="h",
            labels={
                "life_expectancy": "Espérance de vie (ans)",
                "country": "Pays / territoire",
            },
        ),
        width="stretch",
    )

st.subheader("Évolution historique")
if selected_countries:
    trend = filtered.loc[filtered["year"].between(years[0], selected_year)]
    st.plotly_chart(
        px.line(
            trend,
            x="year",
            y="life_expectancy",
            color="country",
            markers=False,
            labels={
                "year": "Année",
                "life_expectancy": "Espérance de vie (ans)",
                "country": "Pays",
            },
        ),
        width="stretch",
    )
else:
    st.info("Sélectionnez au moins un pays pour afficher son évolution.")

st.subheader("Données de l'année sélectionnée")
table_data = (
    year_data.loc[year_data["country"].isin(selected_countries)]
    if selected_countries
    else year_data
)
display_columns = ["country", "code", "year", "life_expectancy"]
if "is_outlier" in table_data:
    display_columns.append("is_outlier")
st.dataframe(
    table_data[display_columns]
    .sort_values("life_expectancy", ascending=False)
    .rename(
        columns={
            "country": "Pays",
            "code": "Code",
            "year": "Année",
            "life_expectancy": "Espérance de vie",
            "is_outlier": "Valeur atypique",
        }
    ),
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Télécharger le jeu nettoyé (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="health_data_clean.csv",
    mime="text/csv",
)
