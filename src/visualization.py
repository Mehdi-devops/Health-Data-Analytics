"""Static plots for analysis notebooks and reports."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def histogram(data: pd.DataFrame) -> plt.Figure:
    # Montre la distribution des observations ; KDE ajoute une courbe de densité.
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.histplot(data=data, x="life_expectancy", bins=30, kde=True, ax=axis)
    axis.set(title="Distribution de l'espérance de vie", xlabel="Années")
    return figure


def boxplot_by_year(data: pd.DataFrame) -> plt.Figure:
    # Compare la médiane, les quartiles et les valeurs extrêmes pour chaque année.
    figure, axis = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=data, x="year", y="life_expectancy", ax=axis)
    axis.set(title="Espérance de vie par année", xlabel="Année", ylabel="Années")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    return figure


def country_bar_chart(data: pd.DataFrame, year: int, limit: int = 10) -> plt.Figure:
    # Sélectionne les pays avec les valeurs les plus élevées pour l'année demandée.
    selected = data.loc[data["year"].eq(year)].nlargest(limit, "life_expectancy")
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=selected,
        x="life_expectancy",
        y="country",
        hue="country",
        legend=False,
        ax=axis,
    )
    axis.set(title=f"Top {limit} pays en {year}", xlabel="Années", ylabel="")
    figure.tight_layout()
    return figure


def trend_chart(data: pd.DataFrame, countries: list[str]) -> plt.Figure:
    # Trace une série temporelle par pays afin de comparer leur évolution.
    selected = data.loc[data["country"].isin(countries)]
    figure, axis = plt.subplots(figsize=(11, 6))
    sns.lineplot(
        data=selected,
        x="year",
        y="life_expectancy",
        hue="country",
        ax=axis,
    )
    axis.set(title="Évolution de l'espérance de vie", xlabel="Année", ylabel="Années")
    return figure


def correlation_heatmap(data: pd.DataFrame) -> plt.Figure:
    # Affiche les coefficients de corrélation entre les colonnes numériques choisies.
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        data[["year", "life_expectancy"]].corr(),
        annot=True,
        cmap="coolwarm",
        center=0,
        ax=axis,
    )
    axis.set_title("Corrélation entre année et espérance de vie")
    return figure


def scatter_by_year(data: pd.DataFrame) -> plt.Figure:
    # Chaque point représente une observation pays-année ; utile pour voir la tendance
    # globale et la dispersion, sans regrouper les pays en moyenne.
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=data, x="year", y="life_expectancy", alpha=0.5, ax=axis)
    axis.set(title="Espérance de vie par année", xlabel="Année", ylabel="Années")
    return figure
