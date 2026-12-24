"""Descriptive statistics for cleaned life-expectancy data."""

from __future__ import annotations

import pandas as pd


def descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Return common descriptive measures for life expectancy."""
    # Ignore les valeurs manquantes ; sans observations, les mesures seraient
    # impossibles à interpréter et on signale explicitement le problème.
    values = data["life_expectancy"].dropna()
    if values.empty:
        raise ValueError("No life-expectancy observations are available.")

    # mode() peut retourner plusieurs valeurs : le rapport affiche la première.
    modes = values.mode()
    return pd.DataFrame(
        {
            # Résumé de tendance centrale, de dispersion, d'étendue et de quartiles.
            "measure": [
                "count",
                "mean",
                "median",
                "mode",
                "minimum",
                "maximum",
                "standard_deviation",
                "variance",
                "q1",
                "q2",
                "q3",
            ],
            "value": [
                values.count(),
                values.mean(),
                values.median(),
                modes.iloc[0],
                values.min(),
                values.max(),
                values.std(),
                values.var(),
                values.quantile(0.25),
                values.quantile(0.50),
                values.quantile(0.75),
            ],
        }
    )


def correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate correlations between year and life expectancy."""
    # Le coefficient de Pearson mesure ici une association linéaire descriptive ;
    # à lui seul, il ne permet pas de conclure à une relation de causalité.
    numeric = data[["year", "life_expectancy"]].apply(
        pd.to_numeric, errors="coerce"
    )
    return numeric.corr(method="pearson")


def country_summary(data: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return country values and their difference from the selected-year mean."""
    # Filtre l'année demandée, puis compare chaque valeur à la moyenne de cette année.
    selected = data.loc[data["year"].eq(year), ["country", "code", "life_expectancy"]]
    # Retourne un tableau vide, mais avec la colonne attendue, si l'année est absente.
    if selected.empty:
        return selected.assign(difference_from_mean=pd.Series(dtype="float64"))
    selected = selected.copy()
    selected["difference_from_mean"] = (
        selected["life_expectancy"] - selected["life_expectancy"].mean()
    )
    # Classe du niveau le plus élevé au plus faible pour faciliter la comparaison.
    return selected.sort_values("life_expectancy", ascending=False).reset_index(
        drop=True
    )
