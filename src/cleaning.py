"""Normalize and validate life-expectancy observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "health_data_raw.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "health_data_clean.csv"
COLUMN_RENAMES = {
    "Entity": "country",
    "Code": "code",
    "Year": "year",
    "Life expectancy": "life_expectancy",
}
OUTPUT_COLUMNS = [
    "country",
    "code",
    "year",
    "life_expectancy",
    "was_imputed",
    "is_outlier",
]


def clean_life_expectancy(data: pd.DataFrame) -> pd.DataFrame:
    """Clean OWID observations while preserving flagged statistical outliers.

    Missing values are interpolated only between observed years within the same
    country. Missing values at the beginning or end of a country's series are
    excluded because extrapolation would invent unsupported observations.
    """
    # Vérifie d'abord que le tableau reçu correspond au format OWID attendu.
    missing_columns = set(COLUMN_RENAMES).difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Input data is missing columns: " + ", ".join(sorted(missing_columns))
        )

    # Renomme les champs en snake_case et ne garde que les colonnes utilisées.
    cleaned = data.loc[:, list(COLUMN_RENAMES)].rename(columns=COLUMN_RENAMES).copy()
    cleaned["country"] = cleaned["country"].astype("string").str.strip()
    cleaned["code"] = cleaned["code"].astype("string").str.strip()
    # Convertit les valeurs numériques ; les textes illisibles deviennent manquants.
    cleaned["year"] = pd.to_numeric(cleaned["year"], errors="coerce")
    cleaned["life_expectancy"] = pd.to_numeric(
        cleaned["life_expectancy"], errors="coerce"
    )
    # Écarte les lignes sans identité exploitable et les agrégats OWID, qui
    # n'ont pas de code pays ISO-3 (par exemple « World » ou « Africa »).
    cleaned = cleaned.dropna(subset=["country", "code", "year"])
    cleaned = cleaned.loc[
        cleaned["country"].ne("")
        & cleaned["code"].str.fullmatch(r"[A-Z]{3}", na=False)
    ].copy()
    cleaned["year"] = cleaned["year"].astype("int64")
    # Une seule observation par pays et année ; conserve la dernière en doublon.
    cleaned = cleaned.drop_duplicates(subset=["code", "year"], keep="last")
    cleaned = cleaned.sort_values(["code", "year"]).reset_index(drop=True)

    # Les valeurs hors d'une plage plausible sont rendues manquantes. Les valeurs
    # extrêmes encore plausibles ne sont pas supprimées : elles seront signalées.
    cleaned.loc[
        ~cleaned["life_expectancy"].between(0, 120), "life_expectancy"
    ] = np.nan
    # Marque les valeurs à reconstruire avant de faire l'interpolation.
    cleaned["was_imputed"] = cleaned["life_expectancy"].isna()
    # Interpole entre deux années connues du même pays seulement. limit_area évite
    # d'extrapoler au début ou à la fin de la série, où aucune valeur ne l'appuie.
    cleaned["life_expectancy"] = cleaned.groupby("code", group_keys=False)[
        "life_expectancy"
    ].transform(lambda series: series.interpolate(method="linear", limit_area="inside"))
    # Les valeurs manquantes restantes sont aux extrémités : on les exclut.
    cleaned = cleaned.dropna(subset=["life_expectancy"]).copy()

    # Calcule les quartiles séparément pour chaque année, puis applique la règle
    # IQR : en dessous de Q1 - 1,5*IQR ou au-dessus de Q3 + 1,5*IQR = atypique.
    year_groups = cleaned.groupby("year")["life_expectancy"]
    q1 = year_groups.transform(lambda series: series.quantile(0.25))
    q3 = year_groups.transform(lambda series: series.quantile(0.75))
    iqr = q3 - q1
    cleaned["is_outlier"] = (
        cleaned["life_expectancy"].lt(q1 - 1.5 * iqr)
        | cleaned["life_expectancy"].gt(q3 + 1.5 * iqr)
    )

    # Garde des indicateurs booléens et impose l'ordre final des colonnes.
    cleaned["was_imputed"] = cleaned["was_imputed"].astype(bool)
    cleaned["is_outlier"] = cleaned["is_outlier"].astype(bool)
    return cleaned.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)


def clean_file(
    input_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Read, clean, and write the raw OWID CSV."""
    source = Path(input_path)
    # Explique comment générer le fichier manquant au lieu d'échouer sans contexte.
    if not source.is_file():
        raise FileNotFoundError(
            f"Raw data not found at {source}. Run `python -m src.scraping` first."
        )

    # Charge le CSV brut et transmet son contenu à la fonction de nettoyage.
    cleaned = clean_life_expectancy(pd.read_csv(source))
    destination = Path(output_path)
    # Prépare le dossier processed et exporte les données nettoyées.
    destination.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(destination, index=False, encoding="utf-8")
    return cleaned


def main() -> None:
    # Point d'entrée pratique : nettoyer le fichier par défaut et afficher le bilan.
    cleaned = clean_file()
    print(f"{len(cleaned):,} observations nettoyées dans {CLEAN_DATA_PATH}")
    print(f"Valeurs interpolées : {int(cleaned['was_imputed'].sum()):,}")
    print(f"Valeurs atypiques signalées : {int(cleaned['is_outlier'].sum()):,}")


if __name__ == "__main__":
    main()
