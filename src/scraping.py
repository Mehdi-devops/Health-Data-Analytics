"""Download life-expectancy data from Our World in Data."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# OWID publie directement les observations en CSV ; la page HTML sert à lire
# le titre de la source, et le fichier Grapher fournit les données tabulaires.
DATA_URL = "https://ourworldindata.org/grapher/life-expectancy.csv"
SOURCE_PAGE_URL = "https://ourworldindata.org/life-expectancy"
RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "health_data_raw.csv"
EXPECTED_COLUMNS = {"Entity", "Code", "Year", "Life expectancy"}


def fetch_source_title(timeout: int = 30) -> str:
    """Return the title of the OWID indicator page using its HTML metadata."""
    # On lit la page web avec Requests, puis BeautifulSoup extrait son titre HTML.
    response = requests.get(
        SOURCE_PAGE_URL,
        timeout=timeout,
        headers={"User-Agent": "health-data-analytics educational project"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    if soup.title is None or not soup.title.get_text(strip=True):
        raise ValueError(f"No page title found at {SOURCE_PAGE_URL}")
    return soup.title.get_text(" ", strip=True)


def download_life_expectancy(timeout: int = 60) -> pd.DataFrame:
    """Fetch and validate the official OWID CSV export."""
    # Lève une erreur si le serveur répond avec un code HTTP d'échec.
    response = requests.get(
        DATA_URL,
        timeout=timeout,
        headers={"User-Agent": "health-data-analytics educational project"},
    )
    response.raise_for_status()
    # BytesIO permet à Pandas de lire directement le contenu CSV reçu.
    data = pd.read_csv(BytesIO(response.content))
    # Vérifie le schéma avant de continuer, pour détecter un changement côté OWID.
    missing_columns = EXPECTED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "The OWID CSV schema changed; missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    # Ne conserve que les champs utiles au projet, dans un ordre prévisible.
    return data.loc[:, ["Entity", "Code", "Year", "Life expectancy"]]


def save_raw_data(
    data: pd.DataFrame, output_path: str | Path = RAW_DATA_PATH
) -> Path:
    """Save raw observations as UTF-8 CSV and return the destination path."""
    destination = Path(output_path)
    # Crée data/raw si nécessaire ; le CSV brut conserve les noms OWID d'origine.
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False, encoding="utf-8")
    return destination


def main() -> None:
    # Exécution autonome : lire la source, télécharger les données, puis les archiver.
    title = fetch_source_title()
    data = download_life_expectancy()
    path = save_raw_data(data)
    print(f"Source : {title}")
    print(f"{len(data):,} observations enregistrées dans {path}")


if __name__ == "__main__":
    main()
