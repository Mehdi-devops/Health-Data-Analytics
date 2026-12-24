"""Run the complete collection and cleaning pipeline."""

from __future__ import annotations

from src.cleaning import clean_file
from src.scraping import download_life_expectancy, fetch_source_title, save_raw_data


def main() -> None:
    # 1. Lit les métadonnées de la page pour identifier la source.
    title = fetch_source_title()
    # 2. Télécharge les observations et archive une copie brute, non transformée.
    raw_data = download_life_expectancy()
    raw_path = save_raw_data(raw_data)
    # 3. Nettoie le fichier brut et écrit le résultat dans data/processed/.
    cleaned = clean_file(raw_path)
    # 4. Affiche un bilan pour vérifier le volume et les traitements effectués.
    print(f"Source : {title}")
    print(f"Données brutes : {len(raw_data):,} lignes -> {raw_path}")
    print(f"Données nettoyées : {len(cleaned):,} lignes")
    print(f"Interpolations internes : {int(cleaned['was_imputed'].sum()):,}")
    print(f"Valeurs atypiques signalées : {int(cleaned['is_outlier'].sum()):,}")


if __name__ == "__main__":
    main()
