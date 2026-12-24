import unittest

import pandas as pd

from src.cleaning import clean_life_expectancy


class CleanLifeExpectancyTests(unittest.TestCase):
    def test_interpolates_internal_missing_value_and_deduplicates(self) -> None:
        raw = pd.DataFrame(
            {
                "Entity": ["Example", "Example", "Example", "Example", "World"],
                "Code": ["EXM", "EXM", "EXM", "EXM", "OWID_WRL"],
                "Year": [2000, 2001, 2001, 2002, 2000],
                "Life expectancy": [60.0, None, None, 66.0, 70.0],
            }
        )

        cleaned = clean_life_expectancy(raw)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned.loc[1, "life_expectancy"], 63.0)
        self.assertTrue(cleaned.loc[1, "was_imputed"])
        self.assertFalse(cleaned["is_outlier"].any())

    def test_does_not_extrapolate_missing_edge_values(self) -> None:
        raw = pd.DataFrame(
            {
                "Entity": ["Example", "Example"],
                "Code": ["EXM", "EXM"],
                "Year": [2000, 2001],
                "Life expectancy": [None, 62.0],
            }
        )

        cleaned = clean_life_expectancy(raw)

        self.assertEqual(cleaned["year"].tolist(), [2001])
        self.assertFalse(cleaned["was_imputed"].any())

    def test_flags_but_preserves_iqr_outliers(self) -> None:
        raw = pd.DataFrame(
            {
                "Entity": ["A", "B", "C", "D", "E"],
                "Code": ["AAA", "BBB", "CCC", "DDD", "EEE"],
                "Year": [2020] * 5,
                "Life expectancy": [60.0, 61.0, 62.0, 63.0, 100.0],
            }
        )

        cleaned = clean_life_expectancy(raw)

        outlier = cleaned.loc[cleaned["code"].eq("EEE")].iloc[0]
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(outlier["life_expectancy"], 100.0)
        self.assertTrue(outlier["is_outlier"])


if __name__ == "__main__":
    unittest.main()
