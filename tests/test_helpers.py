import math
import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import overs_to_balls, parse_capacity, minmax


class HelperTests(unittest.TestCase):
    def test_overs_to_balls(self):
        self.assertEqual(overs_to_balls(3.5), 23)
        self.assertEqual(overs_to_balls(4.0), 24)
        self.assertEqual(overs_to_balls(2.2), 14)
        self.assertTrue(math.isnan(overs_to_balls(2.7)))

    def test_capacity_conversion(self):
        values = parse_capacity(pd.Series(["4 GB", "512 MB", "1 TB", "Expandable up to 16 GB", "n/a"]))
        self.assertAlmostEqual(values.iloc[0], 4.0)
        self.assertAlmostEqual(values.iloc[1], 0.5)
        self.assertAlmostEqual(values.iloc[2], 1024.0)
        self.assertAlmostEqual(values.iloc[3], 16.0)
        self.assertTrue(math.isnan(values.iloc[4]))

    def test_minmax(self):
        values = minmax(pd.Series([1, 2, 3]))
        self.assertEqual(values.iloc[0], 0.0)
        self.assertEqual(values.iloc[2], 1.0)


if __name__ == "__main__":
    unittest.main()
