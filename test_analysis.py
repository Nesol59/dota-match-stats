import unittest
import pandas as pd
import numpy as np
from analyze import load, summarize, validate


def sample():
    team = [1] * 5 + [-1] * 5 + [0] * 103
    return pd.DataFrame([[1, 1, 2, 3] + team, [-1, 1, 2, 3] + team])


class Checks(unittest.TestCase):
    def test_pair(self):
        data, table = summarize(sample(), {i: str(i) for i in range(1, 11)})
        radiant = data["sides"]["Radiant"]
        self.assertEqual(radiant["picks"][0][1], 2)
        self.assertEqual(radiant["wins"][0][1], 1)
        self.assertEqual(radiant["picks"][0][5], 0)
        self.assertEqual(table.iloc[0].win_pct, 50)
        self.assertTrue(table.query("games == 0").win_pct.isna().all())

    def test_invalid_rows(self):
        for column, value in [(0, 0), (4, 0), (6, 7), (10, 1)]:
            bad = sample()
            bad.iloc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate(bad)

    def test_empty(self):
        with self.assertRaises(ValueError):
            validate(pd.DataFrame())

    def test_missing_names(self):
        with self.assertRaises(ValueError):
            summarize(sample(), {})

    def test_archive(self):
        frame, names = load()
        data, table = summarize(frame, names)
        self.assertEqual(len(frame), 102944)
        self.assertEqual(len(data["heroes"]), 111)
        all_heroes = table[table.side == "All"]
        self.assertEqual(all_heroes.games.sum(), 10 * len(frame))
        self.assertEqual(all_heroes.wins.sum(), 5 * len(frame))
        for side in data["sides"].values():
            for key in ("picks", "wins"):
                matrix = np.array(side[key])
                np.testing.assert_array_equal(matrix, matrix.T)
                np.testing.assert_array_equal(matrix.sum(axis=1), 5 * matrix.diagonal())
        mirana = all_heroes[all_heroes.hero == "Mirana"].iloc[0]
        self.assertEqual((mirana.games, mirana.wins), (35582, 19677))
        self.assertEqual(all_heroes.nlargest(1, "win_pct").iloc[0].hero, "Omniknight")
