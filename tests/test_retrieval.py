"""검증 결과, 열 선택, 동점 및 K별 분모 회귀 검사."""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from embedding_study import recall, SEED  # noqa: E402
from analyze_job import intervals  # noqa: E402


class TestStudy(unittest.TestCase):
    def test_denominator_and_ties(self):
        # 120개 동점 후보. 첫 질의의 정답은 1번과 12번, 두 번째는 11번뿐이다.
        mask = np.zeros((2, 120), dtype=bool)
        mask[0, [0, 11]] = True
        mask[1, 10] = True
        z = np.tile(np.array([1.0, 2.0, 3.0]), (122, 1))
        np.testing.assert_allclose(recall(z, mask), [[50, 0], [100, 100]])

    def test_draws(self):
        indices = np.random.default_rng(SEED).random((100, 128)).argsort(axis=1)[:, :32]
        self.assertTrue(all(len(set(c)) == 32 for c in indices))
        self.assertEqual(
            sorted(indices[0] + 1),
            [
                2,
                6,
                24,
                26,
                41,
                44,
                46,
                50,
                53,
                58,
                63,
                67,
                72,
                73,
                80,
                82,
                83,
                85,
                90,
                92,
                96,
                98,
                100,
                105,
                109,
                111,
                113,
                118,
                124,
                125,
                126,
                128,
            ],
        )

    def test_paired_means(self):
        d = {}
        with (ROOT / "report/시드별.csv").open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if row["차원"] == "32" and row["층"] == "3":
                    d[row["조건"], int(row["시드"])] = float(row["R10"])
        self.assertEqual(len(d), 25)
        for left, right, expected in [
            ("DW", "F", 9.457706),
            ("D", "F", 8.466789),
            ("DW", "D", 0.990918),
            ("DW", "W", 9.571643),
        ]:
            delta = np.array([[d[left, s] - d[right, s]] for s in range(42, 47)])
            actual = intervals(delta, np.ones((1, 1)))
            self.assertAlmostEqual(actual[0], expected, places=5)
            if right == "D":
                self.assertEqual(actual[6], 3)
                self.assertAlmostEqual(actual[2], -0.740973, places=5)


if __name__ == "__main__":
    unittest.main()
