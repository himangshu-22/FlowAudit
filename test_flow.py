import unittest
import numpy as np
import pandas as pd
from train import demo
from engine import features, fit, score, monitor, groups, MODES


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, b, c = demo()
        cls.bundle = fit(a.iloc[:3000], b.iloc[:3000], a.iloc[3000:5000], 6)
        cls.sample = c.head(600)

    def test_no_label_leak(self):
        d = self.sample
        np.testing.assert_array_equal(groups(d), groups(d.assign(Label="other")))

    def test_schema(self):
        with self.assertRaises(ValueError):
            features(self.sample.drop(columns=["Flow Duration"]))

    def test_stream(self):
        b = self.bundle
        m = monitor(b)
        d = self.sample
        full = score(b, d, monitor(b))
        parts = pd.concat(
            [
                score(b, part, m)
                for idx in np.array_split(np.arange(len(d)), 3)
                for part in [d.iloc[idx]]
            ],
            ignore_index=True,
        )
        pd.testing.assert_frame_equal(full, parts)
        for mode in MODES[-2:]:
            self.assertTrue((full[mode] >= full["Random Forest"]).all())

    def test_burst(self):
        m = monitor(self.bundle)
        m.run(np.ones(3000))
        self.assertEqual(m.threshold_updates, 0)
