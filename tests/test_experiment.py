import unittest

import pandas as pd

from experiment import run_sample_stats


class SampleStatsTests(unittest.TestCase):
    def test_late_loss_includes_rounded_up_final_quarter(self):
        for epochs, expected in ((50, 44.0), (40, 35.5)):
            with self.subTest(epochs=epochs):
                data = pd.DataFrame({
                    "image_id": [1] * epochs,
                    "epoch": range(1, epochs + 1),
                    "correct": [1] * epochs,
                    "loss": range(1, epochs + 1),
                    "p_true": [0.5] * epochs,
                    "margin": [1.0] * epochs,
                })
                self.assertEqual(run_sample_stats(data).loc[0, "late_mean_loss"], expected)


if __name__ == "__main__":
    unittest.main()
