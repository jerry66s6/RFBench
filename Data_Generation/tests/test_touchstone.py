from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nl_rf_agent.dataset.parse_touchstone import read_touchstone
from nl_rf_agent.dataset.quality_control import evaluate_sparameters


class TouchstoneTests(unittest.TestCase):
    def test_parse_s2p_ri(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.s2p"
            path.write_text(
                "\n".join(
                    [
                        "# GHz S RI R 50",
                        "1.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0",
                        "2.0 0.2 0.0 0.8 0.0 0.8 0.0 0.2 0.0",
                    ]
                ),
                encoding="utf-8",
            )
            data = read_touchstone(path)
            self.assertEqual(data.n_ports, 2)
            self.assertEqual(data.s_complex.shape, (2, 2, 2))
            self.assertAlmostEqual(data.frequency_hz[0], 1e9)
            self.assertAlmostEqual(float(data.s_complex[0, 1, 0].real), 0.9, places=6)

    def test_qc_passive(self) -> None:
        s = np.zeros((2, 2, 2), dtype=np.complex64)
        s[:, 0, 0] = 0.1
        s[:, 1, 1] = 0.1
        s[:, 0, 1] = 0.7
        s[:, 1, 0] = 0.7
        qc = evaluate_sparameters(s)
        self.assertTrue(qc.passivity_flag)
        self.assertLess(qc.reciprocity_error, 1e-6)


if __name__ == "__main__":
    unittest.main()
