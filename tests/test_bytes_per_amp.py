"""Tests for bytes_per_amp: bytes per amplitude for each precision."""

import unittest

from qsim_cluster.model import bytes_per_amp


class BytesPerAmpTest(unittest.TestCase):
    def test_c64_state_vector_takes_eight_bytes_per_amplitude(self):
        self.assertEqual(bytes_per_amp("c64"), 8)

    def test_c128_state_vector_takes_sixteen_bytes_per_amplitude(self):
        self.assertEqual(bytes_per_amp("c128"), 16)

    def test_an_unknown_precision_is_refused_rather_than_guessed(self):
        with self.assertRaises(ValueError):
            bytes_per_amp("c32")


if __name__ == "__main__":
    unittest.main()
