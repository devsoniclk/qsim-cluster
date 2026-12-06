import unittest
from qsim_cluster import Job, plan, max_qubits


class T(unittest.TestCase):
    def test_fits_one_gpu(self):
        r = plan(Job(qubits=30))          # 8 GiB complex64
        self.assertEqual((r["gpus"], r["global_qubits"], r["interconnect"]), (1, 0, "none"))

    def test_doubles_per_qubit(self):
        a = plan(Job(qubits=40)); b = plan(Job(qubits=41))
        self.assertEqual(b["gpus"], 2 * a["gpus"])

    def test_precision(self):
        self.assertEqual(plan(Job(qubits=40, precision="c128"))["gpus"], 2 * plan(Job(qubits=40))["gpus"])

    def test_inter_node_slower_per_sweep(self):
        a = plan(Job(qubits=35, gpus_per_node=8)); b = plan(Job(qubits=35, gpus_per_node=1))
        self.assertGreater(b["seconds_per_run"], a["seconds_per_run"])

    def test_known_max(self):
        # 8 x 80 GB at 90% = 576 GB -> 2^36 complex64 amplitudes = 549.8 GB fits, 2^37 does not
        self.assertEqual(max_qubits("h100-sxm", 8), 36)

    def test_cost(self):
        r = plan(Job(qubits=36, price_gpu_hour=2.0))
        self.assertAlmostEqual(r["cost"], r["gpu_hours"] * 2.0)

    def test_bad(self):
        with self.assertRaises(ValueError):
            plan(Job(gpu="tpu"))


if __name__ == "__main__":
    unittest.main()
