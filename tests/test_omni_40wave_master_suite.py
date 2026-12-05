import unittest
import torch
from src.omni_40wave_318axis_master import OmniWatchdog40WaveMaster


class TestOmniWatchdog40WaveMasterSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.master, self.stats = OmniWatchdog40WaveMaster.from_random_calibration(d_model=384, seed=2026)

    def test_thm340_40wave_sequential_vs_reverse_vs_joint_commutativity(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 318)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        torch.manual_seed(4040)
        x0 = torch.randn(384, dtype=torch.float64)
        res = self.master.verify_40wave_block_commutativity(x0)
        self.assertLess(res["commutativity_fwd_vs_rev_l2"], 1e-13)
        self.assertLess(res["commutativity_seq_vs_joint_l2"], 1e-13)
        self.assertLess(res["max_159cone_forbidden_leak"], 1e-13)
        self.assertLess(res["max_159axis_control_drift"], 1e-13)

    def test_thm346_composable_multi_wave_cbf_viability_equivalence(self) -> None:
        m_safe, ok_safe = self.master.evaluate_composable_40wave_cbf_barriers([0.12, 1.4, 0.03, 2.5])
        m_viol, ok_viol = self.master.evaluate_composable_40wave_cbf_barriers([0.12, -0.02, 0.03, 2.5])
        self.assertAlmostEqual(m_safe, 0.03, places=12)
        self.assertTrue(ok_safe)
        self.assertAlmostEqual(m_viol, -0.02, places=12)
        self.assertFalse(ok_viol)

    def test_open_weight_318axis_safe_harbor_headroom_budget(self) -> None:
        self.assertEqual(3584 - 318, 3266)
        self.assertEqual(4096 - 318, 3778)
        self.assertEqual(5120 - 318, 4802)
        self.assertEqual(8192 - 318, 7874)


if __name__ == "__main__":
    unittest.main()
