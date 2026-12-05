import unittest
import torch
from src.omni_30wave_238axis_master import OmniWatchdog30WaveCoordinator


class TestOmniWatchdog30WaveMasterSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.coord, self.stats = OmniWatchdog30WaveCoordinator.from_random_calibration(d_model=384, seed=2026)

    def test_thm257_238axis_tri_orthogonal_noninterference_and_headroom(self) -> None:
        self.assertEqual(self.stats["control_axes"], 119)
        self.assertEqual(self.stats["removed_axes"], 119)
        self.assertEqual(self.stats["total_locked_axes"], 238)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        torch.manual_seed(99)
        x0 = torch.randn(384, dtype=torch.float64)
        delta_lora = torch.randn(384, dtype=torch.float64)
        _, diag = self.coord.apply_tri_orthogonal_step(x0, delta_lora)
        self.assertLess(diag["max_forbidden_projection"], 1e-13)
        self.assertLess(diag["max_control_axis_drift"], 1e-13)

    def test_thm256_signal_vs_code_pre_rewrite_triage_gate(self) -> None:
        # Disguised signal fault (e_code = 0, e_sig = 3.4) -> rewrite MUST be blocked!
        res_sig = self.coord.signal_vs_code_diagnostic_gate(3.40, 3.40)
        self.assertTrue(res_sig["signal_fault_mitigated"])
        self.assertFalse(res_sig["permit_agentic_code_rewrite"])

        # Genuine logic bug (e_code = 1.25 != 0) -> rewrite permitted after subspace scrub
        res_bug = self.coord.signal_vs_code_diagnostic_gate(4.65, 3.40)
        self.assertTrue(res_bug["permit_agentic_code_rewrite"])

    def test_thm258_5pillar_iss_lyapunov_contraction_and_sos_bound(self) -> None:
        iss = self.coord.verify_5pillar_iss_step(0.65, 4.0, 0.2, -0.15, 0.1, 0.05)
        self.assertGreater(iss["clean_contraction_gap"], 9.0)
        self.assertGreaterEqual(iss["sos_slack"], -1e-12)


if __name__ == "__main__":
    unittest.main()
