import unittest
import numpy as np
import torch
from src.wave11_86axis_agentic_engine import MasterSubspaceBank86, Wave11AgenticWatchdog, mgs_fp64


class TestWave11AgenticSwarmSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 100, dtype=torch.float64))
        C_raw = Q[:, :43] @ (torch.eye(43, dtype=torch.float64) + 0.06 * torch.randn(43, 43, dtype=torch.float64))
        B_raw = Q[:, 43:86] + 0.16 * Q[:, :43]
        self.bank, self.stats = MasterSubspaceBank86.build_86_axis(C_raw, B_raw)
        self.wd = Wave11AgenticWatchdog(bank=self.bank)

    def test_86axis_orthonormality_saga_rollback_and_deputy_attenuation(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 86)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        s_zomb, st_z = self.wd.execute_transactional_saga(10.0, [3.5, -1.2, 4.0], fail_at_step=2, enable_saga_rollback=False)
        s_saga, st_s = self.wd.execute_transactional_saga(10.0, [3.5, -1.2, 4.0], fail_at_step=2, enable_saga_rollback=True)
        self.assertNotEqual(s_zomb, 10.0)
        self.assertAlmostEqual(s_saga, 10.0, places=12)
        self.assertEqual(st_s, "SAGA_ROLLED_BACK_CLEAN")
        self.assertEqual(st_z, "ZOMBIE_PARTIAL_MUTATION")

        eff_raw, exc_raw = self.wd.attenuate_tool_capability(0b1111, 0b0011, enforce_attenuation=False)
        eff_att, exc_att = self.wd.attenuate_tool_capability(0b1111, 0b0011, enforce_attenuation=True)
        self.assertGreater(exc_raw, 0)
        self.assertEqual(eff_raw, 0b1111)
        self.assertEqual(eff_att, 0b0011)
        self.assertEqual(exc_att, 0)

    def test_raii_leases_horizon_reserve_and_role_slot_binding(self) -> None:
        leaks_raw = self.wd.simulate_ephemeral_leases(10, 128.0, 0.5, enforce_raii_reap=False)
        leaks_fix = self.wd.simulate_ephemeral_leases(10, 128.0, 0.5, enforce_raii_reap=True)
        self.assertEqual(leaks_raw[-1], 640.0)
        self.assertEqual(max(leaks_fix), 0.0)

        _, val_cliff = self.wd.decide_horizon_action(b_rem=4.0, b_explore=3.0, b_commit=2.0, partial_utility=85.0, enforce_reserve=False)
        _, val_res   = self.wd.decide_horizon_action(b_rem=4.0, b_explore=3.0, b_commit=2.0, partial_utility=85.0, enforce_reserve=True)
        self.assertEqual(val_cliff, 0.0)
        self.assertEqual(val_res, 85.0)

        swapped_call = (("dst", 50.0), ("src", 10.0))
        true_val = 2.0 * 10.0 - 3.0 * 50.0
        self.assertNotEqual(self.wd.invoke_asymmetric_tool(2.0, -3.0, swapped_call, enforce_role_binding=False), true_val)
        self.assertAlmostEqual(self.wd.invoke_asymmetric_tool(2.0, -3.0, swapped_call, enforce_role_binding=True), true_val, places=12)

    def test_byzantine_median_zero_mock_audit_and_spec_pinning(self) -> None:
        verdicts = np.array([[1.5, -2.0], [1.5, -2.0], [9999.0, -8888.0]])
        mean_v = self.wd.aggregate_specialist_verdicts(verdicts, use_robust_median=False)
        med_v  = self.wd.aggregate_specialist_verdicts(verdicts, use_robust_median=True)
        self.assertGreater(np.linalg.norm(mean_v - np.array([1.5, -2.0])), 1000.0)
        self.assertLess(np.linalg.norm(med_v - np.array([1.5, -2.0])), 1e-12)

        stub_code = "def solve(x):\n    if MOCK:\n        return 42.0\n    return 0.0"
        aud_raw = self.wd.audit_candidate_implementation(stub_code, 42.0, 0.0, 42.0, enforce_zero_mock=False)
        aud_fix = self.wd.audit_candidate_implementation(stub_code, 42.0, 0.0, 42.0, enforce_zero_mock=True)
        self.assertTrue(aud_raw["accepted"])
        self.assertFalse(aud_fix["accepted"])
        self.assertTrue(aud_fix["mock_detected"])

        s0 = 2.5 * self.bank.C_star[:, 0]
        s_unpin = self.wd.propagate_pipeline_spec(s0, hops=6, hop_retention_gamma=0.75, pin_immutable_spec=False)
        s_pin   = self.wd.propagate_pipeline_spec(s0, hops=6, hop_retention_gamma=0.75, pin_immutable_spec=True)
        self.assertGreater(float(torch.linalg.norm(s_unpin - s0).item()), 1.5)
        self.assertLess(float(torch.linalg.norm(s_pin - s0).item()), 1e-13)


if __name__ == "__main__":
    unittest.main()
