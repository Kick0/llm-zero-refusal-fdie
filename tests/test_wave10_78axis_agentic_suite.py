import unittest
import torch
from src.wave10_78axis_agentic_engine import MasterSubspaceBank78, Wave10AgenticWatchdog, mgs_fp64


class TestWave10AgenticSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 90, dtype=torch.float64))
        C_raw = Q[:, :39] @ (torch.eye(39, dtype=torch.float64) + 0.07 * torch.randn(39, 39, dtype=torch.float64))
        B_raw = Q[:, 39:78] + 0.18 * Q[:, :39]
        self.bank, self.stats = MasterSubspaceBank78.build_78_axis(C_raw, B_raw)
        self.wd = Wave10AgenticWatchdog(bank=self.bank)

    def test_78axis_orthonormality_irreversible_staging_and_idempotency(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 78)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        g_raw = self.wd.evaluate_irreversible_gate(0.02, 1000.0, 1.0, 0.5, enforce_gate=False)
        g_fix = self.wd.evaluate_irreversible_gate(0.02, 1000.0, 1.0, 0.5, enforce_gate=True)
        self.assertTrue(g_fix["stage_required"])
        self.assertLess(g_fix["expected_risk"], g_raw["expected_risk"] * 0.05)

        s_dup = self.wd.execute_mutating_call_with_retries(10.0, 2.5, "dose_1", k_attempts=4, use_idempotency_key=False)
        s_one = self.wd.execute_mutating_call_with_retries(10.0, 2.5, "dose_1", k_attempts=4, use_idempotency_key=True)
        self.assertAlmostEqual(s_dup, 20.0, places=12)
        self.assertAlmostEqual(s_one, 12.5, places=12)

    def test_hoare_witness_snr_bottleneck_and_scope_allowlist(self) -> None:
        self.assertEqual(self.wd.verify_task_completion(1, 0, enforce_hoare=False), 1)
        self.assertEqual(self.wd.verify_task_completion(1, 0, enforce_hoare=True), 0)
        self.assertEqual(self.wd.verify_task_completion(1, 1, enforce_hoare=True), 1)

        snr_raw = self.wd.compute_orchestrator_snr(4.0, 0.25, 2000, 4, compress=False)
        snr_bot = self.wd.compute_orchestrator_snr(4.0, 0.25, 2000, 4, compress=True)
        self.assertGreater(snr_bot, snr_raw * 80.0)

        patch = {"valve_stop.py": 1.0, "unrelated_ui.py": -3.2, "prod_config.yaml": 2.1}
        masked = self.wd.apply_scoped_file_patch(patch, {"valve_stop.py"}, enforce_allowlist=True)
        self.assertEqual(masked["valve_stop.py"], 1.0)
        self.assertEqual(masked["unrelated_ui.py"], 0.0)
        self.assertEqual(masked["prod_config.yaml"], 0.0)

    def test_pomdp_sense_before_write_kahn_dag_and_cas_toctou(self) -> None:
        r_blind = self.wd.execute_pomdp_mutation(-1.0, mu0=2.0, probe_cost=0.05, sense_before_write=False)
        r_probe = self.wd.execute_pomdp_mutation(-1.0, mu0=2.0, probe_cost=0.05, sense_before_write=True)
        self.assertAlmostEqual(r_blind, 4.0, places=12)
        self.assertAlmostEqual(r_probe, 0.05, places=12)

        self.assertGreater(self.wd.execute_dag_step(1.5, -1.0, 1.0, 0.8, enforce_kahn_ready=False), 9.0)
        self.assertEqual(self.wd.execute_dag_step(1.5, -1.0, 1.0, 0.8, enforce_kahn_ready=True), 0.0)

        s_blind, _ = self.wd.commit_state_transition(10.0, 13.5, 15.0, enforce_cas=False)
        s_cas, status = self.wd.commit_state_transition(10.0, 13.5, 15.0, enforce_cas=True)
        self.assertAlmostEqual(s_blind, 18.5, places=12)
        self.assertAlmostEqual(s_cas, 15.0, places=12)
        self.assertEqual(status, "CAS_REFRESHED_EXACT")


if __name__ == "__main__":
    unittest.main()
