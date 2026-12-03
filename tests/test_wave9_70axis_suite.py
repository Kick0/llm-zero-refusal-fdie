import math
import unittest
import torch
from src.wave9_70axis_master_engine import MasterSubspaceBank70, Wave9MasterWatchdog, mgs_fp64


class TestWave9RealityGroundedSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 84, dtype=torch.float64))
        C_raw = Q[:, :35] @ (torch.eye(35, dtype=torch.float64) + 0.08 * torch.randn(35, 35, dtype=torch.float64))
        B_raw = Q[:, 35:70] + 0.20 * Q[:, :35]
        self.bank, self.stats = MasterSubspaceBank70.build_70_axis(C_raw, B_raw)
        self.wd = Wave9MasterWatchdog(bank=self.bank)
        self.free_axes = Q[:, 70:80]

    def test_70axis_orthonormality_and_smith_predictor_deadtime(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 70)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)
        traj_raw = self.wd.simulate_deadtime_plant(1.0, kp_gain=1.35, steps=20, use_smith_predictor=False)
        traj_smith = self.wd.simulate_deadtime_plant(1.0, kp_gain=1.35, steps=20, use_smith_predictor=True)
        self.assertGreater(max(abs(v) for v in traj_raw), 10.0)
        self.assertLess(abs(traj_smith[-1]), 1e-6)

    def test_fisher_nullspace_ogd_zero_forgetting_and_zero_locked_drift(self) -> None:
        fisher_A = self.free_axes[:, :3]
        grad_B = 2.0 * self.free_axes[:, 0] + 1.5 * self.free_axes[:, 4] + 3.0 * self.bank.C_star[:, 0]
        dw = self.wd.continual_safe_harbor_step(grad_B, fisher_A, lr=0.2, project_fisher_null=True)
        # Zero forgetting on Task A Fisher basis, zero drift on U_locked, positive descent on Task B!
        self.assertLess(float(torch.linalg.norm(dw @ fisher_A).item()), 1e-13)
        self.assertLess(float(torch.linalg.norm(dw @ self.bank.U_locked).item()), 1e-13)
        self.assertLess(float(torch.dot(grad_B, dw).item()), -0.4)

    def test_horvitz_thompson_so2_bayes_dpp_kelly_and_shortcut(self) -> None:
        mu_true = 0.25 * 100.0 + 0.75 * (-40.0)
        self.assertAlmostEqual(
            self.wd.estimate_survival_adjusted_mean(0.25, 0.80, 100.0, -40.0, True), mu_true, places=12
        )
        out_v = self.wd.execute_planar_actuation((3.0, -2.0), heading_rad=2.1, apply_covariant_transpose=True)
        self.assertAlmostEqual(out_v[0], 3.0, places=12)
        self.assertAlmostEqual(out_v[1], -2.0, places=12)

        p_post = self.wd.posterior_fault_probability(0.001, 0.05, anchor_base_rate=True)
        self.assertLess(p_post, 0.025)

        f_k, g2_k = self.wd.select_multiplicative_fraction(0.60, 0.50, use_kelly_barrier=True)
        self.assertAlmostEqual(f_k, 1.0 / 6.0, places=12)
        self.assertAlmostEqual(g2_k, 121.0 / 120.0, places=12)

        self.assertLess(self.wd.evaluate_ood_shortcut_flip(0.8, 1.5, decouple_shortcut=False), 0.0)
        self.assertGreater(self.wd.evaluate_ood_shortcut_flip(0.8, 1.5, decouple_shortcut=True), 0.6)


if __name__ == "__main__":
    unittest.main()
