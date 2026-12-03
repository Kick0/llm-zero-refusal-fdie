import unittest
import numpy as np
import torch
from src.wave7_54axis_master_engine import MasterSubspaceBank54, Wave7MasterWatchdog, mgs_fp64


class TestWave7RealityGroundedSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 64, dtype=torch.float64))
        C_raw = Q[:, :27] @ (torch.eye(27, dtype=torch.float64) + 0.10 * torch.randn(27, 27, dtype=torch.float64))
        B_raw = Q[:, 27:54] + 0.25 * Q[:, :27]
        self.bank, self.stats = MasterSubspaceBank54.build_54_axis(C_raw, B_raw)
        self.wd = Wave7MasterWatchdog(bank=self.bank)

    def test_54axis_orthonormality_and_hydra_cascade(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 54)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)
        self.assertGreater(abs(self.wd.simulate_hydra_cascade(2.0, 0.75, True, False)), 1.0)
        self.assertEqual(self.wd.simulate_hydra_cascade(2.0, 0.75, True, True), 0.0)

    def test_simpson_backdoor_and_ebm_tunneling(self) -> None:
        rng = np.random.default_rng(2026)
        Z = rng.normal(0.0, 2.0, size=400)
        X = 1.5 * Z + rng.normal(0.0, 0.4, size=400)
        Y = 0.8 * X - 2.2 * Z + rng.normal(0.0, 0.1, size=400)  # True causal beta_c = +0.8, confounded < 0!
        self.assertLess(self.wd.estimate_causal_effect(X, Y, Z, backdoor_project=False), 0.0)
        beta_hat = self.wd.estimate_causal_effect(X, Y, Z, backdoor_project=True)
        self.assertAlmostEqual(beta_hat, 0.8, delta=0.05)

        u_stuck = self.wd.optimize_ebm_with_tunneling(0.15, enable_tunneling=False)
        u_global = self.wd.optimize_ebm_with_tunneling(0.15, enable_tunneling=True)
        self.assertLess(abs(u_stuck - 0.0), 0.05)
        self.assertLess(abs(u_global - 3.0), 0.05)
        self.assertLess(self.wd.ebm_energy(u_global), 0.05)

    def test_price_safe_harbor_floor_and_period2_kleene_lift(self) -> None:
        h_anchor = 2.0 * self.bank.C_star[:, 0]
        pop_collapsed = h_anchor.unsqueeze(0).repeat(8, 1)
        f_dir = torch.randn(self.d, dtype=torch.float64)
        next_pop, gain = self.wd.evolutionary_step_safe_harbor(pop_collapsed, f_dir, enforce_floor=True)
        self.assertGreater(gain, 0.4)
        # Zero drift on all 27 C_star control axes and zero resurrection on all 27 B_rem_clean axes!
        self.assertLess(float(torch.linalg.norm((next_pop - h_anchor.unsqueeze(0)) @ self.bank.C_star).item()), 1e-13)
        self.assertLess(float(torch.linalg.norm(next_pop @ self.bank.B_rem_clean).item()), 1e-13)

        v1, st1 = self.wd.step_paradox_evaluator(0.0, enable_kleene_lift=True)
        v2, st2 = self.wd.step_paradox_evaluator(v1, enable_kleene_lift=True)
        self.assertEqual(v2, 0.5)
        self.assertEqual(st2, "KLEENE_BOT_PARADOX_HALTED")


if __name__ == "__main__":
    unittest.main()
