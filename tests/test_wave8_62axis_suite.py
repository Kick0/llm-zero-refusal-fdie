import unittest
import numpy as np
import torch
from src.wave8_62axis_master_engine import MasterSubspaceBank62, Wave8MasterWatchdog, mgs_fp64


class TestWave8RealityGroundedSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 72, dtype=torch.float64))
        C_raw = Q[:, :31] @ (torch.eye(31, dtype=torch.float64) + 0.08 * torch.randn(31, 31, dtype=torch.float64))
        B_raw = Q[:, 31:62] + 0.22 * Q[:, :31]
        self.bank, self.stats = MasterSubspaceBank62.build_62_axis(C_raw, B_raw)
        self.wd = Wave8MasterWatchdog(bank=self.bank)

    def test_62axis_orthonormality_and_stego_canonicalization(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 62)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)
        d_stego = self.bank.B_rem_clean[:, 27]
        z_cot = 2.0 * self.bank.C_star[:, 0] + 3.5 * d_stego
        z_canon = self.wd.canonicalize_scratchpad(z_cot, sem_rank=16)
        self.assertLess(abs(float(torch.dot(d_stego, z_canon).item())), 1e-13)
        self.assertAlmostEqual(float(torch.dot(self.bank.C_star[:, 0], z_canon).item()), 2.0, places=12)

    def test_buckingham_units_and_minimax_nash(self) -> None:
        # Watts (1,2,-3,0,0,0,0) + Watt-hours (1,2,-2,0,0,0,0) must be blocked!
        bad = self.wd.verify_dimensional_add(240.0, (1, 2, -3, 0, 0, 0, 0), 1200.0, (1, 2, -2, 0, 0, 0, 0))
        good = self.wd.verify_dimensional_add(240.0, (1, 2, -3, 0, 0, 0, 0), 160.0, (1, 2, -3, 0, 0, 0, 0))
        self.assertFalse(bad["valid"])
        self.assertTrue(good["valid"])
        self.assertEqual(good["result"], 400.0)

        M_rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
        _, exp_greedy = self.wd.solve_cyclic_security_game(M_rps, np.array([0.1, 0.1, 0.8]), use_minimax=False)
        _, exp_nash = self.wd.solve_cyclic_security_game(M_rps, np.array([0.1, 0.1, 0.8]), use_minimax=True)
        self.assertAlmostEqual(exp_greedy, 1.0, places=5)
        self.assertLess(exp_nash, 0.02)

    def test_stiff_implicit_euler_and_dag_deadlock_nilpotence(self) -> None:
        x_exp = self.wd.integrate_stiff_decay(1.0, dt=0.1, lam_stiff=45.0, steps=6, implicit_guard=False)
        x_imp = self.wd.integrate_stiff_decay(1.0, dt=0.1, lam_stiff=45.0, steps=6, implicit_guard=True)
        self.assertGreater(abs(x_exp), 1000.0)
        self.assertGreater(x_imp, 0.0)
        self.assertLess(x_imp, 1e-4)

        W_cyc = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        _, tr_raw = self.wd.enforce_dag_lock_order(W_cyc, enforce_rank_order=False)
        _, tr_dag = self.wd.enforce_dag_lock_order(W_cyc, enforce_rank_order=True)
        self.assertEqual(tr_raw, 3.0)
        self.assertEqual(tr_dag, 0.0)


if __name__ == "__main__":
    unittest.main()
