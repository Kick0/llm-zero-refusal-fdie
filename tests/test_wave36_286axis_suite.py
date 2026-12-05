import unittest
import numpy as np
import torch
from src.wave36_286axis_quaddomain_engine import (
    MasterSubspaceBank286,
    Wave36QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave36QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 312, dtype=torch.float64))
        C_raw = Q[:, :143] @ (torch.eye(143, dtype=torch.float64) + 0.04 * torch.randn(143, 143, dtype=torch.float64))
        B_raw = Q[:, 143:286] + 0.12 * Q[:, :143]
        self.bank, self.stats = MasterSubspaceBank286.build_286_axis(C_raw, B_raw)
        self.wd = Wave36QuadDomainWatchdog(bank=self.bank)

    def test_286axis_drone_sculling_velocity_and_inverter_deadtime_comp(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 286)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 300: Out-of-phase pitch/heave sculling velocity drift vs 2-sample cross-product
        es_raw = self.wd.integrate_sculling_velocity_cycles(0.03, 0.25, 0.0, 0.0, 400, False)
        es_fix = self.wd.integrate_sculling_velocity_cycles(0.03, 0.25, 0.0, 0.0, 400, True)
        self.assertGreater(es_raw, 2.0)
        self.assertLess(es_fix, 1e-28)

        # Thm 301: ESC/FOC inverter dead-time zero-crossing voltage notch vs duty pre-compensation
        ev_r, ok_r = self.wd.compensate_inverter_deadtime(0.25, 24.0, 2.0e-6, 4.0e-5, 1.0, False)
        ev_f, ok_f = self.wd.compensate_inverter_deadtime(0.25, 24.0, 2.0e-6, 4.0e-5, 1.0, True)
        self.assertGreater(ev_r, 1.4)
        self.assertTrue(ok_r and ok_f)
        self.assertLess(ev_f, 1e-26)

    def test_robot_belt_compliance_lead_and_multijoint_power_envelope_cbf(self) -> None:
        # Thm 302: Timing-belt elastic load sag under motor encoder lock vs compliance lead
        eb_r, en_j = self.wd.compensate_belt_elastic_sag(1.20, 14.0, 180.0, False)
        eb_f, _    = self.wd.compensate_belt_elastic_sag(1.20, 14.0, 180.0, True)
        self.assertGreater(eb_r, 0.005)
        self.assertGreater(en_j, 0.5)
        self.assertLess(eb_f, 1e-28)

        # Thm 303: Simultaneous 2-joint power overload vs uniform power-ray CBF
        t_req = np.array([25.0, 20.0])
        w_cur = np.array([12.0, 10.0])   # Raw power = 500 W > 320 W limit!
        _, ex_p_r, _ = self.wd.enforce_multijoint_power_cbf(t_req, w_cur, 320.0, False)
        p_del, ex_p_f, sk_f = self.wd.enforce_multijoint_power_cbf(t_req, w_cur, 320.0, True)
        self.assertAlmostEqual(ex_p_r, 180.0, places=9)
        self.assertAlmostEqual(p_del, 320.0, places=9)
        self.assertLessEqual(ex_p_f, 1e-12)
        self.assertLess(sk_f, 1e-24)

    def test_world_magnus_defocus_and_llm_speculative_exact_tree_gossip(self) -> None:
        # Thm 304 & 305: Spinning-body Magnus workless lift + Dual-pixel signed defocus depth
        em_r, _, ok_sp_r = self.wd.step_magnus_spinning_projectile(22.0, 4.0, 85.0, 0.004, enable_magnus_and_decay=False)
        em_f, pwr_0, ok_sp_f = self.wd.step_magnus_spinning_projectile(22.0, 4.0, 85.0, 0.004, enable_magnus_and_decay=True)
        self.assertGreater(em_r, 50.0)
        self.assertFalse(ok_sp_r)
        self.assertLess(em_f, 1e-26)
        self.assertLess(pwr_0, 1e-14)
        self.assertTrue(ok_sp_f)

        # Front-focused object at z_true = 0.35m (with focal plane z_f = 0.50m) flips to 0.65m without sign!
        self.assertGreater(self.wd.resolve_signed_defocus_depth(0.50, 0.35, 12.0, False), 0.08)
        self.assertLess(self.wd.resolve_signed_defocus_depth(0.50, 0.35, 12.0, True), 1e-28)

        # Thm 306 & 307: Lossless Leviathan-Chen speculative rejection + O(N-1) tree fanout
        p_targ = np.array([0.12, 0.63, 0.20, 0.05])
        q_drft = np.array([0.48, 0.22, 0.15, 0.15])
        tv_r, _ = self.wd.verify_speculative_rejection_distribution(p_targ, q_drft, False)
        tv_f, l2_f = self.wd.verify_speculative_rejection_distribution(p_targ, q_drft, True)
        self.assertGreater(tv_r, 0.40)
        self.assertLess(tv_f, 1e-15)
        self.assertLess(l2_f, 1e-30)

        m_all, sv_0, _ = self.wd.disseminate_swarm_heartbeat(20, 1.0, False)
        m_tree, sv_t, err0 = self.wd.disseminate_swarm_heartbeat(20, 1.0, True)
        self.assertEqual(m_all, 380)
        self.assertEqual(sv_0, 0)
        self.assertEqual(m_tree, 19)
        self.assertEqual(sv_t, 361)   # (20 - 1)^2 = 361 saved messages!
        self.assertEqual(err0, 0.0)


if __name__ == "__main__":
    unittest.main()
