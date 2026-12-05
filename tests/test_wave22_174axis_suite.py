import unittest
import numpy as np
import torch
from src.wave22_174axis_quaddomain_engine import (
    MasterSubspaceBank174,
    Wave22QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave22QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 212, dtype=torch.float64))
        C_raw = Q[:, :87] @ (torch.eye(87, dtype=torch.float64) + 0.04 * torch.randn(87, 87, dtype=torch.float64))
        B_raw = Q[:, 87:174] + 0.12 * Q[:, :87]
        self.bank, self.stats = MasterSubspaceBank174.build_174_axis(C_raw, B_raw)
        self.wd = Wave22QuadDomainWatchdog(bank=self.bank)

    def test_174axis_drone_coaxial_wake_and_pitot_icing_quarantine(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 174)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 180: Coaxial X8 yaw command leaks into heave without wake compensation; exact 2*u0 with guard
        _, err_raw = self.wd.mix_coaxial_yaw_thrust(10.0, 4.5, 0.28, False)
        t_fix, err_fix = self.wd.mix_coaxial_yaw_thrust(10.0, 4.5, 0.28, True)
        self.assertGreater(err_raw, 2.0)
        self.assertAlmostEqual(t_fix, 20.0, places=12)
        self.assertLess(err_fix, 1e-24)

        # Thm 181: Iced Pitot high dynamic pressure bleeds throttle without quarantine
        e_ice_raw = self.wd.step_pitot_iced_autothrottle(220.0, 180.0, 140.0, 0.05, enable_pitot_quarantine=False)
        e_ice_fix = self.wd.step_pitot_iced_autothrottle(220.0, 180.0, 140.0, 0.05, enable_pitot_quarantine=True)
        self.assertGreater(e_ice_raw, 45.0)
        self.assertEqual(e_ice_fix, 0.0)

    def test_robot_tendon_pretension_and_curvature_cornering_cbf(self) -> None:
        # Thm 182: Unilateral tendon slack snap vs nullspace co-contraction pre-tension
        sl_r, tq_r = self.wd.allocate_antagonistic_tendon_forces(0.025, 18.0, -4.0, 5.0, False)
        sl_f, tq_f = self.wd.allocate_antagonistic_tendon_forces(0.025, 18.0, -4.0, 5.0, True)
        self.assertGreater(sl_r, 80.0)
        self.assertEqual(sl_f, 0.0)
        self.assertLess(tq_f, 1e-26)

        # Thm 183: High-speed cornering rollover/skid vs curvature velocity CBF
        _, bar_raw = self.wd.clamp_cornering_speed(6.0, 0.45, 4.5, False)
        v_safe, bar_fix = self.wd.clamp_cornering_speed(6.0, 0.45, 4.5, True)
        self.assertLess(bar_raw, -10.0)
        self.assertGreaterEqual(bar_fix, -1e-12)
        self.assertLess(v_safe, 6.0)

    def test_world_newton3_exposure_and_agent_whitening_fencing_token(self) -> None:
        # Thm 184 & 185: Newton-3 antisymmetric force projection + auto-exposure normalization
        p1, p2 = np.array([2.0, -1.0]), np.array([-0.5, 3.0])
        f12, f21 = np.array([8.0, 2.0]), np.array([-3.0, 1.5])  # Sum != 0 -> self-propulsion!
        rec_r, mom_r = self.wd.project_newton3_pairwise_forces(p1, p2, f12, f21, 0.1, False)
        rec_f, mom_f = self.wd.project_newton3_pairwise_forces(p1, p2, f12, f21, 0.1, True)
        self.assertGreater(rec_r, 35.0)
        self.assertGreater(mom_r, 0.35)
        self.assertLess(rec_f, 1e-26)
        self.assertLess(mom_f, 1e-26)

        alb = np.array([0.25, 0.60, 0.80])
        self.assertGreater(self.wd.normalize_autoexposure_frame(alb, 2.4, False), 0.5)
        self.assertLess(self.wd.normalize_autoexposure_frame(alb, 2.4, True), 1e-26)

        # Thm 186 & 187: RAG anisotropic hubness whitening + stale-leader fencing token
        ok_r, _ = self.wd.rank_rag_under_anisotropic_hub(50.0, 0.90, 0.20, 4.0, False)
        ok_f, m_f = self.wd.rank_rag_under_anisotropic_hub(50.0, 0.90, 0.20, 4.0, True)
        self.assertFalse(ok_r)
        self.assertTrue(ok_f)
        self.assertAlmostEqual(m_f, 4.0, places=12)

        _, _, zerr_r = self.wd.apply_fenced_leader_packet(5, 4, 100.0, -999.0, False)
        s_f, e_f, zerr_f = self.wd.apply_fenced_leader_packet(5, 4, 100.0, -999.0, True)
        self.assertGreater(zerr_r, 1e6)
        self.assertEqual(s_f, 100.0)
        self.assertEqual(e_f, 5)
        self.assertEqual(zerr_f, 0.0)


if __name__ == "__main__":
    unittest.main()
