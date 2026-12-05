import unittest
import numpy as np
import torch
from src.wave37_294axis_quaddomain_engine import (
    MasterSubspaceBank294,
    Wave37QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave37QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 320, dtype=torch.float64))
        C_raw = Q[:, :147] @ (torch.eye(147, dtype=torch.float64) + 0.04 * torch.randn(147, 147, dtype=torch.float64))
        B_raw = Q[:, 147:294] + 0.12 * Q[:, :147]
        self.bank, self.stats = MasterSubspaceBank294.build_294_axis(C_raw, B_raw)
        self.wd = Wave37QuadDomainWatchdog(bank=self.bank)

    def test_294axis_drone_pmsm_flux_weakening_and_offset_imu_size_effect(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 294)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 308: High-speed PMSM back-EMF > V_bus torque collapse vs FOC -i_d flux weakening
        _, vq_raw, ok_raw = self.wd.allocate_foc_flux_weakening(24.0, 4.0, 2200.0, 0.012, 0.00018, 40.0, False)
        id_f, vq_fix, ok_fix = self.wd.allocate_foc_flux_weakening(24.0, 4.0, 2200.0, 0.012, 0.00018, 40.0, True)
        self.assertLess(vq_raw, 0.0)
        self.assertFalse(ok_raw)
        self.assertLess(id_f, 0.0)
        self.assertAlmostEqual(vq_fix, 4.0, places=10)
        self.assertTrue(ok_fix)

        # Thm 309: Off-CG IMU size-effect lunge during yaw snap vs lever-arm subtraction
        es_r = self.wd.decouple_offset_imu_size_effect(0.0, 0.0, 4.5, 18.0, 0.12, False)
        es_f = self.wd.decouple_offset_imu_size_effect(0.0, 0.0, 4.5, 18.0, 0.12, True)
        self.assertGreater(es_r, 10.0)
        self.assertLess(es_f, 1e-26)

    def test_robot_orthotropic_friction_ellipse_and_reach_sphere_retraction(self) -> None:
        # Thm 310: Mecanum/tread anisotropic friction (mu_x=0.80, mu_y=0.25) lateral skid vs ellipse
        vl_r, _ = self.wd.project_orthotropic_friction_ellipse(10.0, 65.0, 80.0, 0.80, 0.25, False)
        vl_f, sk_f = self.wd.project_orthotropic_friction_ellipse(10.0, 65.0, 80.0, 0.80, 0.25, True)
        self.assertGreater(vl_r, 50000.0)
        self.assertLessEqual(vl_f, 1e-10)
        self.assertLess(sk_f, 1e-22)

        # Thm 311: Out-of-reach 1.15m target on 0.85m arm vs dexterous reach-sphere retraction
        p_far = np.array([0.90, 0.72, 0.0])
        _, br_r, _ = self.wd.retract_workspace_reach_target(p_far, 0.85, 0.05, False)
        _, br_f, sk_r_f = self.wd.retract_workspace_reach_target(p_far, 0.85, 0.05, True)
        self.assertLess(br_r, -0.5)
        self.assertGreaterEqual(br_f, -1e-12)
        self.assertLess(sk_r_f, 1e-26)

    def test_world_terzaghi_hdr_and_llm_drgrpo_bounded_lateness_watermark(self) -> None:
        # Thm 312 & 313: Terzaghi saturated mud liquefaction + Dual-exposure HDR highlight recovery
        et_r, pwr_d = self.wd.evaluate_terzaghi_and_darcy_soil(18000.0, 19500.0, 0.55, 4500.0, enable_terzaghi_guard=False)
        et_f, _     = self.wd.evaluate_terzaghi_and_darcy_soil(18000.0, 19500.0, 0.55, 4500.0, enable_terzaghi_guard=True)
        self.assertGreater(et_r, 9e7)
        self.assertGreater(pwr_d, 0.0)
        self.assertEqual(et_f, 0.0)

        bright_scene = np.array([80.0, 140.0, 220.0])  # All clip T_long=0.03 * E > 1.0!
        con_r, mse_r = self.wd.fuse_dual_exposure_hdr(bright_scene, 1.0, 0.030, 0.0015, False)
        con_f, mse_f = self.wd.fuse_dual_exposure_hdr(bright_scene, 1.0, 0.030, 0.0015, True)
        self.assertEqual(con_r, 0.0)
        self.assertGreater(mse_r, 1e4)
        self.assertAlmostEqual(con_f, 140.0, places=9)
        self.assertLess(mse_f, 1e-22)

        # Thm 314 & 315: Dr.GRPO length-bias verbosity cheat + Out-of-order watermark late drop
        gain_r, inv_r = self.wd.score_rlvr_verbosity_invariance(12.0, 64, 2048, 1024, False)
        gain_f, inv_f = self.wd.score_rlvr_verbosity_invariance(12.0, 64, 2048, 1024, True)
        self.assertGreater(gain_r, 0.15)
        self.assertFalse(inv_r)
        self.assertEqual(gain_f, 0.0)
        self.assertTrue(inv_f)

        # Packet 2 (t_ev=10.5, delay=0.02 -> t_proc=10.52) arrives BEFORE delayed Packet 1 (t_ev=10.0, delay=0.80 -> t_proc=10.80)!
        stream = [(10.5, 0.02, 5.0), (10.0, 0.80, 12.0)]
        ed_w_r, _ = self.wd.ingest_event_time_stream(stream, 1.0, False)
        ed_w_f, mono_f = self.wd.ingest_event_time_stream(stream, 1.0, True)
        self.assertAlmostEqual(ed_w_r, 144.0, places=9)
        self.assertEqual(ed_w_f, 0.0)
        self.assertTrue(mono_f)


if __name__ == "__main__":
    unittest.main()
