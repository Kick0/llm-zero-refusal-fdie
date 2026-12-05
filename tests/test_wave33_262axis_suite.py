import unittest
import numpy as np
import torch
from src.wave33_262axis_quaddomain_engine import (
    MasterSubspaceBank262,
    Wave33QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave33QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 320
        Q = mgs_fp64(torch.randn(self.d, 284, dtype=torch.float64))
        C_raw = Q[:, :131] @ (torch.eye(131, dtype=torch.float64) + 0.04 * torch.randn(131, 131, dtype=torch.float64))
        B_raw = Q[:, 131:262] + 0.12 * Q[:, :131]
        self.bank, self.stats = MasterSubspaceBank262.build_262_axis(C_raw, B_raw)
        self.wd = Wave33QuadDomainWatchdog(bank=self.bank)

    def test_262axis_drone_helical_mach_cbf_and_baro_thermal_soak(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 262)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 276: Transonic helical advancing blade tip Mach stall vs RPM CBF
        _, bm_raw = self.wd.clamp_helical_tip_mach_rpm(1450.0, 0.18, 28.0, 325.0, 0.74, False)
        _, bm_fix = self.wd.clamp_helical_tip_mach_rpm(1450.0, 0.18, 28.0, 325.0, 0.74, True)
        self.assertLess(bm_raw, -1e4)
        self.assertGreaterEqual(bm_fix, -1e-9)

        # Thm 277: Avionics +95 Pa thermal-soak barometer drift (~7.9m error!) vs GNSS bias nulling
        _, eb_raw = self.wd.calibrate_baro_thermal_soak(15.0, 95.0, enable_gnss_bias_est=False)
        h_cal, eb_fix = self.wd.calibrate_baro_thermal_soak(15.0, 95.0, enable_gnss_bias_est=True)
        self.assertGreater(eb_raw, 60.0)
        self.assertAlmostEqual(h_cal, 15.0, places=12)
        self.assertLess(eb_fix, 1e-26)

    def test_robot_ik_elbow_flip_continuity_and_slope_grade_braking_cbf(self) -> None:
        # Thm 278: Redundant IK elbow-up (+1.10) -> elbow-down (-1.10) branch jump vs continuity
        _, jmp_r = self.wd.select_posture_continuous_ik_branch(1.10, [1.14, -1.10], 0.25, False)
        q_f, jmp_f = self.wd.select_posture_continuous_ik_branch(1.10, [1.14, -1.10], 0.25, True)
        self.assertGreater(jmp_r, 4.8)
        self.assertAlmostEqual(q_f, 1.14, places=12)
        self.assertLess(jmp_f, 0.005)

        # Thm 279: 22-deg slope downhill rollback + reduced friction braking overrun vs grade CBF
        ef_r, ov_r = self.wd.guard_slope_grade_traction_and_braking(0.0, 6.0, 2.2, 0.384, 35.0, 0.65, enable_slope_guard=False)
        ef_f, ov_f = self.wd.guard_slope_grade_traction_and_braking(0.0, 6.0, 2.2, 0.384, 35.0, 0.65, enable_slope_guard=True)
        self.assertGreater(ef_r, 15000.0)
        self.assertGreater(ov_r, 2.5)
        self.assertLess(ef_f, 1e-24)
        self.assertLessEqual(ov_f, 1e-12)

    def test_world_von_mises_motion_blur_and_llm_sun_bypass_kelly_congestion(self) -> None:
        # Thm 280 & 281: von Mises return-mapping plastic dissipation + Half-exposure motion-blur lead
        _, ov_el, _ = self.wd.project_von_mises_return_mapping(420.0, 250.0, False)
        sig_p, ov_pl, dp_pos = self.wd.project_von_mises_return_mapping(420.0, 250.0, True)
        self.assertGreater(ov_el, 1e5)
        self.assertAlmostEqual(sig_p, 250.0, places=12)
        self.assertEqual(ov_pl, 0.0)
        self.assertGreater(dp_pos, 40000.0)

        self.assertGreater(self.wd.deblur_exposure_centroid_pose(2.0, 12.0, 0.04, False), 0.05)
        self.assertLess(self.wd.deblur_exposure_centroid_pose(2.0, 12.0, 0.04, True), 1e-26)

        # Thm 282 & 283: Detached 1000x Sun-Feature residual bypass + Kelly C_cap/2 congestion control
        rng = np.random.default_rng(2026)
        x_seq = rng.normal(0.0, 0.8, size=(32, 64))
        x_seq[0, 0] = 950.0  # Massive Sun-Feature spike on BOS token!
        mse_raw, _ = self.wd.quantize_fp8_with_sun_sink_bypass(x_seq, 25.0, False)
        mse_sun, n_sp = self.wd.quantize_fp8_with_sun_sink_bypass(x_seq, 25.0, True)
        self.assertEqual(n_sp, 1)
        self.assertLess(mse_sun, mse_raw * 0.005)

        gp_r, loss_r = self.wd.allocate_swarm_congestion_rates(10, 100.0, 15.0, False)
        gp_f, loss_f = self.wd.allocate_swarm_congestion_rates(10, 100.0, 15.0, True)
        self.assertEqual(gp_r, 0.0)
        self.assertAlmostEqual(loss_r, 25.0, places=12)
        self.assertAlmostEqual(gp_f, 25.0, places=12)
        self.assertLess(abs(loss_f), 1e-12)


if __name__ == "__main__":
    unittest.main()
