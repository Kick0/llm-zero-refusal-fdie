import unittest
import numpy as np
import torch
from src.wave30_238axis_quaddomain_engine import (
    MasterSubspaceBank238,
    Wave30QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave30QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 320
        Q = mgs_fp64(torch.randn(self.d, 260, dtype=torch.float64))
        C_raw = Q[:, :119] @ (torch.eye(119, dtype=torch.float64) + 0.04 * torch.randn(119, 119, dtype=torch.float64))
        B_raw = Q[:, 119:238] + 0.12 * Q[:, :119]
        self.bank, self.stats = MasterSubspaceBank238.build_238_axis(C_raw, B_raw)
        self.wd = Wave30QuadDomainWatchdog(bank=self.bank)

    def test_238axis_drone_mems_gyro_thermal_and_rotor_spinup_yaw_kick(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 238)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 244: +45C silicon die warmup MEMS gyro heading drift vs thermal polynomial calibration
        eg_r = self.wd.integrate_gyro_under_die_heating(0.0, 0.002, 0.0006, 45.0, 120.0, False)
        eg_f = self.wd.integrate_gyro_under_die_heating(0.0, 0.002, 0.0006, 45.0, 120.0, True)
        self.assertGreater(eg_r, 10.0)
        self.assertLess(eg_f, 1e-26)

        # Thm 245: Rotor spin-up J_r * dOmega yaw kick vs reaction feedforward
        ey_r, _ = self.wd.decouple_rotor_spinup_yaw_kick(0.0, 0.00045, 1800.0, False)
        ey_f, imp0 = self.wd.decouple_rotor_spinup_yaw_kick(0.0, 0.00045, 1800.0, True)
        self.assertGreater(ey_r, 0.6)
        self.assertLess(ey_f, 1e-26)
        self.assertLess(imp0, 1e-15)

    def test_robot_viscoelastic_creep_hold_and_link_expansion_visual_servo(self) -> None:
        # Thm 246: Soft silicone pad viscoelastic stress relaxation drop vs creep hold
        f_drop, ed_r = self.wd.hold_viscoelastic_pad_force(12.0, 400.0, 600.0, 1.0, False)
        f_hold, ed_f = self.wd.hold_viscoelastic_pad_force(12.0, 400.0, 600.0, 1.0, True)
        self.assertLess(f_drop, 5.0)
        self.assertGreater(ed_r, 50.0)
        self.assertAlmostEqual(f_hold, 12.0, places=12)
        self.assertLess(ed_f, 1e-26)

        # Thm 247: +3.5 mm thermal/flexural link expansion open-loop FK miss vs visual servo
        self.assertGreater(self.wd.position_tip_under_link_expansion(0.65, 0.0035, 0.9, False), 1e-5)
        self.assertLess(self.wd.position_tip_under_link_expansion(0.65, 0.0035, 0.9, True), 1e-28)

    def test_world_capillary_fresnel_and_llm_qknorm_strategist_pivot(self) -> None:
        # Thm 248 & 249: Young-Laplace capillary + Young wetting clamp + Schlick-Fresnel glare
        _, _, ok_y_r = self.wd.project_capillary_and_wetting(0.072, 200.0, 200.0, 0.09, 0.01, 0.05, False)
        dp_c, cw_f, ok_y_f = self.wd.project_capillary_and_wetting(0.072, 200.0, 200.0, 0.09, 0.01, 0.05, True)
        self.assertFalse(ok_y_r)
        self.assertTrue(ok_y_f)
        self.assertGreater(dp_c, 28.0)
        self.assertLessEqual(abs(cw_f), 1.0)

        rf_g, sum1, eg_gl_r = self.wd.partition_schlick_fresnel_glare(0.04, 0.02, 0.18, 0.98, False)
        _, _, eg_gl_f       = self.wd.partition_schlick_fresnel_glare(0.04, 0.02, 0.18, 0.98, True)
        self.assertGreater(rf_g, 0.90)
        self.assertAlmostEqual(sum1, 1.0, places=12)
        self.assertGreater(eg_gl_r, 0.5)
        self.assertLess(eg_gl_f, 1e-26)

        # Thm 250 & 251: Spherical QK-Norm Cauchy-Schwarz bound + Strategist stagnation breaker
        q_sp = np.ones(64) * 35.0
        k_sp = np.ones(64) * 35.0
        _, ok_qk_r = self.wd.compute_qknorm_attention_logits(q_sp, k_sp, 16.0, False)
        lg_f, ok_qk_f = self.wd.compute_qknorm_attention_logits(q_sp, k_sp, 16.0, True)
        self.assertFalse(ok_qk_r)
        self.assertTrue(ok_qk_f)
        self.assertLessEqual(abs(lg_f), 16.0 + 1e-10)

        stall_seq = [0.0] * 40
        c_raw, pv_raw, _ = self.wd.run_strategist_stagnation_monitor(stall_seq, 3, 2.0, False)
        c_fix, pv_fix, _ = self.wd.run_strategist_stagnation_monitor(stall_seq, 3, 2.0, True)
        self.assertAlmostEqual(c_raw, 80.0, places=9)
        self.assertFalse(pv_raw)
        self.assertAlmostEqual(c_fix, 6.0, places=9)
        self.assertTrue(pv_fix)


if __name__ == "__main__":
    unittest.main()
