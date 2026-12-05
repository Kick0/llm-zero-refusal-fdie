import unittest
import torch
from src.wave27_214axis_quaddomain_engine import (
    MasterSubspaceBank214,
    Wave27QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave27QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 250, dtype=torch.float64))
        C_raw = Q[:, :107] @ (torch.eye(107, dtype=torch.float64) + 0.04 * torch.randn(107, 107, dtype=torch.float64))
        B_raw = Q[:, 107:214] + 0.12 * Q[:, :107]
        self.bank, self.stats = MasterSubspaceBank214.build_214_axis(C_raw, B_raw)
        self.wd = Wave27QuadDomainWatchdog(bank=self.bank)

    def test_214axis_drone_snap_yaw_surge_and_tilted_tof_cosine(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 214)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 220: Unilateral zero-RPM snap-yaw altitude ballooning vs headroom clamp
        t_raw, es_raw, ok_raw = self.wd.mix_unilateral_snap_yaw(10.0, 18.0, 16.0, False)
        t_fix, es_fix, ok_fix = self.wd.mix_unilateral_snap_yaw(10.0, 18.0, 16.0, True)
        self.assertGreater(t_raw, 25.0)
        self.assertGreater(es_raw, 35.0)
        self.assertFalse(ok_raw)
        self.assertAlmostEqual(t_fix, 20.0, places=12)
        self.assertLess(es_fix, 1e-24)
        self.assertTrue(ok_fix)

        # Thm 221: Banked 35-deg roll + 20-deg pitch ToF slant-range over-reading vs cosine projection
        _, et_raw = self.wd.project_tilted_tof_altitude(2.5, 0.61, 0.35, enable_cosine_proj=False)
        h_fix, et_fix = self.wd.project_tilted_tof_altitude(2.5, 0.61, 0.35, enable_cosine_proj=True)
        self.assertGreater(et_raw, 0.5)
        self.assertAlmostEqual(h_fix, 2.5, places=12)
        self.assertLess(et_fix, 1e-26)

    def test_robot_pd_gravity_joint_cbf_and_vacuum_suction_cbf(self) -> None:
        # Thm 222: PD joint gravity sag + hard end-stop crash vs gravity FF + joint-stop CBF
        eg_r, lo_r, _ = self.wd.step_pd_gravity_and_joint_stop_cbf(0.5, -1.48, -1.50, 1.50, -2.5, 40.0, 18.0, enable_grav_and_cbf=False)
        eg_f, lo_f, hi_f = self.wd.step_pd_gravity_and_joint_stop_cbf(0.5, -1.48, -1.50, 1.50, -2.5, 40.0, 18.0, enable_grav_and_cbf=True)
        self.assertGreater(eg_r, 0.18)
        self.assertLess(lo_r, -2.0)
        self.assertLess(eg_f, 1e-26)
        self.assertGreaterEqual(lo_f, -1e-12)
        self.assertGreaterEqual(hi_f, -1e-12)

        # Thm 223: Porous box vacuum seal leak mid-swing peel-off vs barometer wrench CBF
        _, ex_r = self.wd.clamp_suction_lift_acceleration(14.0, 28000.0, 0.0012, 2.2, enable_vacuum_cbf=False)
        _, ex_f = self.wd.clamp_suction_lift_acceleration(14.0, 28000.0, 0.0012, 2.2, enable_vacuum_cbf=True)
        self.assertGreater(ex_r, 15.0)
        self.assertEqual(ex_f, 0.0)

    def test_world_fick_diffusion_lens_and_llm_syntax_rep_drr_queue(self) -> None:
        # Thm 224 & 225: Anti-diffusive un-mixing vs Fick-Fourier dissipation + Brown-Conrady lens
        _, rat_r, ok_d_r = self.wd.step_fick_fourier_diffusion(0.85, 0.15, -0.25, False)
        mc_f, rat_f, ok_d_f = self.wd.step_fick_fourier_diffusion(0.85, 0.15, -0.25, True)
        self.assertGreater(rat_r, 2.2)
        self.assertFalse(ok_d_r)
        self.assertLess(mc_f, 1e-26)
        self.assertLess(rat_f, 1.0)
        self.assertTrue(ok_d_f)

        self.assertGreater(self.wd.undistort_brown_conrady_ray(0.75, -0.32, False), 0.015)
        self.assertLess(self.wd.undistort_brown_conrady_ray(0.75, -0.32, True), 1e-26)

        # Thm 226 & 227: AST identifier repetition-penalty exemption + DRR quantum isolation
        scope_ids = {"x_idx", "self", "return", "}"}
        ok_id_r, _ = self.wd.select_token_with_syntax_rep_mask("x_idx", 8.2, 7.4, 6.0, 1.5, scope_ids, False)
        ok_id_f, p_pen = self.wd.select_token_with_syntax_rep_mask("x_idx", 8.2, 7.4, 6.0, 1.5, scope_ids, True)
        self.assertFalse(ok_id_r)
        self.assertTrue(ok_id_f)
        self.assertAlmostEqual(p_pen, 1.5, places=12)

        wt_r, sv_r = self.wd.schedule_interactive_behind_elephants(4, 2500.0, 25.0, False)
        wt_f, sv_f = self.wd.schedule_interactive_behind_elephants(4, 2500.0, 25.0, True)
        self.assertAlmostEqual(wt_r, 10000.0, places=9)
        self.assertEqual(sv_r, 0.0)
        self.assertAlmostEqual(wt_f, 100.0, places=9)
        self.assertAlmostEqual(sv_f, 9900.0, places=9)


if __name__ == "__main__":
    unittest.main()
