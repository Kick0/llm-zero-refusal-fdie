import unittest
import torch
from src.wave25_198axis_quaddomain_engine import (
    MasterSubspaceBank198,
    Wave25QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave25QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 236, dtype=torch.float64))
        C_raw = Q[:, :99] @ (torch.eye(99, dtype=torch.float64) + 0.04 * torch.randn(99, 99, dtype=torch.float64))
        B_raw = Q[:, 99:198] + 0.12 * Q[:, :99]
        self.bank, self.stats = MasterSubspaceBank198.build_198_axis(C_raw, B_raw)
        self.wd = Wave25QuadDomainWatchdog(bank=self.bank)

    def test_198axis_drone_cg_trim_and_crosswind_wind_triangle(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 198)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 204: Off-center payload CG offset pitch torque vs static-moment trim
        em_r, _, _ = self.wd.allocate_cg_offset_trim(24.0, 0.25, 0.06, 18.0, False)
        em_f, el_f, unsat_f = self.wd.allocate_cg_offset_trim(24.0, 0.25, 0.06, 18.0, True)
        self.assertGreater(em_r, 2.0)
        self.assertLess(em_f, 1e-26)
        self.assertLess(el_f, 1e-26)
        self.assertTrue(unsat_f)

        # Thm 205: Crosswind crab sideslip & wind-triangle groundspeed erosion
        ld_r, gs_r = self.wd.solve_crosswind_crab_and_groundspeed(15.0, 9.0, False)
        ld_f, gs_f = self.wd.solve_crosswind_crab_and_groundspeed(15.0, 9.0, True)
        self.assertGreater(ld_r, 80.0)
        self.assertGreater(gs_r, 8.0)   # Predicted 15 m/s instead of exact 12 m/s (3-4-5 triangle)!
        self.assertLess(ld_f, 1e-26)
        self.assertLess(gs_f, 1e-26)

    def test_robot_friction_gated_zupt_and_scurve_jerk_limiter(self) -> None:
        # Thm 206: Stance IMU drift (no ZUPT) & slip corruption (blind ZUPT) vs friction-gated ZUPT
        e_no_zupt    = self.wd.estimate_legged_stance_velocity(0.0, 0.45, 2.0, 10.0, 80.0, mode="no_zupt")
        e_blind_slip = self.wd.estimate_legged_stance_velocity(1.2, 0.0, 2.0, 75.0, 80.0, mode="blind_zupt")
        e_gate_firm  = self.wd.estimate_legged_stance_velocity(0.0, 0.45, 2.0, 10.0, 80.0, mode="friction_gated_zupt")
        e_gate_slip  = self.wd.estimate_legged_stance_velocity(1.2, 0.0, 2.0, 75.0, 80.0, mode="friction_gated_zupt")
        self.assertGreater(e_no_zupt, 0.8)
        self.assertGreater(e_blind_slip, 1.4)
        self.assertEqual(e_gate_firm, 0.0)
        self.assertEqual(e_gate_slip, 0.0)

        # Thm 207: VLA chunk-boundary acceleration jump vs S-curve jerk limiter
        _, jk_r = self.wd.limit_chunk_boundary_jerk(1.0, 9.5, 80.0, 0.02, False)
        a_sc, jk_f = self.wd.limit_chunk_boundary_jerk(1.0, 9.5, 80.0, 0.02, True)
        self.assertGreater(jk_r, 65.0)
        self.assertEqual(jk_f, 0.0)
        self.assertAlmostEqual(a_sc, 2.6, places=12)

    def test_world_archimedes_parallax_and_llm_lse_circuit_breaker(self) -> None:
        # Thm 208 & 209: Archimedes hydrostatic buoyancy + pure-rotation zero-baseline parallax gate
        _, eb_r = self.wd.compute_archimedes_buoyancy_force(1000.0, 600.0, 0.05, 0.05, enable_archimedes_guard=False)
        fb_light, eb_f = self.wd.compute_archimedes_buoyancy_force(1000.0, 600.0, 0.05, 0.05, enable_archimedes_guard=True)
        fb_heavy, _    = self.wd.compute_archimedes_buoyancy_force(1000.0, 7800.0, 0.05, 0.05, enable_archimedes_guard=True)
        self.assertGreater(eb_r, 35000.0)
        self.assertGreater(fb_light, 190.0)  # Submerged wood pushed up!
        self.assertLess(fb_heavy, -3000.0)   # Submerged steel sinks (< 0)!
        self.assertEqual(eb_f, 0.0)

        er_r, ch_r = self.wd.triangulate_with_parallax_and_cheirality_gate(0.0, 0.05, 3.0, -12.0, enable_parallax_gate=False)
        er_f, ch_f = self.wd.triangulate_with_parallax_and_cheirality_gate(0.0, 0.05, 3.0, -12.0, enable_parallax_gate=True)
        self.assertGreater(er_r, 200.0)
        self.assertFalse(ch_r)
        self.assertEqual(er_f, 0.0)
        self.assertTrue(ch_f)

        # Thm 210 & 211: tanh soft-cap margin crush vs LSE max-shift + Half-Open circuit breaker
        mg_r, _ = self.wd.preserve_high_certainty_logit_margin(95.0, 60.0, 30.0, False)
        mg_f, safe_exp = self.wd.preserve_high_certainty_logit_margin(95.0, 60.0, 30.0, True)
        self.assertGreater(mg_r, 1100.0)
        self.assertLess(mg_f, 1e-26)
        self.assertTrue(safe_exp)

        qr_r, ok_r = self.wd.step_circuit_breaker_under_overload(16, 8.0, 25.0, 4.0, False)
        qr_f, ok_f = self.wd.step_circuit_breaker_under_overload(16, 8.0, 25.0, 4.0, True)
        self.assertGreater(qr_r, 100.0)
        self.assertFalse(ok_r)
        self.assertLess(qr_f, -20.0)
        self.assertTrue(ok_f)


if __name__ == "__main__":
    unittest.main()
