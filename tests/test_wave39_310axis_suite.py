import unittest
import numpy as np
import torch
from src.wave39_310axis_quaddomain_engine import (
    MasterSubspaceBank310,
    Wave39QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave39QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 336, dtype=torch.float64))
        C_raw = Q[:, :155] @ (torch.eye(155, dtype=torch.float64) + 0.04 * torch.randn(155, 155, dtype=torch.float64))
        B_raw = Q[:, 155:310] + 0.12 * Q[:, :155]
        self.bank, self.stats = MasterSubspaceBank310.build_310_axis(C_raw, B_raw)
        self.wd = Wave39QuadDomainWatchdog(bank=self.bank)

    def test_310axis_drone_gnss_1pps_lag_and_ducted_fan_inlet_lip(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 310)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 324: 180ms GNSS UART lag at 20 m/s -> 3.6m innovation jump vs 1PPS lead
        eg_r = self.wd.align_gnss_1pps_transport_lag(50.0, 20.0, 0.18, False)
        eg_f = self.wd.align_gnss_1pps_transport_lag(50.0, 20.0, 0.18, True)
        self.assertGreater(eg_r, 12.0)
        self.assertLess(eg_f, 1e-26)

        # Thm 325: Ducted-fan shroud inlet-lip nose-up pitch torque & ram drag vs decoupling
        ep_r, ef_r = self.wd.decouple_ducted_fan_inlet_lip(0.0, 0.0, 0.14, 2.8, 9.5, False)
        ep_f, ef_f = self.wd.decouple_ducted_fan_inlet_lip(0.0, 0.0, 0.14, 2.8, 9.5, True)
        self.assertGreater(ep_r, 12.0)
        self.assertGreater(ef_r, 650.0)
        self.assertLess(ep_f, 1e-26)
        self.assertLess(ef_f, 1e-24)

    def test_robot_umbilical_catenary_sag_and_torsional_spin_slip_cbf(self) -> None:
        # Thm 326: Heavy welding hose variable elevation weight sag vs height-coupled FF
        eu_r, pe_j = self.wd.compensate_umbilical_elevation_weight(10.0, 2.2, 0.5, 1.85, enable_elevation_ff=False)
        eu_f, _    = self.wd.compensate_umbilical_elevation_weight(10.0, 2.2, 0.5, 1.85, enable_elevation_ff=True)
        self.assertGreater(eu_r, 900.0)
        self.assertGreater(pe_j, 40.0)
        self.assertLess(eu_f, 1e-24)

        # Thm 327: Zero linear shear (Fn_lin=4N) yet 0.18 N*m gravity twist spins tool in fingers!
        _, ex_s_r = self.wd.enforce_torsional_spin_slip_cbf(4.0, 0.18, 0.42, 0.014, False)
        fn_s, ex_s_f = self.wd.enforce_torsional_spin_slip_cbf(4.0, 0.18, 0.42, 0.014, True)
        self.assertGreater(ex_s_r, 0.14)
        self.assertGreater(fn_s, 30.0)
        self.assertLessEqual(ex_s_f, 1e-15)

    def test_world_unilateral_rope_bev_parallax_and_llm_splitk_accrual(self) -> None:
        # Thm 328 & 329: Bilateral compressive rope fallacy + BEV height-parallax ghost
        tf_r, _, ok_rp_r = self.wd.evaluate_unilateral_rope_tension(0.65, 1.0, 120.0, False)
        tf_f, cp_f, ok_rp_f = self.wd.evaluate_unilateral_rope_tension(0.65, 1.0, 120.0, True)
        self.assertLess(tf_r, -40.0)
        self.assertFalse(ok_rp_r)
        self.assertEqual(tf_f, 0.0)
        self.assertEqual(cp_f, 0.0)
        self.assertTrue(ok_rp_f)

        self.assertGreater(self.wd.correct_bev_height_parallax(8.0, 1.8, 3.0, False), 140.0)
        self.assertLess(self.wd.correct_bev_height_parallax(8.0, 1.8, 3.0, True), 1e-26)

        # Thm 330 & 331: Batch-variant Split-K non-determinism + Adaptive accrual heartbeat
        rng = np.random.default_rng(11)
        p1 = rng.normal(0.0, 50.0, size=256).astype(np.float64)
        p2 = p1.copy()
        p2[-1] -= 1e-5
        _, dr_var = self.wd.reduce_batch_invariant_logits(p1, p2, 1, 17, False)
        same_fix, dr_fix = self.wd.reduce_batch_invariant_logits(p1, p2, 1, 17, True)
        self.assertGreater(dr_var, 0.0)
        self.assertTrue(same_fix)
        self.assertEqual(dr_fix, 0.0)

        healthy_jit = [100.0 + 35.0, 100.0 + 48.0, 100.0 + 52.0]
        fe_r, _ = self.wd.evaluate_heartbeat_accrual_detector(100.0, 18.0, healthy_jit, 900.0, 125.0, 4.0, False)
        fe_f, dead_f = self.wd.evaluate_heartbeat_accrual_detector(100.0, 18.0, healthy_jit, 900.0, 125.0, 4.0, True)
        self.assertEqual(fe_r, 3)
        self.assertEqual(fe_f, 0)
        self.assertTrue(dead_f)


if __name__ == "__main__":
    unittest.main()
