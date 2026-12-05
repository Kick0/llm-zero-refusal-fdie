import unittest
import math
import numpy as np
import torch
from src.wave40_318axis_quaddomain_engine import (
    MasterSubspaceBank318,
    Wave40QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave40QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 344, dtype=torch.float64))
        C_raw = Q[:, :159] @ (torch.eye(159, dtype=torch.float64) + 0.04 * torch.randn(159, 159, dtype=torch.float64))
        B_raw = Q[:, 159:318] + 0.12 * Q[:, :159]
        self.bank, self.stats = MasterSubspaceBank318.build_318_axis(C_raw, B_raw)
        self.wd = Wave40QuadDomainWatchdog(bank=self.bank)

    def test_318axis_drone_post_stall_cbf_and_multirotor_synchrophaser(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 318)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 332: Post-stall AoA inversion (0.42 rad > 0.26 rad) vs stick-pusher CBF
        cl_raw, mg_raw, ok_raw = self.wd.guard_post_stall_aoa_envelope(0.42, 0.26, 5.5, 4.2, 0.12, False)
        cl_fix, mg_fix, ok_fix = self.wd.guard_post_stall_aoa_envelope(0.42, 0.26, 5.5, 4.2, 0.12, True)
        self.assertLess(mg_raw, -0.15)
        self.assertFalse(ok_raw)
        self.assertLess(cl_raw, cl_fix)
        self.assertGreater(mg_fix, 0.025)
        self.assertTrue(ok_fix)

        # Thm 333: In-phase twin-rotor beat resonance (4 A^2) vs 180-deg synchrophasing
        vb_r = self.wd.lock_multirotor_synchrophaser(14.0, 0.4, 0.4, False)
        vb_f = self.wd.lock_multirotor_synchrophaser(14.0, 0.4, 0.4, True)
        self.assertGreater(vb_r, 600.0)
        self.assertLess(vb_f, 1e-26)

    def test_robot_sea_series_compliance_and_ackermann_steering_geometry(self) -> None:
        # Thm 334: Rigid collision spike vs SEA harmonic series stiffness + exact torque tracking
        imp_rig, _ = self.wd.evaluate_sea_series_compliance(0.5, 18.0, 0.03, 220.0, 18000.0, False)
        imp_sea, tr_err = self.wd.evaluate_sea_series_compliance(0.5, 18.0, 0.03, 220.0, 18000.0, True)
        self.assertAlmostEqual(imp_rig, 540.0, places=9)
        self.assertLess(imp_sea, 6.6)
        self.assertLess(tr_err, 1e-26)

        # Thm 335: Parallel-steer front-axle tire scrub vs exact Ackermann cotangent geometry
        _, sc_r = self.wd.compute_ackermann_outer_steer(0.45, 1.20, 0.75, False)
        d_out, sc_f = self.wd.compute_ackermann_outer_steer(0.45, 1.20, 0.75, True)
        self.assertAlmostEqual(sc_r, 0.75 ** 2, places=12)
        self.assertLess(d_out, 0.45)
        self.assertLess(sc_f, 1e-26)

    def test_world_tir_thermoelastic_and_llm_diff_attn_outbox_swarm(self) -> None:
        # Thm 336 & 337: Underwater Total Internal Reflection NaN crash + Thermoelastic buckling
        _, _, ok_tir_r = self.wd.trace_snell_total_internal_reflection(0.86, 1.333, 1.0, False)
        r_tir, t_tir, ok_tir_f = self.wd.trace_snell_total_internal_reflection(0.86, 1.333, 1.0, True)
        self.assertFalse(ok_tir_r)
        self.assertTrue(ok_tir_f)
        self.assertAlmostEqual(r_tir, 1.0, places=12)
        self.assertAlmostEqual(t_tir, 0.0, places=12)

        sig_clamp, en_clamp = self.wd.evaluate_thermoelastic_member(65.0, provide_expansion_joint=False)
        sig_joint, en_joint = self.wd.evaluate_thermoelastic_member(65.0, provide_expansion_joint=True)
        self.assertLess(sig_clamp, -1.5e8)
        self.assertGreater(en_clamp, 5e4)
        self.assertAlmostEqual(sig_joint, 0.0, places=9)
        self.assertAlmostEqual(en_joint, 0.0, places=9)

        # Thm 338 & 339: Differential Attention distractor rejection + Transactional Outbox
        v_ndl = np.array([1.2, -0.8, 0.5, 2.0])
        v_dis = np.array([-3.0, 4.5, -2.0, -1.5])
        self.assertGreater(self.wd.compute_differential_attention_readout(v_ndl, v_dis, 0.72, False), 8.0)
        self.assertLess(self.wd.compute_differential_attention_readout(v_ndl, v_dis, 0.72, True), 1e-28)

        _, _, eo_r = self.wd.execute_state_and_event_commit(100.0, 35.0, True, 4, False)
        db_f, sub_f, eo_f = self.wd.execute_state_and_event_commit(100.0, 35.0, True, 4, True)
        self.assertAlmostEqual(eo_r, 1225.0, places=9)
        self.assertAlmostEqual(db_f, 135.0, places=9)
        self.assertAlmostEqual(sub_f, 135.0, places=9)
        self.assertEqual(eo_f, 0.0)


if __name__ == "__main__":
    unittest.main()
