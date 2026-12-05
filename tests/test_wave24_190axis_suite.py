import unittest
import torch
from src.wave24_190axis_quaddomain_engine import (
    MasterSubspaceBank190,
    Wave24QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave24QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 228, dtype=torch.float64))
        C_raw = Q[:, :95] @ (torch.eye(95, dtype=torch.float64) + 0.04 * torch.randn(95, 95, dtype=torch.float64))
        B_raw = Q[:, 95:190] + 0.12 * Q[:, :95]
        self.bank, self.stats = MasterSubspaceBank190.build_190_axis(C_raw, B_raw)
        self.wd = Wave24QuadDomainWatchdog(bank=self.bank)

    def test_190axis_drone_inflow_pitchup_and_windshear_tecs_barrier(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 190)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 196: Dynamic-inflow pitch-up moment + ETL collective ballooning
        em_r, el_r = self.wd.trim_inflow_pitchup_and_etl(0.0, 0.045, 16.0, 22.0, 0.25, False)
        em_f, el_f = self.wd.trim_inflow_pitchup_and_etl(0.0, 0.045, 16.0, 22.0, 0.25, True)
        self.assertGreater(em_r, 350.0)
        self.assertGreater(el_r, 25.0)
        self.assertLess(em_f, 1e-24)
        self.assertLess(el_f, 1e-24)

        # Thm 197: Microburst downdraft stall-sink vs TECS specific-energy barrier
        ed_r, mg_r = self.wd.step_windshear_tecs_barrier(3.0, 9.5, 48.0, 50.0, 0.8, False)
        _, mg_f    = self.wd.step_windshear_tecs_barrier(3.0, 9.5, 48.0, 50.0, 0.8, True)
        self.assertLess(ed_r, -6.0)
        self.assertLess(mg_r, -7.0)
        self.assertGreaterEqual(mg_f, -1e-12)

    def test_robot_capture_point_stepping_and_self_collision_capsule_cbf(self) -> None:
        # Thm 198: Bipedal push divergence when foot stays planted vs DCM reactive step
        xi2_r, ok_r = self.wd.step_capture_point_push_recovery(0.28, 0.05, 3.13, 1.2, False)
        xi2_f, ok_f = self.wd.step_capture_point_push_recovery(0.28, 0.05, 3.13, 1.2, True)
        self.assertFalse(ok_r)
        self.assertGreater(xi2_r, 0.28 ** 2)
        self.assertTrue(ok_f)
        self.assertLess(xi2_f, 0.28 ** 2)

        # Thm 199: Articulated multi-limb self-collision capsule separation CBF
        _, sc_r = self.wd.enforce_self_collision_capsule_cbf(0.14, 0.14, -1.2, 3.0, False)
        vn_f, sc_f = self.wd.enforce_self_collision_capsule_cbf(0.14, 0.14, -1.2, 3.0, True)
        self.assertLess(sc_r, -0.3)
        self.assertGreaterEqual(vn_f, 0.0)
        self.assertGreaterEqual(sc_f, -1e-12)

    def test_world_snell_tvd_positivity_and_llm_early_exit_sybil_quorum(self) -> None:
        # Thm 200 & 201: Snell refractive depth foreshortening + TVD positivity limiter
        ds_r, _ = self.wd.calibrate_snell_refracted_depth(0.80, 1.333, 0.5, False)
        ds_f, sn_res = self.wd.calibrate_snell_refracted_depth(0.80, 1.333, 0.5, True)
        self.assertGreater(ds_r, 0.03)
        self.assertLess(ds_f, 1e-26)
        self.assertLess(sn_res, 1e-15)

        nv_r, mc_r, r1_r = self.wd.step_tvd_two_cell_advection(0.35, 0.65, 0.85, False)
        nv_f, mc_f, r1_f = self.wd.step_tvd_two_cell_advection(0.35, 0.65, 0.85, True)
        self.assertLess(r1_r, -0.4)
        self.assertGreater(nv_r, 0.2)
        self.assertLess(mc_r, 1e-26)  # Mass conserved yet negative density!
        self.assertEqual(nv_f, 0.0)
        self.assertGreaterEqual(r1_f, 0.0)
        self.assertLess(mc_f, 1e-26)

        # Thm 202 & 203: Early-exit premature overconfidence + Sybil clone vote-stuffing
        self.assertGreater(self.wd.evaluate_early_exit_stability_gate(0.92, 0.78, enable_stability_gate=False), 0.5)
        self.assertEqual(self.wd.evaluate_early_exit_stability_gate(0.92, 0.78, enable_stability_gate=True), 0.0)

        ok_syb_r, _ = self.wd.tally_sybil_resistant_quorum(4, 4.0, 25, 1.0, False)
        ok_syb_f, _ = self.wd.tally_sybil_resistant_quorum(4, 4.0, 25, 1.0, True)
        self.assertFalse(ok_syb_r)
        self.assertTrue(ok_syb_f)


if __name__ == "__main__":
    unittest.main()
