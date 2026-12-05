import unittest
import torch
from src.wave29_230axis_quaddomain_engine import (
    MasterSubspaceBank230,
    Wave29QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave29QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 254, dtype=torch.float64))
        C_raw = Q[:, :115] @ (torch.eye(115, dtype=torch.float64) + 0.04 * torch.randn(115, 115, dtype=torch.float64))
        B_raw = Q[:, 115:230] + 0.12 * Q[:, :115]
        self.bank, self.stats = MasterSubspaceBank230.build_230_axis(C_raw, B_raw)
        self.wd = Wave29QuadDomainWatchdog(bank=self.bank)

    def test_230axis_drone_quadratic_drag_and_wmm_magnetic_declination(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 230)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 236: Quadratic parasitic airframe drag at 20 m/s cruise vs flatness feedforward
        ed_r, _ = self.wd.compensate_quadratic_airframe_drag(2.2, 0.0, 0.045, 20.0, enable_drag_ff=False)
        ed_f, tn_f = self.wd.compensate_quadratic_airframe_drag(2.2, 0.0, 0.045, 20.0, enable_drag_ff=True)
        self.assertGreater(ed_r, 300.0)
        self.assertLess(ed_f, 1e-26)
        self.assertGreater(tn_f, 2.2 * 9.81)

        # Thm 237: WMM magnetic declination (-12 deg) frame shear vs SO(2) True-North alignment
        em_r, _ = self.wd.align_magnetic_declination((1.0, 0.0), -0.21, False)
        em_f, nd_f = self.wd.align_magnetic_declination((1.0, 0.0), -0.21, True)
        self.assertGreater(em_r, 0.04)
        self.assertLess(em_f, 1e-26)
        self.assertLess(nd_f, 1e-15)

    def test_robot_qdd_cogging_cancel_and_niemeyer_slotine_wave_teleop(self) -> None:
        # Thm 238: QDD permanent-magnet cogging torque ripple vs spatial harmonic canceler
        ec_r, _ = self.wd.cancel_qdd_cogging_torque_ripple(1.5, 0.11, 0.42, 14, False)
        ec_f, cyc = self.wd.cancel_qdd_cogging_torque_ripple(1.5, 0.11, 0.42, 14, True)
        self.assertGreater(ec_r, 0.15)
        self.assertLess(ec_f, 1e-26)
        self.assertLess(cyc, 1e-15)

        # Thm 239: Delayed bilateral teleop energy generation vs wave-variable scattering passivity
        _, ok_raw = self.wd.step_wave_variable_teleop_port(0.8, 35.0, True, 25.0, False)
        _, ok_wav = self.wd.step_wave_variable_teleop_port(0.8, 35.0, True, 25.0, True)
        self.assertFalse(ok_raw)
        self.assertTrue(ok_wav)

    def test_world_terminal_drag_inverse_square_and_llm_preln_hedged_swarm(self) -> None:
        # Thm 240 & 241: Galileo vacuum runaway vs terminal drag + Inverse-Square flux conservation
        _, ex_r = self.wd.step_ballistic_terminal_drag(0.0, 0.1, 80, 1.0, 0.25, enforce_quadratic_drag=False)
        vf_f, ex_f = self.wd.step_ballistic_terminal_drag(0.0, 0.1, 80, 1.0, 0.25, enforce_quadratic_drag=True)
        self.assertGreater(ex_r, 5000.0)
        self.assertEqual(ex_f, 0.0)
        self.assertLessEqual(vf_f ** 2, (9.81 / 0.25) + 1e-9)

        fl_r, mo_r = self.wd.project_inverse_square_flux(120.0, 1.0, 4.0, enforce_inverse_square=False)
        fl_f, mo_f = self.wd.project_inverse_square_flux(120.0, 1.0, 4.0, enforce_inverse_square=True)
        self.assertGreater(fl_r, 1e6)
        self.assertFalse(mo_r)
        self.assertLess(fl_f, 1e-24)
        self.assertTrue(mo_f)

        # Thm 242 & 243: 96-layer Pre-LN variance growth vs 1/sqrt(L) + timeout-hedged requests
        vr_r, _ = self.wd.propagate_deep_preln_residual(96, 512, 1.0, 1.0, 7, False)
        vr_f, _ = self.wd.propagate_deep_preln_residual(96, 512, 1.0, 1.0, 7, True)
        self.assertGreater(vr_r, 70.0)
        self.assertLess(vr_f, 3.0)

        lat_un, _   = self.wd.execute_hedged_request(1800.0, 45.0, 80.0, 1.0, "unhedged")
        _, cost_dup = self.wd.execute_hedged_request(35.0, 40.0, 80.0, 1.0, "naive_duplicate")
        lat_hg_st, _     = self.wd.execute_hedged_request(1800.0, 45.0, 80.0, 1.0, "timeout_hedged")
        _, cost_hg_fast  = self.wd.execute_hedged_request(35.0, 40.0, 80.0, 1.0, "timeout_hedged")
        self.assertAlmostEqual(lat_un, 1800.0, places=9)
        self.assertAlmostEqual(lat_hg_st, 125.0, places=9)
        self.assertAlmostEqual(cost_dup, 2.0, places=9)
        self.assertAlmostEqual(cost_hg_fast, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
