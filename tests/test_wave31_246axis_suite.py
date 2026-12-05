import unittest
import numpy as np
import torch
from src.wave31_246axis_quaddomain_engine import (
    MasterSubspaceBank246,
    Wave31QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave31QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 320
        Q = mgs_fp64(torch.randn(self.d, 268, dtype=torch.float64))
        C_raw = Q[:, :123] @ (torch.eye(123, dtype=torch.float64) + 0.04 * torch.randn(123, 123, dtype=torch.float64))
        B_raw = Q[:, 123:246] + 0.12 * Q[:, :123]
        self.bank, self.stats = MasterSubspaceBank246.build_246_axis(C_raw, B_raw)
        self.wd = Wave31QuadDomainWatchdog(bank=self.bank)

    def test_246axis_drone_accel_clipping_rectification_and_vtol_adverse_yaw(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 246)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 260: Chipped-prop 165 m/s^2 vibration clips +16g rail -> downward DC bias ("clipping flyaway")
        f_raw, ec_r = self.wd.filter_accel_clipping_rectification(9.81, 165.0, 156.96, False)
        f_fix, ec_f = self.wd.filter_accel_clipping_rectification(9.81, 165.0, 156.96, True)
        self.assertLess(f_raw, 2.0)    # Rectified specific force dropped from 9.81 to 0.885 m/s^2!
        self.assertGreater(ec_r, 75.0)
        self.assertAlmostEqual(f_fix, 9.81, places=12)
        self.assertLess(ec_f, 1e-26)

        # Thm 261: VTOL aileron adverse yaw vs coordinated rudder cross-feed
        ey_r = self.wd.coordinate_vtol_adverse_yaw(0.0, 0.35, 12.0, 4.8, False)
        ey_f = self.wd.coordinate_vtol_adverse_yaw(0.0, 0.35, 12.0, 4.8, True)
        self.assertGreater(ey_r, 2.5)
        self.assertLess(ey_f, 1e-26)

    def test_robot_hydraulic_bulk_modulus_lead_and_mobile_manip_reaction_cbf(self) -> None:
        # Thm 262: Hydraulic bulk-modulus compressibility velocity droop vs dP/dt lead
        _, eh_r = self.wd.compensate_hydraulic_bulk_modulus_lag(0.45, 0.002, 0.0008, 1.4e9, 6.5e8, False)
        vh_f, eh_f = self.wd.compensate_hydraulic_bulk_modulus_lag(0.45, 0.002, 0.0008, 1.4e9, 6.5e8, True)
        self.assertGreater(eh_r, 0.03)
        self.assertAlmostEqual(vh_f, 0.45, places=12)
        self.assertLess(eh_f, 1e-26)

        # Thm 263: Fast arm whip tips mobile base outside L_wb=0.28m vs reaction CBF
        _, tp_r = self.wd.clamp_mobile_manipulator_reaction_zmp(14.0, 8.5, 0.95, 32.0, 0.28, enable_reaction_cbf=False)
        z_f, tp_f = self.wd.clamp_mobile_manipulator_reaction_zmp(14.0, 8.5, 0.95, 32.0, 0.28, enable_reaction_cbf=True)
        self.assertGreater(tp_r, 0.04)
        self.assertEqual(tp_f, 0.0)
        self.assertLessEqual(abs(z_f), 0.28 + 1e-12)

    def test_world_adiabatic_chromatic_and_llm_spherical_head_verifier_hops(self) -> None:
        # Thm 264 & 265: Isothermal gas fallacy vs adiabatic gamma=1.4 + chromatic dispersion warp
        ea_r, _ = self.wd.step_adiabatic_gas_compression(101325.0, 0.01, -0.002, 1.40, False)
        ea_f, fl_res = self.wd.step_adiabatic_gas_compression(101325.0, 0.01, -0.002, 1.40, True)
        self.assertGreater(ea_r, 6e7)
        self.assertLess(ea_f, 1e-20)
        self.assertLess(fl_res, 1e-15)

        rays = np.array([0.35, 0.65, 0.90])
        self.assertGreater(self.wd.align_chromatic_dispersion_channels(rays, 0.022, False), 1e-4)
        self.assertLess(self.wd.align_chromatic_dispersion_channels(rays, 0.022, True), 1e-28)

        # Thm 266 & 267: Tied-embedding rare-token norm starvation + 8-hop cascading agent drift
        h_dir = np.array([1.0, 0.0, 0.0, 0.0])
        e_rare = 0.25 * np.array([0.96, 0.28, 0.0, 0.0])  # Better cosine (0.96), tiny norm (0.25)
        e_freq = 2.80 * np.array([0.55, 0.835, 0.0, 0.0]) # Worse cosine (0.55), huge norm (2.80)
        win_r, _ = self.wd.score_tied_vs_spherical_lm_head(e_rare, e_freq, h_dir, 16.0, False)
        win_f, nd_f = self.wd.score_tied_vs_spherical_lm_head(e_rare, e_freq, h_dir, 16.0, True)
        self.assertFalse(win_r)
        self.assertTrue(win_f)
        self.assertLess(nd_f, 1e-13)

        hops = [0.35] * 8
        self.assertGreater(self.wd.propagate_multihop_agent_pipeline(hops, 0.0, False), 7.5)
        self.assertEqual(self.wd.propagate_multihop_agent_pipeline(hops, 0.0, True), 0.0)


if __name__ == "__main__":
    unittest.main()
