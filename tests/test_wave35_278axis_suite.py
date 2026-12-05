import unittest
import numpy as np
import torch
from src.wave35_278axis_quaddomain_engine import (
    MasterSubspaceBank278,
    Wave35QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave35QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 304, dtype=torch.float64))
        C_raw = Q[:, :139] @ (torch.eye(139, dtype=torch.float64) + 0.04 * torch.randn(139, 139, dtype=torch.float64))
        B_raw = Q[:, 139:278] + 0.12 * Q[:, :139]
        self.bank, self.stats = MasterSubspaceBank278.build_278_axis(C_raw, B_raw)
        self.wd = Wave35QuadDomainWatchdog(bank=self.bank)

    def test_278axis_drone_coning_bortz_and_gnss_nlos_multipath_gate(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 278)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 292: Out-of-phase 2-axis coning vibration yaw runaway vs Bortz cross-product
        ec_raw = self.wd.integrate_coning_attitude_cycles((0.035, 0.0), (0.0, 0.040), 400, False)
        ec_fix = self.wd.integrate_coning_attitude_cycles((0.035, 0.0), (0.0, 0.040), 400, True)
        self.assertGreater(ec_raw, 0.07)
        self.assertLess(ec_fix, 1e-28)

        # Thm 293: Urban-canyon +18m wall reflection GNSS jump vs C/N0 + innovation gate
        em_raw = self.wd.fuse_gnss_urban_multipath(10.0, 18.0, 26.0, enable_nlos_quarantine=False)
        em_fix = self.wd.fuse_gnss_urban_multipath(10.0, 18.0, 26.0, enable_nlos_quarantine=True)
        self.assertGreater(em_raw, 1200.0)
        self.assertEqual(em_fix, 0.0)

    def test_robot_polytope_ray_wrench_and_unknown_payload_wrench_id(self) -> None:
        # Thm 294: Per-axis torque saturation skews force angle vs polytope ray scaling
        sk_r, box_r = self.wd.allocate_saturated_wrench_ray(45.0, 12.0, 18.0, False)
        sk_f, box_f = self.wd.allocate_saturated_wrench_ray(45.0, 12.0, 18.0, True)
        self.assertTrue(box_r and box_f)
        self.assertGreater(sk_r, 1e5)
        self.assertLess(sk_f, 1e-24)

        # Thm 295: Unknown +3.4kg picked payload drop vs liftoff wrench-innovation ID
        _, ea_r = self.wd.lift_unknown_payload_with_wrench_id(1.5, 3.4, 2.5, enable_wrench_mass_id=False)
        dm_h, ea_f = self.wd.lift_unknown_payload_with_wrench_id(1.5, 3.4, 2.5, enable_wrench_mass_id=True)
        self.assertGreater(ea_r, 70.0)
        self.assertAlmostEqual(dm_h, 3.4, places=12)
        self.assertLess(ea_f, 1e-26)

    def test_world_leapfrog_courant_poisson_and_llm_mla_2pc_lease(self) -> None:
        # Thm 296 & 297: Supercritical wave leapfrog blowup + Invalid Poisson ratio
        _, mod_r, ok_w_r = self.wd.step_leapfrog_wave_dispersion(6.5, False)
        _, mod_f, ok_w_f = self.wd.step_leapfrog_wave_dispersion(6.5, True)
        self.assertGreater(mod_r, 14.0)
        self.assertFalse(ok_w_r)
        self.assertAlmostEqual(mod_f, 1.0, places=12)
        self.assertTrue(ok_w_f)

        _, _, _, ok_p_r = self.wd.project_isotropic_poisson_moduli(2.0e7, 0.58, enable_poisson_clamp=False)
        k_b, g_s, e_err, ok_p_f = self.wd.project_isotropic_poisson_moduli(2.0e7, 0.58, enable_poisson_clamp=True)
        self.assertFalse(ok_p_r)
        self.assertTrue(ok_p_f)
        self.assertGreater(k_b, 0.0)
        self.assertGreater(g_s, 0.0)
        self.assertLess(e_err, 1e-6)

        # Thm 298 & 299: MLA weight absorption + Shared-RoPE + Cooperative 2PC lease
        rng = np.random.default_rng(2026)
        e_abs, e_rope, saved = self.wd.evaluate_mla_decoupled_attention(
            rng.normal(size=128), rng.normal(size=(128, 32)), rng.normal(size=32),
            np.array([0.8, -0.6]), np.array([-0.3, 0.9]), 1.7, 0.4, 32, 128
        )
        self.assertLess(e_abs, 1e-13)
        self.assertLess(e_rope, 1e-15)
        self.assertGreater(saved, 4000)

        h_raw, _ = self.wd.resolve_2pc_coordinator_crash(30000.0, 150.0, 50.0, 12.0, False, False)
        h_fix, dv_fix = self.wd.resolve_2pc_coordinator_crash(30000.0, 150.0, 50.0, 12.0, True, True)
        self.assertAlmostEqual(h_raw, 30000.0, places=9)
        self.assertAlmostEqual(h_fix, 150.0, places=9)
        self.assertEqual(dv_fix, 0.0)


if __name__ == "__main__":
    unittest.main()
