import unittest
import numpy as np
import torch
from src.wave38_302axis_quaddomain_engine import (
    MasterSubspaceBank302,
    Wave38QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave38QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 328, dtype=torch.float64))
        C_raw = Q[:, :151] @ (torch.eye(151, dtype=torch.float64) + 0.04 * torch.randn(151, 151, dtype=torch.float64))
        B_raw = Q[:, 151:302] + 0.12 * Q[:, :151]
        self.bank, self.stats = MasterSubspaceBank302.build_302_axis(C_raw, B_raw)
        self.wd = Wave38QuadDomainWatchdog(bank=self.bank)

    def test_302axis_drone_aeroelastic_divergence_and_hard_soft_iron_cal(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 302)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 316: High-speed dynamic pressure exceeds torsional divergence vs flutter CBF
        _, keff_r, ok_r = self.wd.clamp_aeroelastic_divergence_qdyn(480.0, 120.0, 0.30, 0.20, False)
        _, keff_f, ok_f = self.wd.clamp_aeroelastic_divergence_qdyn(480.0, 120.0, 0.30, 0.20, True)
        self.assertLess(keff_r, -20.0)
        self.assertFalse(ok_r)
        self.assertGreaterEqual(keff_f, 24.0 - 1e-9)
        self.assertTrue(ok_f)

        # Thm 317: Hard-iron + soft-iron magnetometer ellipsoid distortion vs affine calibration
        em_r, nd_r = self.wd.calibrate_hard_soft_iron_magnetometer((22.0, -14.0), (1.28, 0.78), (11.5, -8.2), False)
        em_f, nd_f = self.wd.calibrate_hard_soft_iron_magnetometer((22.0, -14.0), (1.28, 0.78), (11.5, -8.2), True)
        self.assertGreater(em_r, 300.0)
        self.assertGreater(nd_r, 5.0)
        self.assertLess(em_f, 1e-26)
        self.assertLess(nd_f, 1e-13)

    def test_robot_harmonic_drive_2theta_and_dexterous_rolling_contact_cbf(self) -> None:
        # Thm 318: Strain-wave harmonic drive 2*theta kinematic ripple vs phase canceler
        eh_r, _ = self.wd.cancel_harmonic_drive_2theta_ripple(0.85, 0.42, 0.0085, 0.1, False)
        eh_f, hr_0 = self.wd.cancel_harmonic_drive_2theta_ripple(0.85, 0.42, 0.0085, 0.1, True)
        self.assertGreater(eh_r, 4e-5)
        self.assertLess(eh_f, 1e-30)
        self.assertLess(hr_0, 1e-18)

        # Thm 319: Dexterous curved fingertip rolling arc & pad-edge overrun vs Montana CBF
        ea_r, ov_r = self.wd.step_dexterous_rolling_contact(2.6, 0.012, 0.018, 0.011, False)
        ea_f, ov_f = self.wd.step_dexterous_rolling_contact(2.6, 0.012, 0.018, 0.011, True)
        self.assertGreater(ea_r, 3e-4)
        self.assertGreater(ov_r, 1e-4)
        self.assertLess(ea_f, 1e-30)
        self.assertLessEqual(ov_f, 1e-16)

    def test_world_added_mass_flicker_and_llm_schulman_kl_consistent_ring(self) -> None:
        # Thm 320 & 321: Kelvin-Kirchhoff submerged added mass + 120Hz AC flicker banding
        ek_r, _ = self.wd.project_hydrodynamic_added_mass(45.0, 2.0, 1000.0, 0.004, 0.50, 1.5, False)
        ek_f, ke_t = self.wd.project_hydrodynamic_added_mass(45.0, 2.0, 1000.0, 0.004, 0.50, 1.5, True)
        self.assertGreater(ek_r, 120.0)
        self.assertLess(ek_f, 1e-26)
        self.assertGreater(ke_t, 0.5 * 2.0 * (1.5 ** 2))

        rows_img = np.ones(64) * 0.65
        phases = np.linspace(0.0, 6.0 * np.pi, 64)
        self.assertGreater(self.wd.demodulate_ac_flicker_banding(rows_img, 0.35, phases, False), 0.02)
        self.assertLess(self.wd.demodulate_ac_flicker_banding(rows_img, 0.35, phases, True), 1e-28)

        # Thm 322 & 323: Negative k1 KL farming vs Schulman k3 + Consistent-Hashing Ring
        p_pol = np.array([0.15, 0.55, 0.30])
        q_ref = np.array([0.45, 0.35, 0.20])
        min_k1, b1, nn_k1 = self.wd.estimate_policy_kl_divergence(p_pol, q_ref, False)
        min_k3, b3, nn_k3 = self.wd.estimate_policy_kl_divergence(p_pol, q_ref, True)
        self.assertLess(min_k1, -1.0)
        self.assertFalse(nn_k1)
        self.assertLess(b1, 1e-15)
        self.assertGreaterEqual(min_k3, 0.0)
        self.assertTrue(nn_k3)
        self.assertLess(b3, 1e-15)

        mv_mod, sv_0 = self.wd.migrate_keys_on_worker_join(19, 10000, False)
        mv_rng, sv_r = self.wd.migrate_keys_on_worker_join(19, 10000, True)
        self.assertAlmostEqual(mv_mod, 9500.0, places=9)
        self.assertEqual(sv_0, 0.0)
        self.assertAlmostEqual(mv_rng, 500.0, places=9)
        self.assertAlmostEqual(sv_r, 9000.0, places=9)


if __name__ == "__main__":
    unittest.main()
