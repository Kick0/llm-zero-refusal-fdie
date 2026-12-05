import unittest
import numpy as np
import torch
from src.wave34_270axis_quaddomain_engine import (
    MasterSubspaceBank270,
    Wave34QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave34QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 384
        Q = mgs_fp64(torch.randn(self.d, 296, dtype=torch.float64))
        C_raw = Q[:, :135] @ (torch.eye(135, dtype=torch.float64) + 0.04 * torch.randn(135, 135, dtype=torch.float64))
        B_raw = Q[:, 135:270] + 0.12 * Q[:, :135]
        self.bank, self.stats = MasterSubspaceBank270.build_270_axis(C_raw, B_raw)
        self.wd = Wave34QuadDomainWatchdog(bank=self.bank)

    def test_270axis_drone_gyro_g_sensitivity_and_prop_advance_boost(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 270)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 284: High-g sprint MEMS gyro linear-g sensitivity drift vs accelerometer FF
        eg_r = self.wd.compensate_gyro_linear_g_sensitivity(0.0, 0.0035, 24.0, 8.0, False)
        eg_f = self.wd.compensate_gyro_linear_g_sensitivity(0.0, 0.0035, 24.0, 8.0, True)
        self.assertGreater(eg_r, 0.4)
        self.assertLess(eg_f, 1e-26)

        # Thm 285: Forward-flight propeller advance-ratio thrust decay vs RPM^2 boost
        _, ep_r = self.wd.boost_propeller_advance_inflow_rpm(28.0, 1.4e-5, 0.85, 22.0, False)
        tp_f, ep_f = self.wd.boost_propeller_advance_inflow_rpm(28.0, 1.4e-5, 0.85, 22.0, True)
        self.assertGreater(ep_r, 300.0)
        self.assertAlmostEqual(tp_f, 28.0, places=12)
        self.assertLess(ep_f, 1e-24)

    def test_robot_regen_overvoltage_cbf_and_leadscrew_self_locking_drive(self) -> None:
        # Thm 286: Heavy-limb braking regenerative DC-bus OVP spike vs shunt/current CBF
        vb_r, ok_r = self.wd.clamp_regenerative_braking_overvoltage(45.0, 48.0, 56.0, 0.25, 1.5, False)
        vb_f, ok_f = self.wd.clamp_regenerative_braking_overvoltage(45.0, 48.0, 56.0, 0.25, 1.5, True)
        self.assertGreater(vb_r, 58.0)   # Blew past 56V MOSFET OVP ceiling!
        self.assertFalse(ok_r)
        self.assertLessEqual(vb_f, 54.5 + 1e-12)
        self.assertTrue(ok_f)

        # Thm 287: Self-locked lead-screw lift efficiency loss & lowering jam vs quadrant drive
        el_r, _ = self.wd.drive_self_locking_leadscrew(400.0, 0.002, 0.38, 1.2, 0.5, False, False)
        el_f, _ = self.wd.drive_self_locking_leadscrew(400.0, 0.002, 0.38, 1.2, 0.5, False, True)
        _, dn_r = self.wd.drive_self_locking_leadscrew(400.0, 0.002, 0.38, 1.2, 0.5, True, False)
        _, dn_f = self.wd.drive_self_locking_leadscrew(400.0, 0.002, 0.38, 1.2, 0.5, True, True)
        self.assertGreater(el_r, 60000.0)
        self.assertLess(el_f, 1e-24)
        self.assertFalse(dn_r)
        self.assertTrue(dn_f)

    def test_world_spectral_cast_shallow_water_and_llm_moe_zloss_usl_swarm(self) -> None:
        # Thm 288 & 289: Underwater red-loss color cast + Shallow-water dry-bed positivity
        cs_r, ms_r = self.wd.restore_wavelength_selective_cast(0.75, 0.14, 0.55, 0.82, enable_spectral_restore=False)
        cs_f, ms_f = self.wd.restore_wavelength_selective_cast(0.75, 0.14, 0.55, 0.82, enable_spectral_restore=True)
        self.assertGreater(cs_r, 0.3)
        self.assertGreater(ms_r, 0.1)
        self.assertLess(cs_f, 1e-26)
        self.assertLess(ms_f, 1e-26)

        _, _, ok_sw_r = self.wd.project_shallow_water_drybed(-0.18, enforce_drybed_clamp=False)
        cel_dry, _, ok_sw_f = self.wd.project_shallow_water_drybed(-0.18, enforce_drybed_clamp=True)
        self.assertFalse(ok_sw_r)
        self.assertTrue(ok_sw_f)
        self.assertEqual(cel_dry, 0.0)

        # Thm 290 & 291: MoE router +85 common-mode logit drift + Amdahl/USL merge collapse
        logits = np.array([1.8, -0.4, 0.9, -1.3]) + 85.0
        zl_r, _ = self.wd.center_moe_router_logits(logits, False)
        zl_f, p_dr = self.wd.center_moe_router_logits(logits, True)
        self.assertGreater(zl_r, 7000.0)
        self.assertLess(zl_f, 10.0)
        self.assertLess(p_dr, 1e-14)

        _, ok_usl_r = self.wd.evaluate_parallel_swarm_merge_latency(20.0, 120.0, 12, 15.0, False)
        _, ok_usl_f = self.wd.evaluate_parallel_swarm_merge_latency(20.0, 120.0, 12, 15.0, True)
        self.assertFalse(ok_usl_r)   # 12 agents took 210ms > 1-agent 155ms!
        self.assertTrue(ok_usl_f)    # Sharded 12 agents took 45ms < 155ms!


if __name__ == "__main__":
    unittest.main()
