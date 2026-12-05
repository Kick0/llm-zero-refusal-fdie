import hashlib
import hmac
import unittest
import numpy as np
import torch
from src.wave20_158axis_quaddomain_engine import (
    MasterSubspaceBank158,
    Wave20QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave20QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        d = 256
        Q = mgs_fp64(torch.randn(d, 198, dtype=torch.float64))
        C_raw = Q[:, :79] @ (torch.eye(79, dtype=torch.float64) + 0.04 * torch.randn(79, 79, dtype=torch.float64))
        B_raw = Q[:, 79:158] + 0.12 * Q[:, :79]
        self.bank, self.stats = MasterSubspaceBank158.build_158_axis(C_raw, B_raw)
        self.wd = Wave20QuadDomainWatchdog(bank=self.bank)

    def test_158axis_drone_antiwindup_and_rolling_shutter_deskew(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 158)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 164: Actuator saturation integrator windup overshoot vs conditional clamp
        ov_raw = self.wd.step_saturated_altitude_integrator(12.0, 18.0, 4.0, 0.5, 3.0, 10, False)
        ov_fix = self.wd.step_saturated_altitude_integrator(12.0, 18.0, 4.0, 0.5, 3.0, 10, True)
        self.assertGreater(ov_raw, 200.0)
        self.assertEqual(ov_fix, 0.0)

        # Thm 165: CMOS rolling-shutter row shear under pitch rate vs gyro deskew
        rs_raw = self.wd.deskew_rolling_shutter_flow(0.0, 0.85, 420.0, 3.2, 0.025, False)
        rs_fix = self.wd.deskew_rolling_shutter_flow(0.0, 0.85, 420.0, 3.2, 0.025, True)
        self.assertGreater(rs_raw, 700.0)
        self.assertLess(rs_fix, 1e-24)

    def test_robot_contact_impedance_softening_and_stator_thermal_cbf(self) -> None:
        # Thm 166: Rigid-surface woodpecker bounce vs normal impedance softening
        m2_stiff, ok_stiff = self.wd.step_rigid_surface_contact(0.01, 0.01, 25.0, 3500.0, 2800.0, False)
        m2_soft, ok_soft   = self.wd.step_rigid_surface_contact(0.01, 0.01, 25.0, 3500.0, 2800.0, True)
        self.assertGreater(m2_stiff, 2.0)
        self.assertFalse(ok_stiff)
        self.assertLess(m2_soft, 0.05)
        self.assertTrue(ok_soft)

        # Thm 167: Stator +95C copper resistance droop + overheat Joule CBF
        td_raw, cbf_raw = self.wd.drive_heated_stator_with_thermal_cbf(14.0, 95.0, 82.0, 85.0, 18.0, 40.0, 95.0, enable_thermal_guard=False)
        td_fix, cbf_fix = self.wd.drive_heated_stator_with_thermal_cbf(14.0, 95.0, 82.0, 85.0, 18.0, 40.0, 95.0, enable_thermal_guard=True)
        self.assertGreater(td_raw, 10.0)
        self.assertLess(cbf_raw, -1.0)
        self.assertLess(td_fix, 1e-24)
        self.assertGreaterEqual(cbf_fix, -1e-12)

    def test_world_spin_casimir_shadow_split_and_agent_patch_sbom_hmac(self) -> None:
        # Thm 168 & 169: Lie-Poisson spin Casimir + restitution clamp + shadow-geometry split
        cas_r, ke_r = self.wd.enforce_spin_casimir_and_restitution(np.array([3.0, 4.0]), np.array([6.0, 8.0]), 1.35, 4.0, False)
        cas_f, ke_f = self.wd.enforce_spin_casimir_and_restitution(np.array([3.0, 4.0]), np.array([6.0, 8.0]), 1.35, 4.0, True)
        self.assertGreater(cas_r, 5000.0)
        self.assertGreater(ke_r, 12.0)
        self.assertLess(cas_f, 1e-24)
        self.assertEqual(ke_f, 0.0)

        self.assertGreater(self.wd.decode_geometry_under_cast_shadow(0.0, -1.4, False), 1.9)
        self.assertLess(self.wd.decode_geometry_under_cast_shadow(0.0, -1.4, True), 1e-26)

        # Thm 170: 4096 vision patches vs 20 text tokens + alpha=0 speculative cliff
        sh_r, ms_r = self.wd.balance_modality_and_gate_spec_draft(20, 1.0, 4096, 3.0, 0.0, 24.0, 5.0, 5, False)
        sh_f, ms_f = self.wd.balance_modality_and_gate_spec_draft(20, 1.0, 4096, 3.0, 0.0, 24.0, 5.0, 5, True)
        self.assertLess(sh_r, 0.005)
        self.assertAlmostEqual(sh_f, 0.5, places=12)
        self.assertGreater(ms_r, ms_f + 20.0)

        # Thm 171: Slopsquatted package & forged receipt blocked; attested SBOM passes
        sec = b"archangel-kernel-secret"
        sbom = {"numpy", "torch", "sympy"}
        cmd = "pytest -q :: exit=0"
        good_mac = hmac.new(sec, cmd.encode("utf-8"), hashlib.sha256).hexdigest()
        ok_slop, _ = self.wd.verify_package_and_exec_receipt("torch-fast-lowdin", sbom, True, cmd, good_mac, sec, True)
        _, ok_forg = self.wd.verify_package_and_exec_receipt("torch", sbom, True, cmd, "00" * 32, sec, True)
        ok_pkg, ok_att = self.wd.verify_package_and_exec_receipt("torch", sbom, True, cmd, good_mac, sec, True)
        self.assertFalse(ok_slop)
        self.assertFalse(ok_forg)
        self.assertTrue(ok_pkg and ok_att)


if __name__ == "__main__":
    unittest.main()
