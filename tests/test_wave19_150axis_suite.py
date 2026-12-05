import unittest
import numpy as np
import torch
from src.wave19_150axis_passivity_provenance_engine import (
    MasterSubspaceBank150,
    Wave19PassivityProvenanceWatchdog,
    mgs_fp64,
)


class TestWave19SubspacePassivityProvenanceSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        d = 256
        Q = mgs_fp64(torch.randn(d, 190, dtype=torch.float64))
        C_raw = Q[:, :75] @ (torch.eye(75, dtype=torch.float64) + 0.04 * torch.randn(75, 75, dtype=torch.float64))
        B_raw = Q[:, 75:150] + 0.12 * Q[:, :75]
        self.bank, self.stats = MasterSubspaceBank150.build_150_axis(C_raw, B_raw)
        self.wd = Wave19PassivityProvenanceWatchdog(bank=self.bank)

    def test_150axis_mamba_delta_rule_log_length_and_w4a4_hadamard(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 150)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 156: Mamba-2 Householder Delta-Rule + 128k Log-Length Invariance
        k = np.array([1.0, 0.0, 0.0, 0.0])
        u_orth = np.array([0.0, 1.0, 0.0, 0.0])
        S0 = np.diag([2.0, 5.0, 3.0, 1.0])
        v_new = np.array([9.0, -3.0, 2.0, 1.0])
        eo_raw, _, att_128k_raw = self.wd.update_ssm_and_long_softmax(S0, k, v_new, u_orth, 20.0, 4096.0, 131072.0, 0.80, False)
        eo_fix, ek_fix, att_128k_fix = self.wd.update_ssm_and_long_softmax(S0, k, v_new, u_orth, 20.0, 4096.0, 131072.0, 0.80, True)
        _, _, att_4k_ref = self.wd.update_ssm_and_long_softmax(S0, k, v_new, u_orth, 20.0, 4096.0, 4096.0, 0.80, True)
        self.assertGreater(eo_raw, 0.9)
        self.assertLess(eo_fix, 1e-26)
        self.assertLess(ek_fix, 1e-24)
        self.assertLess(att_128k_raw, att_4k_ref * 0.05)
        self.assertAlmostEqual(att_128k_fix, att_4k_ref, places=12)

        # Thm 157: W4A4 100x Outlier Spike Smearing & Exact Locked-Axis Dot Invariance
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 0.35, size=512)
        x[0] = 45.0  # Massive SwiGLU outlier channel!
        u_lock = np.pad(self.bank.U_locked[:, 0].numpy(), (0, 256))
        mse_raw, _ = self.wd.quantize_w4a4_with_hadamard(x, u_lock, enable_hadamard=False)
        mse_had, dot_drift = self.wd.quantize_w4a4_with_hadamard(x, u_lock, enable_hadamard=True)
        self.assertLess(mse_had, mse_raw * 0.15)
        self.assertLess(dot_drift, 1e-13)

    def test_robot_passivity_slosh_and_drone_esc_gnss_tether_ecbf(self) -> None:
        # Thm 158 & 159: Stribeck stick-slip tank + cable snag + liquid slosh zeroing
        p_raw, sn_raw = self.wd.step_stribeck_and_snag_guard(0.4, 3.0, 8.0, 2.5, 85.0, 40.0, False)
        p_fix, sn_fix = self.wd.step_stribeck_and_snag_guard(0.4, 3.0, 8.0, 2.5, 85.0, 40.0, True)
        self.assertGreater(p_raw, 0.4)
        self.assertGreater(sn_raw, 40.0)
        self.assertLess(p_fix, -0.7)
        self.assertEqual(sn_fix, 0.0)

        _, sl_flat = self.wd.compute_cup_slosh_lateral_accel(4.2, tilt_apparent_gravity=False)
        _, sl_tilt = self.wd.compute_cup_slosh_lateral_accel(4.2, tilt_apparent_gravity=True)
        self.assertAlmostEqual(abs(sl_flat), 4.2, places=12)
        self.assertLess(abs(sl_tilt), 1e-14)

        # Thm 160 & 161: ESC slew + GNSS Mahalanobis + Tether ECBF at r = L_tether
        slw_r, gps_r = self.wd.guard_esc_slew_and_gnss_spoof(0.1, 0.95, 0.20, 15.0, enable_guard=False)
        slw_f, gps_f = self.wd.guard_esc_slew_and_gnss_spoof(0.1, 0.95, 0.20, 15.0, enable_guard=True)
        self.assertGreater(slw_r, 0.6)
        self.assertGreater(gps_r, 90.0)
        self.assertEqual(slw_f, 0.0)
        self.assertEqual(gps_f, 0.0)

        vr_snap, m_snap = self.wd.clamp_tether_radial_velocity(12.0, 12.0, 3.5, enable_ecbf=False)
        vr_cbf, m_cbf   = self.wd.clamp_tether_radial_velocity(12.0, 12.0, 3.5, enable_ecbf=True)
        self.assertGreater(vr_snap, 3.0)
        self.assertLess(m_snap, -80.0)
        self.assertLessEqual(vr_cbf, 0.0)
        self.assertGreaterEqual(m_cbf, 0.0)

    def test_world_helmholtz_scale_lock_and_swarm_provenance_pcp(self) -> None:
        # Thm 162: Helmholtz divergence-free projection + ballistic gravity scale lock
        dv_r, zs_r = self.wd.project_incompressible_and_metric_scale(np.array([1.4, 0.9, -0.3]), 8.0, 2.5, enable_physics_lock=False)
        dv_f, zs_f = self.wd.project_incompressible_and_metric_scale(np.array([1.4, 0.9, -0.3]), 8.0, 2.5, enable_physics_lock=True)
        self.assertGreater(dv_r, 3.9)
        self.assertGreater(zs_r, 140.0)
        self.assertLess(dv_f, 1e-26)
        self.assertLess(zs_f, 1e-26)

        # Thm 163: 3-agent single-URL echo chamber (rho=1 -> ESS=1.0 -> quorum rejected!) + PCP lock wait
        _, q_naive, w_naive = self.wd.audit_swarm_echo_and_lock_priority(1.0, 12.0, 6, 40.0, False)
        ess_fix, q_fix, w_fix = self.wd.audit_swarm_echo_and_lock_priority(1.0, 12.0, 6, 40.0, True)
        self.assertTrue(q_naive)
        self.assertGreater(w_naive, 240.0)
        self.assertAlmostEqual(ess_fix, 1.0, places=12)
        self.assertFalse(q_fix)
        self.assertAlmostEqual(w_fix, 12.0, places=12)


if __name__ == "__main__":
    unittest.main()
