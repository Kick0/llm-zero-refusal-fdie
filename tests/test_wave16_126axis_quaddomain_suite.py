import unittest
import numpy as np
import torch
from src.wave16_126axis_quaddomain_engine import (
    MasterSubspaceBank126,
    Wave16QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave16QuadDomainSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 192
        Q = mgs_fp64(torch.randn(self.d, 154, dtype=torch.float64))
        C_raw = Q[:, :63] @ (torch.eye(63, dtype=torch.float64) + 0.05 * torch.randn(63, 63, dtype=torch.float64))
        B_raw = Q[:, 63:126] + 0.13 * Q[:, :63]
        self.bank, self.stats = MasterSubspaceBank126.build_126_axis(C_raw, B_raw)
        self.wd = Wave16QuadDomainWatchdog(bank=self.bank)

    def test_126axis_drone_vrs_escape_and_blade_flapping_feedforward(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 126)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        loss_stall = self.wd.compute_vrs_residual_lift_loss(10.0, 2.5, escape_vh=5.0, enable_lateral_escape=False)
        loss_esc   = self.wd.compute_vrs_residual_lift_loss(10.0, 2.5, escape_vh=5.0, enable_lateral_escape=True)
        self.assertAlmostEqual(loss_stall, 10.0, places=12)
        self.assertAlmostEqual(loss_esc, 2.0, places=12)

        a_lag = self.wd.track_airspeed_acceleration(3.0, d_flap=0.18, v_airspeed=12.0, compensate_flapping=False)
        a_ff  = self.wd.track_airspeed_acceleration(3.0, d_flap=0.18, v_airspeed=12.0, compensate_flapping=True)
        self.assertLess(a_lag, 1.0)
        self.assertAlmostEqual(a_ff, 3.0, places=12)

    def test_robot_deadzone_precomp_and_dls_singularity_bound(self) -> None:
        # Sub-gap command 0.04m inside 0.06m deadzone is 100% paralyzed without pre-compensation
        self.assertEqual(self.wd.actuate_through_deadzone(0.04, 0.06, precompensate_gap=False), 0.0)
        self.assertAlmostEqual(self.wd.actuate_through_deadzone(0.04, 0.06, precompensate_gap=True), 0.04, places=12)
        self.assertAlmostEqual(self.wd.actuate_through_deadzone(-0.09, 0.06, precompensate_gap=True), -0.09, places=12)

        q_blowup = self.wd.compute_jacobian_joint_velocity(0.002, 1.2, damping_lambda=0.15, use_dls=False)
        q_dls    = self.wd.compute_jacobian_joint_velocity(0.002, 1.2, damping_lambda=0.15, use_dls=True)
        q_zero   = self.wd.compute_jacobian_joint_velocity(0.0, 1.2, damping_lambda=0.15, use_dls=True)
        self.assertGreater(abs(q_blowup), 500.0)
        self.assertLessEqual(abs(q_dls), 1.2 / (2.0 * 0.15) + 1e-12)
        self.assertEqual(q_zero, 0.0)

    def test_world_entropy_arrow_mass_continuity_and_agent_hlc_lens(self) -> None:
        _, v_rev = self.wd.step_macroscopic_entropy(5.0, -1.8, enforce_second_law=False)
        s_th, v_th = self.wd.step_macroscopic_entropy(5.0, -1.8, enforce_second_law=True)
        self.assertGreater(v_rev, 3.0)
        self.assertEqual(v_th, 0.0)
        self.assertAlmostEqual(s_th, 5.0, places=12)

        m0 = np.array([4.0, 6.0, 5.0])
        m_raw = np.array([4.8, 6.7, 5.6])  # +2.1 mass creation artifact
        _, err_raw = self.wd.project_mass_conserving_state(m0, m_raw, enforce_continuity=False)
        m_proj, err_proj = self.wd.project_mass_conserving_state(m0, m_raw, enforce_continuity=True)
        self.assertGreater(err_raw, 4.0)
        self.assertLess(err_proj, 1e-26)
        self.assertAlmostEqual(float(np.sum(m_proj)), 15.0, places=12)

        _, ok_wall = self.wd.stamp_causal_child_event(100.0, net_transit=5.0, recv_clock_skew=25.0, use_hlc=False)
        ts_hlc, ok_hlc = self.wd.stamp_causal_child_event(100.0, net_transit=5.0, recv_clock_skew=25.0, use_hlc=True)
        self.assertFalse(ok_wall)
        self.assertTrue(ok_hlc)
        self.assertGreaterEqual(ts_hlc, 101.0)

        _, err_def = self.wd.translate_versioned_payload(49.95, 100.0, use_bidirectional_lens=False)
        v_lns, err_lns = self.wd.translate_versioned_payload(49.95, 100.0, use_bidirectional_lens=True)
        self.assertGreater(err_def, 1e6)
        self.assertAlmostEqual(v_lns, 4995.0, places=10)
        self.assertLess(err_lns, 1e-24)


if __name__ == "__main__":
    unittest.main()
