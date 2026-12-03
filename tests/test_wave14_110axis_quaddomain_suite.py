import unittest
import numpy as np
import torch
from src.wave14_110axis_quaddomain_engine import (
    MasterSubspaceBank110,
    Wave14QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave14QuadDomainSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 176
        Q = mgs_fp64(torch.randn(self.d, 136, dtype=torch.float64))
        C_raw = Q[:, :55] @ (torch.eye(55, dtype=torch.float64) + 0.05 * torch.randn(55, 55, dtype=torch.float64))
        B_raw = Q[:, 55:110] + 0.14 * Q[:, :55]
        self.bank, self.stats = MasterSubspaceBank110.build_110_axis(C_raw, B_raw)
        self.wd = Wave14QuadDomainWatchdog(bank=self.bank)

    def test_110axis_drone_battery_sag_and_vio_lever_arm(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 110)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        f_droop = self.wd.compute_battery_sag_thrust(16.8, 3.2, 12.0, compensate_sag=False)
        f_comp  = self.wd.compute_battery_sag_thrust(16.8, 3.2, 12.0, compensate_sag=True)
        self.assertLess(f_droop, 10.0)
        self.assertAlmostEqual(f_comp, 12.0, places=12)

        v_runaway = self.wd.estimate_vio_body_velocity(0.0, angular_rate_omega=4.5, lever_arm_m=0.14, compensate_extrinsics=False)
        v_clean   = self.wd.estimate_vio_body_velocity(0.0, angular_rate_omega=4.5, lever_arm_m=0.14, compensate_extrinsics=True)
        self.assertGreater(abs(v_runaway), 0.6)
        self.assertAlmostEqual(v_clean, 0.0, places=12)

    def test_robot_contact_low_tau_and_spinal_stopping_reflex(self) -> None:
        var_beta = self.wd.contact_submm_error_variance(0.5, w_beta_default=0.089, w_contact_boost=0.50, boost_low_tau=False)
        var_boost = self.wd.contact_submm_error_variance(0.5, w_beta_default=0.089, w_contact_boost=0.50, boost_low_tau=True)
        self.assertGreater(var_beta, var_boost * 5.5)

        # 1.5 m/s with 180ms cloud delay overruns 0.25m clearance; 5ms spinal tactile reflex stops safely!
        d_cloud = self.wd.compute_contact_stopping_distance(1.5, 8.0, cloud_delay_s=0.180, local_reflex_s=0.005, use_spinal_reflex=False)
        d_local = self.wd.compute_contact_stopping_distance(1.5, 8.0, cloud_delay_s=0.180, local_reflex_s=0.005, use_spinal_reflex=True)
        self.assertGreater(d_cloud, 0.40)
        self.assertLess(d_local, 0.16)

    def test_world_loop_closure_3d_judge_and_agent_handshake_mutant_gate(self) -> None:
        s0 = np.array([3.0, -2.0, 5.0])
        drifts = np.array([[0.3, -0.2, 0.4], [0.2, -0.1, 0.5], [0.4, -0.3, 0.2]])
        s_drift = self.wd.render_loop_revisit_scene(s0, drifts, snap_pose_memory=False)
        s_snap  = self.wd.render_loop_revisit_scene(s0, drifts, snap_pose_memory=True)
        self.assertGreater(np.linalg.norm(s_drift - s0), 1.4)
        self.assertLess(np.linalg.norm(s_snap - s0), 1e-12)

        self.assertEqual(self.wd.evaluate_world_consistency(0.0, 2.5, enforce_3d_invariant=False), 0.0)
        self.assertGreater(self.wd.evaluate_world_consistency(0.0, 2.5, enforce_3d_invariant=True), 6.0)

        self.assertGreater(self.wd.execute_dual_agent_interface(1.0, -1.0, require_state_handshake=False), 3.9)
        self.assertEqual(self.wd.execute_dual_agent_interface(1.0, -1.0, require_state_handshake=True), 0.0)

        # Rubber-stamp verifier approves both candidate (1) and seeded mutant (1) -> blocked!
        self.assertEqual(self.wd.gate_verifier_decision(1, 1, enforce_mutant_challenge=False), 1)
        self.assertEqual(self.wd.gate_verifier_decision(1, 1, enforce_mutant_challenge=True), 0)
        self.assertEqual(self.wd.gate_verifier_decision(1, 0, enforce_mutant_challenge=True), 1)


if __name__ == "__main__":
    unittest.main()
