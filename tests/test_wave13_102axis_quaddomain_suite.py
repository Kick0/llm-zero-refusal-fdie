import unittest
import numpy as np
import torch
from src.wave13_102axis_quaddomain_engine import (
    MasterSubspaceBank102,
    Wave13QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave13QuadDomainSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 160
        Q = mgs_fp64(torch.randn(self.d, 120, dtype=torch.float64))
        C_raw = Q[:, :51] @ (torch.eye(51, dtype=torch.float64) + 0.05 * torch.randn(51, 51, dtype=torch.float64))
        B_raw = Q[:, 51:102] + 0.14 * Q[:, :51]
        self.bank, self.stats = MasterSubspaceBank102.build_102_axis(C_raw, B_raw)
        self.wd = Wave13QuadDomainWatchdog(bank=self.bank)

    def test_102axis_drone_antipodal_quat_and_tilt_prioritized_allocation(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 102)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        q_antipodal = np.array([-0.998, 0.063, 0.0, 0.0])
        e_unwind = self.wd.quaternion_attitude_error_energy(q_antipodal, align_hemisphere=False)
        e_short  = self.wd.quaternion_attitude_error_energy(q_antipodal, align_hemisphere=True)
        self.assertGreater(e_unwind, 3.9)
        self.assertLess(e_short, 0.01)

        uxy_prop, _ = self.wd.allocate_post_failure_thrust(12.0, req_tilt_xy=10.5, req_yaw_psi=6.0, prioritize_tilt=False)
        uxy_prio, upsi_prio = self.wd.allocate_post_failure_thrust(12.0, req_tilt_xy=10.5, req_yaw_psi=6.0, prioritize_tilt=True)
        self.assertLess(uxy_prop, 8.0)
        self.assertAlmostEqual(uxy_prio, 10.5, places=12)
        self.assertAlmostEqual(upsi_prio, 1.5, places=12)

    def test_robot_vla_chunk_ensembling_and_dualvla_pcgrad(self) -> None:
        d_raw, j_raw = self.wd.execute_vla_chunk_horizon(16, 2, 0.08, u_prev=1.0, u_new=2.5, enable_guard=False)
        d_fix, j_fix = self.wd.execute_vla_chunk_horizon(16, 2, 0.08, u_prev=1.0, u_new=2.5, enable_guard=True)
        self.assertLess(d_fix, d_raw * 0.02)
        self.assertLess(j_fix, j_raw * 0.15)

        gm = self.bank.C_star[:, 48] * 2.0
        gc = -0.85 * gm + 1.5 * self.bank.C_star[:, 0]
        _, desc_raw = self.wd.combine_reasoning_and_motor_gradients(gm, gc, orthogonalize_cot=False)
        _, desc_fix = self.wd.combine_reasoning_and_motor_gradients(gm, gc, orthogonalize_cot=True)
        self.assertAlmostEqual(desc_fix, 4.0, places=10)
        self.assertGreater(desc_fix, desc_raw * 6.0)

    def test_world_model_permanence_fact_and_agentic_tombstone_canary(self) -> None:
        true_traj = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        vis_mask  = [1, 1, 0, 0, 0, 1]
        p_naive = self.wd.track_through_occlusion(true_traj, vis_mask, use_permanence_register=False)
        p_perm  = self.wd.track_through_occlusion(true_traj, vis_mask, use_permanence_register=True)
        self.assertEqual(p_naive[3], 0.0)
        self.assertAlmostEqual(p_perm[3], 3.0, places=12)
        self.assertAlmostEqual(p_perm[4], 4.0, places=12)

        y_opt  = self.wd.predict_action_consequence(True, v_fail=0.1, v_succ=1.0, causal_action_weight=0.15, enforce_fact_split=False)
        y_fact = self.wd.predict_action_consequence(True, v_fail=0.1, v_succ=1.0, causal_action_weight=0.15, enforce_fact_split=True)
        self.assertGreater(y_opt, 0.8)
        self.assertAlmostEqual(y_fact, 0.1, places=12)

        entries = [(4, 0.65, 8080.0), (19, 0.35, 9090.0)]
        self.assertNotEqual(self.wd.resolve_versioned_context_key(entries, enforce_lamport_tombstone=False), 9090.0)
        self.assertEqual(self.wd.resolve_versioned_context_key(entries, enforce_lamport_tombstone=True), 9090.0)

        mon_blind = self.wd.monitor_pipeline_mutation(0.0, 2.4, inject_canary=False)
        mon_can   = self.wd.monitor_pipeline_mutation(0.0, 2.4, inject_canary=True)
        self.assertFalse(mon_blind["alarm_triggered"])
        self.assertTrue(mon_can["alarm_triggered"])


if __name__ == "__main__":
    unittest.main()
