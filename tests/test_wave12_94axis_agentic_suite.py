import unittest
import numpy as np
import torch
from src.wave12_94axis_agentic_engine import MasterSubspaceBank94, Wave12AgenticWatchdog, mgs_fp64


class TestWave12AgenticOrchestrationSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 144
        Q = mgs_fp64(torch.randn(self.d, 112, dtype=torch.float64))
        C_raw = Q[:, :47] @ (torch.eye(47, dtype=torch.float64) + 0.05 * torch.randn(47, 47, dtype=torch.float64))
        B_raw = Q[:, 47:94] + 0.15 * Q[:, :47]
        self.bank, self.stats = MasterSubspaceBank94.build_94_axis(C_raw, B_raw)
        self.wd = Wave12AgenticWatchdog(bank=self.bank)

    def test_94axis_orthonormality_fork_governor_and_jitter(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 94)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        n_bomb = self.wd.simulate_delegation_tree(3, 6, root_budget=24.0, min_spawn_cost=2.0, enforce_budget_cap=False)
        n_cap  = self.wd.simulate_delegation_tree(3, 6, root_budget=24.0, min_spawn_cost=2.0, enforce_budget_cap=True)
        self.assertEqual(n_bomb, 1093)
        self.assertEqual(n_cap, 12)

        self.assertEqual(self.wd.pairwise_retry_collision_prob(16, rounds=2, enable_jitter=False), 1.0)
        self.assertAlmostEqual(self.wd.pairwise_retry_collision_prob(16, rounds=2, enable_jitter=True), 1.0 / 256.0, places=12)

    def test_pagination_cursor_tool_pruning_and_hermetic_cow(self) -> None:
        s_part, cert_p = self.wd.aggregate_paginated_stream([10.0, 15.0, 25.0], exhaust_all_cursors=False)
        s_full, cert_f = self.wd.aggregate_paginated_stream([10.0, 15.0, 25.0], exhaust_all_cursors=True)
        self.assertFalse(cert_p)
        self.assertEqual(s_part, 10.0)
        self.assertTrue(cert_f)
        self.assertEqual(s_full, 50.0)

        p_flat = self.wd.target_tool_selection_prob(8.0, 0.5, m_flat_tools=120, k_pruned_tools=6, prune_hierarchically=False)
        p_hier = self.wd.target_tool_selection_prob(8.0, 0.5, m_flat_tools=120, k_pruned_tools=6, prune_hierarchically=True)
        self.assertGreater(p_hier, p_flat * 5.5)

        # Dirty sandbox falsely accepts broken candidate u = mu_d - b_bleed, whereas CoW reset rejects it!
        self.assertEqual(self.wd.evaluate_candidate_in_sandbox(7.0, 10.0, prior_bleed=3.0, reset_cow_snapshot=False), 0.0)
        self.assertEqual(self.wd.evaluate_candidate_in_sandbox(7.0, 10.0, prior_bleed=3.0, reset_cow_snapshot=True), 9.0)

    def test_hitl_escalation_vcg_credit_and_slot_fingerprinted_cache(self) -> None:
        act_hi, r_hi = self.wd.route_human_escalation(0.35, 100.0, 2.0, calibrate_gate=True)
        act_lo, r_lo = self.wd.route_human_escalation(0.0, 100.0, 2.0, calibrate_gate=True)
        self.assertEqual(act_hi, "ESCALATE_TO_HUMAN")
        self.assertEqual(r_hi, 2.0)
        self.assertEqual(act_lo, "EXECUTE_AUTONOMOUSLY")
        self.assertEqual(r_lo, 0.0)

        work_eq, surp_eq = self.wd.subagent_effort_decision(10.0, 3.0, swarm_size_n=5, use_vcg_marginal_credit=False)
        work_vcg, surp_vcg = self.wd.subagent_effort_decision(10.0, 3.0, swarm_size_n=5, use_vcg_marginal_credit=True)
        self.assertFalse(work_eq)
        self.assertEqual(surp_eq, 0.0)
        self.assertTrue(work_vcg)
        self.assertEqual(surp_vcg, 7.0)

        q1 = np.array([10.0, 0.5])
        q2 = np.array([10.0, -0.5])  # Cosine ~ 0.995!
        val_alias, hit_a = self.wd.lookup_or_compute_cache(
            q2, {"env": "prod"}, q1, {"env": "staging"}, cached_val=-99.0, true_compute_val=42.0, require_slot_fingerprint=False
        )
        val_safe, hit_s = self.wd.lookup_or_compute_cache(
            q2, {"env": "prod"}, q1, {"env": "staging"}, cached_val=-99.0, true_compute_val=42.0, require_slot_fingerprint=True
        )
        self.assertTrue(hit_a)
        self.assertEqual(val_alias, -99.0)
        self.assertFalse(hit_s)
        self.assertEqual(val_safe, 42.0)


if __name__ == "__main__":
    unittest.main()
