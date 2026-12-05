import unittest
import torch
from src.wave21_166axis_topology_quorum_engine import (
    MasterSubspaceBank166,
    Wave21TopologyQuorumWatchdog,
    mgs_fp64,
)


class TestWave21TopologyQuorumTaintSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 204, dtype=torch.float64))
        C_raw = Q[:, :83] @ (torch.eye(83, dtype=torch.float64) + 0.04 * torch.randn(83, 83, dtype=torch.float64))
        B_raw = Q[:, 83:166] + 0.12 * Q[:, :83]
        self.bank, self.stats = MasterSubspaceBank166.build_166_axis(C_raw, B_raw)
        self.wd = Wave21TopologyQuorumWatchdog(bank=self.bank)

    def test_166axis_multilora_cfg_and_block_diffusion_duplex_echo(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 166)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 172: Overlapping Multi-LoRA + CFG hypersphere burn vs Safe-Harbor Lowdin + sphere clamp
        l1 = torch.randn(self.d, dtype=torch.float64)
        l2 = 0.75 * l1 + 0.25 * torch.randn(self.d, dtype=torch.float64)
        h0 = torch.randn(self.d, dtype=torch.float64)
        dcfg = torch.randn(self.d, dtype=torch.float64)
        ct_r, sh_r, lk_r = self.wd.compose_multilora_and_cfg(l1, l2, 1.5, 1.5, h0, dcfg, 7.5, False)
        ct_f, sh_f, lk_f = self.wd.compose_multilora_and_cfg(l1, l2, 1.5, 1.5, h0, dcfg, 7.5, True)
        self.assertGreater(ct_r, 0.5)
        self.assertGreater(sh_r, 100.0)
        self.assertGreater(lk_r, 0.05)
        self.assertLess(ct_f, 1e-14)
        self.assertLess(sh_f, 1e-24)
        self.assertLess(lk_f, 1e-14)

        # Thm 173: Parallel block-diffusion joint collision + duplex echo self-trigger
        ej_r, ee_r = self.wd.guard_parallel_diffusion_and_duplex_echo(0.8, 0.6, -0.45, 0.0, 0.7, 2.5, enable_guard=False)
        ej_f, ee_f = self.wd.guard_parallel_diffusion_and_duplex_echo(0.8, 0.6, -0.45, 0.0, 0.7, 2.5, enable_guard=True)
        self.assertGreater(ej_r, 0.1)
        self.assertGreater(ee_r, 3.0)
        self.assertEqual(ej_f, 0.0)
        self.assertEqual(ee_f, 0.0)

    def test_robot_rhp_blaschke_rolling_cbf_and_drone_ceiling_vtol(self) -> None:
        # Thm 174 & 175: RHP zero Blaschke reflection + torsional damping + rolling contact CBF
        u2_r, tm_r = self.wd.step_rhp_zero_and_torsional_drive(2.0, 1.6, 0.01, 45.0, enable_guard=False)
        u2_f, tm_f = self.wd.step_rhp_zero_and_torsional_drive(2.0, 1.6, 0.01, 45.0, enable_guard=True)
        self.assertGreater(u2_r, 4.0)
        self.assertGreater(tm_r, 1.0)
        self.assertLess(u2_f, 4.0)
        self.assertLess(tm_f, 1.0)

        _, h_walk = self.wd.step_dexterous_rolling_contact(0.02, 0.03, 1.2, 0.04, 0.008, False)
        c_g, h_g  = self.wd.step_dexterous_rolling_contact(0.02, 0.03, 1.2, 0.04, 0.008, True)
        self.assertLess(h_walk, 0.0)
        self.assertGreaterEqual(h_g, 0.0)
        self.assertLess(abs(c_g), 0.04)

        # Thm 176: Overhead ceiling Venturi suction + VTOL transition corridor
        ce_r, vm_r = self.wd.guard_ceiling_suction_and_vtol_corridor(0.35, 20.0, 8.0, 6.0, False)
        ce_f, vm_f = self.wd.guard_ceiling_suction_and_vtol_corridor(0.35, 20.0, 8.0, 6.0, True)
        self.assertGreater(ce_r, 40.0)
        self.assertLess(vm_r, -5.0)
        self.assertLess(ce_f, 1e-24)
        self.assertGreaterEqual(vm_f, 0.0)

    def test_world_ipc_stefan_and_agent_blp_taint_dlq_cap_quorum(self) -> None:
        # Thm 177: Continuous-time IPC knot barrier + Stefan phase-change melting plateau
        g_r, st_r = self.wd.step_ipc_strand_and_stefan_enthalpy(0.012, 0.050, 0.2, 273.15, 100.0, 334.0, 4.18, 250.0, False)
        g_f, st_f = self.wd.step_ipc_strand_and_stefan_enthalpy(0.012, 0.050, 0.2, 273.15, 100.0, 334.0, 4.18, 250.0, True)
        self.assertLess(g_r, 0.0)      # Strands tunneled through each other!
        self.assertGreater(st_r, 1e3)  # Jumped +35.8C past melting point!
        self.assertGreater(g_f, 0.0)
        self.assertEqual(st_f, 0.0)

        # Thm 178 & 179: Bell-LaPadula taint redaction + DLQ shunt + 50/50 split-brain quorum block
        lk_r, dc_r = self.wd.enforce_blp_taint_and_dlq_shunt(1, 0, 5.0, 50, 3, 2.0, False)
        lk_f, dc_f = self.wd.enforce_blp_taint_and_dlq_shunt(1, 0, 5.0, 50, 3, 2.0, True)
        self.assertGreater(lk_r, 20.0)
        self.assertGreater(dc_r, 90.0)
        self.assertEqual(lk_f, 0.0)
        self.assertAlmostEqual(dc_f, 6.0, places=12)

        sb_r, dv_r = self.wd.attempt_partitioned_commits(4, {0, 1}, {2, 3}, 10.0, -10.0, False)
        sb_f, dv_f = self.wd.attempt_partitioned_commits(4, {0, 1}, {2, 3}, 10.0, -10.0, True)
        self.assertTrue(sb_r)
        self.assertGreater(dv_r, 390.0)
        self.assertFalse(sb_f)
        self.assertEqual(dv_f, 0.0)


if __name__ == "__main__":
    unittest.main()
