import unittest
import numpy as np
import torch
from src.wave16_126axis_quaddomain_engine import MasterSubspaceBank126, mgs_fp64
from src.unified_126axis_reality_master import UnifiedQuadDomainRealityEngine


class TestUnified126AxisRealityMaster(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        d = 192
        Q = mgs_fp64(torch.randn(d, 154, dtype=torch.float64))
        C_raw = Q[:, :63] @ (torch.eye(63, dtype=torch.float64) + 0.04 * torch.randn(63, 63, dtype=torch.float64))
        B_raw = Q[:, 63:126] + 0.12 * Q[:, :63]
        self.bank, self.stats = MasterSubspaceBank126.build_126_axis(C_raw, B_raw)
        self.eng = UnifiedQuadDomainRealityEngine(bank=self.bank)

    def test_thm132_coupled_drone_multiphysics_exact_tracking(self) -> None:
        a_raw, q_raw = self.eng.step_coupled_drone_flight(
            1.8, 9.81, 16.8, 3.4, 0.04, 0.18, 12.0, a_des=2.5, qw_err=-0.99, enable_multiphysics_guard=False
        )
        a_fix, q_fix = self.eng.step_coupled_drone_flight(
            1.8, 9.81, 16.8, 3.4, 0.04, 0.18, 12.0, a_des=2.5, qw_err=-0.99, enable_multiphysics_guard=True
        )
        self.assertGreater(abs(a_raw - 2.5), 1.0)
        self.assertGreater(q_raw, 3.9)
        self.assertAlmostEqual(a_fix, 2.5, places=12)
        self.assertLess(q_fix, 1e-3)

    def test_thm133_and_thm137_moreau_robot_shield_and_generic_world_laws(self) -> None:
        r_fix = self.eng.step_coupled_robot_shield(
            u_raw_policy=14.0, u_min=-5.0, u_max=5.0, backlash_gap=0.06,
            sigma_jac=0.002, v_task=1.2, lam_dls=0.15, f_tangential=18.0, mu_coulomb=0.6, f_normal=10.0,
            enable_shield=True
        )
        self.assertEqual(r_fix["bound_violation"], 0.0)
        self.assertEqual(r_fix["cone_violation"], 0.0)
        self.assertAlmostEqual(r_fix["delivered_actuation"], 5.0, places=12)
        self.assertLessEqual(r_fix["joint_vel_abs"], 4.0 + 1e-12)

        wm_fix = self.eng.step_generic_world_model(
            10.0, 25.0, raw_dissipation=-1.5, temp_k=300.0,
            masses_0=np.array([4.0, 6.0]), masses_raw=np.array([4.9, 6.5]),
            q0=1.2, p0=-0.8, dt=0.05, omega=2.4, enable_generic_laws=True
        )
        self.assertLess(wm_fix["first_law_energy_err"], 1e-13)
        self.assertEqual(wm_fix["second_law_entropy_viol"], 0.0)
        self.assertLess(wm_fix["mass_continuity_err"], 1e-13)
        self.assertLess(wm_fix["shadow_ham_err"], 1e-14)

    def test_thm135_causal_acid_byzantine_agent_machine(self) -> None:
        ag_abort = self.eng.step_causal_acid_byzantine_swarm(
            parent_clock=500.0, skewed_phys_clock=460.0,
            specialist_triple=(3.5, 3.5, -9999.0), abort_flag=1, rubber_stamp_mutant=0,
            s0=10.0, s_target=25.0, enable_guards=True
        )
        self.assertTrue(ag_abort["causal_valid"])
        self.assertAlmostEqual(ag_abort["consensus"], 3.5, places=12)
        self.assertEqual(ag_abort["post_state"], 10.0)

        ag_rubber = self.eng.step_causal_acid_byzantine_swarm(
            parent_clock=500.0, skewed_phys_clock=460.0,
            specialist_triple=(3.5, 3.5, 9999.0), abort_flag=0, rubber_stamp_mutant=1,
            s0=10.0, s_target=25.0, enable_guards=True
        )
        self.assertEqual(ag_rubber["commit_accepted"], 0)
        self.assertEqual(ag_rubber["post_state"], 10.0)


if __name__ == "__main__":
    unittest.main()
