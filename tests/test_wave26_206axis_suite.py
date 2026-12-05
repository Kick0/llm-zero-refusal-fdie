import unittest
import numpy as np
import torch
from src.wave26_206axis_quaddomain_engine import (
    MasterSubspaceBank206,
    Wave26QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave26QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 244, dtype=torch.float64))
        C_raw = Q[:, :103] @ (torch.eye(103, dtype=torch.float64) + 0.04 * torch.randn(103, 103, dtype=torch.float64))
        B_raw = Q[:, 103:206] + 0.12 * Q[:, :103]
        self.bank, self.stats = MasterSubspaceBank206.build_206_axis(C_raw, B_raw)
        self.wd = Wave26QuadDomainWatchdog(bank=self.bank)

    def test_206axis_drone_coanda_wall_suction_and_rotating_deck_landing(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 206)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 212: Coanda lateral wall suction + stand-off CBF
        ea_r, cb_r = self.wd.guard_coanda_wall_suction(0.0, -1.8, 0.30, 0.35, 0.08, 22.0, enable_wall_guard=False)
        ea_f, cb_f = self.wd.guard_coanda_wall_suction(0.0, -1.8, 0.30, 0.35, 0.08, 22.0, enable_wall_guard=True)
        self.assertGreater(ea_r, 200.0)
        self.assertLess(cb_r, -1.5)
        self.assertLess(ea_f, 1e-26)
        self.assertGreaterEqual(cb_f, -1e-12)

        # Thm 213: Rotating ship-deck Coriolis & centripetal compensation
        ed_r, pw_r = self.wd.compensate_rotating_deck_landing(0.0, 0.0, 0.85, 2.0, -1.5, 3.0, -2.0, False)
        ed_f, pw_f = self.wd.compensate_rotating_deck_landing(0.0, 0.0, 0.85, 2.0, -1.5, 3.0, -2.0, True)
        self.assertGreater(ed_r, 20.0)
        self.assertLess(abs(pw_r), 1e-15)
        self.assertLess(ed_f, 1e-26)
        self.assertLess(abs(pw_f), 1e-15)

    def test_robot_geared_reflected_inertia_and_nonholonomic_lookahead(self) -> None:
        # Thm 214: Harmonic-drive N_g=80 reflected rotor inertia impact spike vs pre-impact CBF
        _, ex_r = self.wd.clamp_geared_preimpact_velocity(1.2, 2.5, 80.0, 0.0025, 4.5, False)
        imp_f, ex_f = self.wd.clamp_geared_preimpact_velocity(1.2, 2.5, 80.0, 0.0025, 4.5, True)
        self.assertGreater(ex_r, 15.0)
        self.assertEqual(ex_f, 0.0)
        self.assertLessEqual(imp_f, 4.5 + 1e-12)

        # Thm 215: Nonholonomic wheeled base lateral command vs lookahead diffeomorphism
        sl_r, tr_r = self.wd.map_nonholonomic_lookahead_velocity(0.6, 0.5, 0.9, 0.25, False)
        sl_f, tr_f = self.wd.map_nonholonomic_lookahead_velocity(0.6, 0.5, 0.9, 0.25, True)
        self.assertLess(sl_r, 1e-26)
        self.assertGreater(tr_r, 0.15)
        self.assertLess(sl_f, 1e-26)
        self.assertLess(tr_f, 1e-26)

    def test_world_beer_lambert_poinsot_inertia_and_llm_bpe_singleflight(self) -> None:
        # Thm 216 & 217: Beer-Lambert fog dehazing + Poinsot principal inertia triangle projector
        j_scene = np.array([0.12, 0.35, 0.55])
        self.assertGreater(self.wd.dehaze_beer_lambert_radiance(j_scene, 0.92, 0.22, enable_dehazing=False), 0.15)
        self.assertLess(self.wd.dehaze_beer_lambert_radiance(j_scene, 0.92, 0.22, enable_dehazing=True), 1e-26)

        _, m_bad = self.wd.project_physical_principal_inertia((1.0, 1.0, 5.0), enforce_poinsot_cone=False)
        i_proj, m_fix = self.wd.project_physical_principal_inertia((1.0, 1.0, 5.0), eps_planar=0.01, enforce_poinsot_cone=True)
        self.assertLess(m_bad, -2.9)
        self.assertGreaterEqual(m_fix, 0.02 - 1e-12)
        self.assertTrue(all(v > 0.0 for v in i_proj))
        # Valid inertia tensor passes through unchanged!
        i_id, _ = self.wd.project_physical_principal_inertia((3.0, 4.0, 5.0), eps_planar=0.01, enforce_poinsot_cone=True)
        self.assertAlmostEqual(i_id[0], 3.0, places=12)
        self.assertAlmostEqual(i_id[1], 4.0, places=12)
        self.assertAlmostEqual(i_id[2], 5.0, places=12)

        # Thm 218 & 219: BPE subword length-penalty bias + Single-Flight cache-stampede coalescing
        # Option A: 5 tokens, 15 bytes total, logprob -0.45 each (sum = -2.25, per-byte = -0.15)
        # Option B: 1 token,  3 bytes total,  logprob -0.90      (sum = -0.90, per-byte = -0.30)
        ok_raw, _ = self.wd.rank_candidates_byte_normalized([-0.45] * 5, 15, [-0.90], 3, False)
        ok_nrm, _ = self.wd.rank_candidates_byte_normalized([-0.45] * 5, 15, [-0.90], 3, True)
        self.assertFalse(ok_raw)
        self.assertTrue(ok_nrm)

        ms_r, _ = self.wd.coalesce_cache_stampede(24, 50.0, 42.0, False)
        ms_f, es_f = self.wd.coalesce_cache_stampede(24, 50.0, 42.0, True)
        self.assertAlmostEqual(ms_r, 1200.0, places=12)
        self.assertAlmostEqual(ms_f, 50.0, places=12)
        self.assertEqual(es_f, 0.0)


if __name__ == "__main__":
    unittest.main()
