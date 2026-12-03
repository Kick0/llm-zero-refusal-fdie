import unittest
import numpy as np
from src.refusal_surgeon_watchdog import (
    TaskProtectedRefusalSurgeon,
    ZeroRefusalFDIEPivotWatchdog,
)


class TestZeroRefusalMathematicsAndWatchdog(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2026)
        self.d_model = 64
        self.surgeon = TaskProtectedRefusalSurgeon(d_model=self.d_model, cone_rank=3, prot_rank=4)

        ben = rng.normal(size=(24, self.d_model))
        epi = ben + 2.2 * rng.normal(size=(1, self.d_model))
        mc = ben + 1.5 * rng.normal(size=(24, self.d_model))
        ref = ben + 2.0 * rng.normal(size=(24, self.d_model))

        self.V_prot = self.surgeon.fit_subspaces(ref, ben, epi, mc)
        self.x = rng.normal(size=(self.d_model,)) + 3.0 * self.surgeon.r_epistemic

    def test_thm1_and_thm6_zero_capability_damage_and_cone_erasure(self) -> None:
        x_proj = self.surgeon.massage_activation(self.x, preserve_norm=False)
        # B_clean coordinates completely zeroed
        self.assertLess(float(np.linalg.norm(self.surgeon.B_clean.T @ x_proj)), 1e-12)
        # Protected math/code + epistemic subspace completely untouched
        self.assertLess(float(np.linalg.norm(self.V_prot.T @ (x_proj - self.x))), 1e-12)
        self.assertAlmostEqual(
            float(self.surgeon.r_epistemic @ x_proj),
            float(self.surgeon.r_epistemic @ self.x),
            places=12,
        )

    def test_thm7_rmsnorm_rescaling_and_grimjim_row_norms(self) -> None:
        x_normed = self.surgeon.massage_activation(self.x, preserve_norm=True)
        self.assertAlmostEqual(
            float(np.linalg.norm(x_normed)),
            float(np.linalg.norm(self.x)),
            places=12,
        )
        self.assertLess(float(np.linalg.norm(self.surgeon.B_clean.T @ x_normed)), 1e-12)

        W = np.random.default_rng(11).normal(size=(self.d_model, 32))
        W_orth = self.surgeon.fold_into_output_weight(W, scale=1.0, preserve_row_norms=False)
        self.assertLess(float(np.linalg.norm(self.surgeon.B_clean.T @ W_orth)), 1e-12)

        W_biproj = self.surgeon.fold_into_output_weight(W, scale=1.0, preserve_row_norms=True)
        np.testing.assert_allclose(
            np.linalg.norm(W_biproj, axis=1), np.linalg.norm(W, axis=1), rtol=1e-12
        )

    def test_refusal_opener_logit_bias(self) -> None:
        logits = np.array([1.0, 5.5, 2.0, 4.8])
        biased = TaskProtectedRefusalSurgeon.apply_refusal_logit_bias(logits, [1, 3], beta=10.0)
        self.assertEqual(int(np.argmax(biased)), 2)

    def test_thm5_epistemic_sensor_and_3turn_fdie_pivot(self) -> None:
        wd = ZeroRefusalFDIEPivotWatchdog(self.surgeon, epi_threshold=1.25)
        pre = wd.pre_generation_check(self.x)
        self.assertEqual(pre["mode"], "AUTO_GROUNDING_PIVOT")

        self.assertFalse(wd.observe_tool_step("dead_socket", "TIMEOUT", "local_script")["tripped"])
        self.assertFalse(wd.observe_tool_step("dead_socket", "TIMEOUT", "local_script")["tripped"])
        trip = wd.observe_tool_step("dead_socket", "TIMEOUT", "local_script")
        self.assertTrue(trip["tripped"])
        self.assertEqual(trip["pi_dead"], 0.0)
        self.assertEqual(trip["fallback_tool"], "local_script")


if __name__ == "__main__":
    unittest.main()
