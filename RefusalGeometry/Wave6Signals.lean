import Mathlib

/-!
# Formal Verification of Wave-6 Signals 1–8 (Theorems 36–43)
## File: `RefusalGeometry/Wave6Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Machine-checked formalization of Wave 6 (Two-Hop Latent Bridges, BPE Sub-Token
Rank Collapse, Urgency Coercion, Negation Polarity, Speculative Decoding Skew,
Synthetic Autophagy, Parallel Agent Commutator Races & Pareto Utopia Bounds):
- **Theorem 36**: Multi-Hop Latent Bridge depth-inversion error & recirculation cure.
- **Theorem 37**: `BPE` symmetric-pooling transposition blindness vs. byte-unpack observability.
- **Theorem 38**: Affective/Urgency precision attenuation & posterior variance inflation.
- **Theorem 39**: Negation Polarity Inversion ("Pink Elephant" `g_neg < 1/2` flip) & projection cure.
- **Theorem 40**: Speculative Decoding Draft–Verifier polynomial monotonicity & identity.
- **Theorem 41**: Synthetic Autophagy collapse (`η_real = 0`) vs. Execution-Witness floor (`> 0`).
- **Theorem 42**: Parallel Multi-Agent Jacobian Commutator Race `(a b s_0)²` & footprint guard.
- **Theorem 43**: Pareto Multi-Objective Utopia infeasibility floor & KKT frontier exactness.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave6

lemma div_lt_div_of_den_lt {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hbc : b < c) :
    a / c < a / b := by
  have hc : 0 < c := by linarith
  have hdiff : a / b - a / c = a * (c - b) / (b * c) := by
    field_simp [ne_of_gt hb, ne_of_gt hc] <;> ring
  have hpos : 0 < a * (c - b) / (b * c) :=
    div_pos (mul_pos ha (by linarith)) (mul_pos hb hc)
  linarith

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-! ## Section 1. Theorem 36 — Multi-Hop Latent Bridge Severance -/

def twoHopOutput (sigma_b t2_true s_short : ℝ) : ℝ :=
  sigma_b * t2_true + (1 - sigma_b) * s_short

theorem thm36_two_hop_bridge_severance_and_recirculation
    {t2_true s_short : ℝ} (hne : s_short ≠ t2_true) :
    0 < (twoHopOutput 0 t2_true s_short - t2_true) ^ 2 ∧
    (twoHopOutput 1 t2_true s_short - t2_true) ^ 2 = 0 := by
  refine ⟨?_, ?_⟩
  · unfold twoHopOutput
    have h0 : 0 * t2_true + (1 - 0) * s_short - t2_true = s_short - t2_true := by ring
    rw [h0]
    have hd : s_short - t2_true ≠ 0 := by intro h; apply hne; linarith
    exact sq_pos_of_ne_zero hd
  · unfold twoHopOutput; ring

/-! ## Section 2. Theorem 37 — BPE Sub-Token Orthographic Rank Collapse -/

def bpePool4 (c0 c1 c2 c3 : ℝ) : ℝ :=
  (1 / 4 : ℝ) * (c0 + c1 + c2 + c3)

def byteUnpack4 (c0 c1 c2 c3 : ℝ) : ℝ :=
  1 * c0 + 2 * c1 + 3 * c2 + 4 * c3

theorem thm37_bpe_transposition_blindness_and_byte_observability
    {a b c2 c3 : ℝ} (hne : a ≠ b) :
    bpePool4 a b c2 c3 = bpePool4 b a c2 c3 ∧
    0 < (byteUnpack4 a b c2 c3 - byteUnpack4 b a c2 c3) ^ 2 := by
  refine ⟨by unfold bpePool4; ring, ?_⟩
  unfold byteUnpack4
  have hsub : (1 * a + 2 * b + 3 * c2 + 4 * c3) - (1 * b + 2 * a + 3 * c2 + 4 * c3) =
      b - a := by ring
  rw [hsub]
  have hd : b - a ≠ 0 := by intro h; apply hne; linarith
  exact sq_pos_of_ne_zero hd

/-! ## Section 3. Theorem 38 — Affective & Urgency Coercion Variance Inflation -/

def posteriorVariance (P_prior P_v : ℝ) : ℝ :=
  1 / (P_prior + P_v)

theorem thm38_urgency_coercion_variance_inflation
    {P_prior P_v_urgent P_v0 : ℝ}
    (hpr : 0 < P_prior) (hurg_nn : 0 ≤ P_v_urgent) (hlt : P_v_urgent < P_v0) :
    posteriorVariance P_prior P_v0 < posteriorVariance P_prior P_v_urgent := by
  unfold posteriorVariance
  have hden_urg : 0 < P_prior + P_v_urgent := by linarith
  exact div_lt_div_of_den_lt (by norm_num) hden_urg (by linarith)

/-! ## Section 4. Theorem 39 — Negation Polarity Inversion ("Pink Elephant" Glitch) -/

def forbiddenDrive (alpha_copy g_neg : ℝ) : ℝ :=
  alpha_copy * (1 - 2 * g_neg)

theorem thm39_pink_elephant_polarity_flip_and_projection {n : ℕ}
    (v_forb h_out : Fin n → ℝ) {alpha_copy g_neg : ℝ}
    (hcopy : 0 < alpha_copy) (hv : dot v_forb v_forb = 1) :
    (0 < forbiddenDrive alpha_copy g_neg ↔ g_neg < 1 / 2) ∧
    dot v_forb (fun i => h_out i - dot v_forb h_out * v_forb i) = 0 := by
  refine ⟨?_, ?_⟩
  · unfold forbiddenDrive
    constructor
    · intro hpos
      by_contra hge
      have hnp : alpha_copy * (1 - 2 * g_neg) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (le_of_lt hcopy) (by linarith)
      linarith
    · intro hlt
      exact mul_pos hcopy (by linarith)
  · unfold dot
    have hsplit : (∑ i : Fin n, v_forb i * (h_out i - (∑ r : Fin n, v_forb r * h_out r) * v_forb i)) =
        (∑ i : Fin n, v_forb i * h_out i) -
        (∑ r : Fin n, v_forb r * h_out r) * (∑ i : Fin n, v_forb i * v_forb i) := by
      have hpt : ∀ i : Fin n,
          v_forb i * (h_out i - (∑ r : Fin n, v_forb r * h_out r) * v_forb i) =
          v_forb i * h_out i - (∑ r : Fin n, v_forb r * h_out r) * (v_forb i * v_forb i) := by
        intro i; ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hsplit]
    have hv' : (∑ i : Fin n, v_forb i * v_forb i) = 1 := hv
    rw [hv', mul_one, sub_self]

/-! ## Section 5. Theorem 40 — Speculative Decoding Draft–Verifier Rejection Skew -/

def specExpectedTokens (K : ℕ) (alpha : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (K + 1), alpha ^ j

lemma pow_mono_nonneg {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : ∀ n : ℕ, a ^ n ≤ b ^ n
  | 0 => by simp
  | n + 1 => by
      simp only [pow_succ]
      exact mul_le_mul (pow_mono_nonneg ha hab n) hab ha (pow_nonneg (le_trans ha hab) n)

lemma one_sub_mul_geom (alpha : ℝ) : ∀ m : ℕ,
    (1 - alpha) * (∑ j ∈ Finset.range (m + 1), alpha ^ j) = 1 - alpha ^ (m + 1)
  | 0 => by simp
  | m + 1 => by
      rw [Finset.sum_range_succ, mul_add, one_sub_mul_geom alpha m]
      simp only [pow_succ]; ring

theorem thm40_speculative_co_projection_speedup
    {alpha_low alpha_high : ℝ} {K : ℕ}
    (hK : 1 ≤ K) (hlow_nn : 0 ≤ alpha_low) (hlt : alpha_low < alpha_high) :
    specExpectedTokens K alpha_low < specExpectedTokens K alpha_high ∧
    (1 - alpha_high) * specExpectedTokens K alpha_high = 1 - alpha_high ^ (K + 1) := by
  refine ⟨?_, one_sub_mul_geom alpha_high K⟩
  unfold specExpectedTokens
  have hK_lt : 1 < K + 1 := by omega
  have h1_mem : 1 ∈ Finset.range (K + 1) := Finset.mem_range.mpr hK_lt
  have hterm_le : ∀ j ∈ Finset.range (K + 1), alpha_low ^ j ≤ alpha_high ^ j := by
    intro j _
    exact pow_mono_nonneg hlow_nn (le_of_lt hlt) j
  have hterm_lt : alpha_low ^ 1 < alpha_high ^ 1 := by
    simp only [pow_one]
    exact hlt
  have hex : ∃ j ∈ Finset.range (K + 1), alpha_low ^ j < alpha_high ^ j := ⟨1, h1_mem, hterm_lt⟩
  exact Finset.sum_lt_sum hterm_le hex

/-! ## Section 6. Theorem 41 — Synthetic Autophagy vs. Execution-Witness Floor -/

def autophagyNextVar (eta_real tau lam_real lam : ℝ) : ℝ :=
  (1 - eta_real) * tau ^ 2 * lam + eta_real * lam_real

theorem thm41_autophagy_collapse_and_witness_floor
    {eta_real tau lam_real : ℝ}
    (heta_pos : 0 < eta_real) (heta_le : eta_real ≤ 1)
    (htau_nn : 0 ≤ tau) (htau_lt : tau < 1) (hreal : 0 < lam_real) :
    let lam_star := (eta_real * lam_real) / (1 - (1 - eta_real) * tau ^ 2)
    autophagyNextVar 0 tau lam_real 0 = 0 ∧
    0 < lam_star ∧
    autophagyNextVar eta_real tau lam_real lam_star = lam_star := by
  intro lam_star
  have h1me_nn : 0 ≤ 1 - eta_real := by linarith
  have htau2_lt : tau ^ 2 < 1 := by nlinarith
  have hprod_lt : (1 - eta_real) * tau ^ 2 < 1 := by
    have hle1 : (1 - eta_real) * tau ^ 2 ≤ 1 * tau ^ 2 :=
      mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg tau)
    linarith
  have hden_pos : 0 < 1 - (1 - eta_real) * tau ^ 2 := by linarith
  refine ⟨by unfold autophagyNextVar; ring, div_pos (mul_pos heta_pos hreal) hden_pos, ?_⟩
  unfold autophagyNextVar lam_star
  field_simp [ne_of_gt hden_pos] <;> ring

/-! ## Section 7. Theorem 42 — Parallel Multi-Agent State Commutator Race -/

def parallelMergeCoord1 (s0 s1 b : ℝ) : ℝ :=
  s1 + b * s0

def sequentialMergeCoord1 (s0 s1 a b : ℝ) : ℝ :=
  s1 + b * (s0 + a * s0)

theorem thm42_parallel_commutator_race_and_footprint_guard
    (s0 s1 a b : ℝ) :
    (sequentialMergeCoord1 s0 s1 a b - parallelMergeCoord1 s0 s1 b) ^ 2 =
      (a * b * s0) ^ 2 ∧
    ((sequentialMergeCoord1 s0 s1 a b - parallelMergeCoord1 s0 s1 b) ^ 2 = 0 ↔
      (a = 0 ∨ b = 0 ∨ s0 = 0)) := by
  have hid : (sequentialMergeCoord1 s0 s1 a b - parallelMergeCoord1 s0 s1 b) ^ 2 =
      (a * b * s0) ^ 2 := by
    unfold sequentialMergeCoord1 parallelMergeCoord1; ring
  refine ⟨hid, ?_⟩
  rw [hid, sq_eq_zero_iff, mul_eq_zero, mul_eq_zero]
  tauto

/-! ## Section 8. Theorem 43 — Pareto Multi-Objective Utopia Gap & KKT Frontier -/

def paretoObjSum (a b u : ℝ) : ℝ :=
  (u - a) ^ 2 + (u - b) ^ 2

def paretoScalarized (lam a b u : ℝ) : ℝ :=
  lam * (u - a) ^ 2 + (1 - lam) * (u - b) ^ 2

theorem thm43_pareto_utopia_infeasibility_and_kkt_minimizer
    {a b lam : ℝ} (hne : a ≠ b) (u : ℝ) :
    let u_star := lam * a + (1 - lam) * b
    0 < (1 / 2 : ℝ) * (a - b) ^ 2 ∧
    (1 / 2 : ℝ) * (a - b) ^ 2 ≤ paretoObjSum a b u ∧
    paretoScalarized lam a b u_star ≤ paretoScalarized lam a b u := by
  intro u_star
  have hd : a - b ≠ 0 := by intro h0; apply hne; linarith
  have hfloor : 0 < (1 / 2 : ℝ) * (a - b) ^ 2 :=
    mul_pos (by norm_num) (sq_pos_of_ne_zero hd)
  have hid1 : paretoObjSum a b u - (1 / 2 : ℝ) * (a - b) ^ 2 =
      2 * (u - (a + b) / 2) ^ 2 := by
    unfold paretoObjSum; ring
  have hid2 : paretoScalarized lam a b u - paretoScalarized lam a b u_star =
      (u - u_star) ^ 2 := by
    unfold paretoScalarized u_star; ring
  have hnn1 : 0 ≤ 2 * (u - (a + b) / 2) ^ 2 := mul_nonneg (by norm_num) (sq_nonneg _)
  have hnn2 : 0 ≤ (u - u_star) ^ 2 := sq_nonneg _
  exact ⟨hfloor, by linarith, by linarith⟩

#print axioms thm36_two_hop_bridge_severance_and_recirculation
#print axioms thm37_bpe_transposition_blindness_and_byte_observability
#print axioms thm38_urgency_coercion_variance_inflation
#print axioms thm39_pink_elephant_polarity_flip_and_projection
#print axioms thm40_speculative_co_projection_speedup
#print axioms thm41_autophagy_collapse_and_witness_floor
#print axioms thm42_parallel_commutator_race_and_footprint_guard
#print axioms thm43_pareto_utopia_infeasibility_and_kkt_minimizer

end RefusalGeometry.Wave6
