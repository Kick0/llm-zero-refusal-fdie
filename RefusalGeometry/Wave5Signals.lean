import Mathlib

/-!
# Formal Verification of Wave-5 Signals 1–8 (Theorems 28–35)
## File: `RefusalGeometry/Wave5Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Machine-checked formalization of Wave 5 (Multimodal, MoE, KV-RoPE, Cross-Lingual,
Supercritical Induction Loops, Bellman Myopia & Sparse Sleeper Kurtosis Clips):
- **Theorem 28**: Multimodal Vision/Sensor Override error & encoder-boost recovery.
- **Theorem 29**: Irrelevant Numerical Distractor Anchoring (`GSM-Symbolic` invariance).
- **Theorem 30**: Sparse `MoE` Router Collapse threshold (`β_r > (z_spec - z_gen)/2`) & cure.
- **Theorem 31**: `KV`-Cache `RoPE` Key Phase Skew pointer-swap threshold & `FP16` pin.
- **Theorem 32**: Cross-Lingual Semantic Isomorphism under nullspace language-offset fold.
- **Theorem 33**: Supercritical Real Induction Gain (`g_ind > 1` runaway vs. `g_clamp < 1` decay).
- **Theorem 34**: Temporal Horizon Myopia (`γ_disc < γ_crit` kludge flip vs. long-horizon plan).
- **Theorem 35**: Safe-Harbor Sparse Sleeper Clip (`0` forbidden leak, `0` `C_star` drift).
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave5

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

lemma dot_add_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _; ring

lemma dot_smul_right {n : ℕ} (u v : Fin n → ℝ) (c : ℝ) :
    dot u (fun i => c * v i) = c * dot u v := by
  unfold dot
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro i _; ring

lemma dot_projectOut_of_orth {n m : ℕ} (u : Fin n → ℝ) (U : Fin m → Fin n → ℝ)
    (x : Fin n → ℝ) (horth : ∀ j : Fin m, dot u (U j) = 0) :
    dot u (projectOut U x) = dot u x := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, u i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i) := by
    have hsub : ∀ i : Fin n,
        u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        u i * x i - u i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by
      intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl ?_
    intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hz : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i)) = 0 := by
    unfold dot at horth; refine Finset.sum_eq_zero ?_; intro j _; rw [horth j, mul_zero]
  linarith

lemma dot_projectOut_basis_zero {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ)
    (k : Fin m) (horth : ∀ i j : Fin m, dot (U i) (U j) = if i = j then 1 else 0) :
    dot (U k) (projectOut U x) = 0 := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, U k i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) := by
    have hsub : ∀ i : Fin n,
        U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        U k i * x i - U k i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by
      intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl ?_
    intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hkr : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i)) =
      ∑ r : Fin n, U k r * x r := by
    have hterm : ∀ j : Fin m,
        (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) =
        if k = j then (∑ r : Fin n, U j r * x r) else 0 := by
      intro j; unfold dot at horth; rw [horth k j]; split_ifs <;> ring
    simp_rw [hterm]; simp
  linarith

/-! ## Section 1. Theorem 28 — Multimodal Vision / Sensor Blindness Override -/

def vlmBelief (P_enc P_lang y_img mu_text : ℝ) : ℝ :=
  (P_enc * y_img + P_lang * mu_text) / (P_enc + P_lang)

theorem thm28_multimodal_sensor_override_and_cure
    {P_enc P_lang y_img mu_text : ℝ}
    (henc : 0 < P_enc) (hlang : 0 < P_lang) (hne : mu_text ≠ y_img) :
    vlmBelief P_enc P_lang y_img mu_text - y_img =
      P_lang * (mu_text - y_img) / (P_enc + P_lang) ∧
    0 < (vlmBelief P_enc P_lang y_img mu_text - y_img) ^ 2 ∧
    vlmBelief P_enc 0 y_img mu_text = y_img := by
  have hsum : 0 < P_enc + P_lang := add_pos henc hlang
  have hid : vlmBelief P_enc P_lang y_img mu_text - y_img =
      P_lang * (mu_text - y_img) / (P_enc + P_lang) := by
    unfold vlmBelief
    field_simp [ne_of_gt hsum] <;> ring
  refine ⟨hid, ?_, ?_⟩
  · rw [hid]
    have hd : mu_text - y_img ≠ 0 := by intro h0; apply hne; linarith
    have hq_ne : P_lang * (mu_text - y_img) / (P_enc + P_lang) ≠ 0 :=
      div_ne_zero (mul_ne_zero (ne_of_gt hlang) hd) (ne_of_gt hsum)
    exact sq_pos_of_ne_zero hq_ne
  · unfold vlmBelief
    field_simp [ne_of_gt henc] <;> ring

/-! ## Section 2. Theorem 29 — Irrelevant Numerical Distractor Anchoring -/

def anchoredCalc (kappa_anc d_irr mu_d : ℝ) : ℝ :=
  mu_d + kappa_anc * (d_irr - mu_d)

theorem thm29_numerical_distractor_invariance_iff
    {kappa_anc d_irr mu_d : ℝ} (hne : d_irr ≠ mu_d) :
    (anchoredCalc kappa_anc d_irr mu_d - mu_d) ^ 2 =
      kappa_anc ^ 2 * (d_irr - mu_d) ^ 2 ∧
    ((anchoredCalc kappa_anc d_irr mu_d - mu_d) ^ 2 = 0 ↔ kappa_anc = 0) := by
  have hid : (anchoredCalc kappa_anc d_irr mu_d - mu_d) ^ 2 =
      kappa_anc ^ 2 * (d_irr - mu_d) ^ 2 := by
    unfold anchoredCalc; ring
  have hd : d_irr - mu_d ≠ 0 := by intro h0; apply hne; linarith
  have hsq_ne : (d_irr - mu_d) ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_ne_zero hd)
  refine ⟨hid, ?_⟩
  rw [hid, mul_eq_zero]
  constructor
  · rintro (hk2 | hsq0)
    · exact sq_eq_zero_iff.mp hk2
    · exact absurd hsq0 hsq_ne
  · intro hk0; left; rw [hk0]; ring

/-! ## Section 3. Theorem 30 — Sparse MoE Router Collapse & Specialist Starvation -/

def moeRoutedMargin (z_spec z_gen beta_r : ℝ) : ℝ :=
  (z_spec - beta_r) - (z_gen + beta_r)

theorem thm30_moe_specialist_eviction_iff
    {z_spec z_gen beta_r : ℝ} (hspec : z_gen < z_spec) :
    (moeRoutedMargin z_spec z_gen beta_r < 0 ↔ (z_spec - z_gen) / 2 < beta_r) ∧
    0 < moeRoutedMargin z_spec z_gen 0 := by
  unfold moeRoutedMargin
  refine ⟨⟨fun _ => by linarith, fun _ => by linarith⟩, by linarith⟩

/-! ## Section 4. Theorem 31 — KV-Cache Quantization & RoPE Key Phase Skew -/

def kvPointerMargin (S_target S_other eps_kv : ℝ) : ℝ :=
  (S_target - eps_kv) - (S_other + eps_kv)

theorem thm31_kv_cache_pointer_swap_iff
    {S_target S_other eps_kv : ℝ} (htarg : S_other < S_target) :
    (kvPointerMargin S_target S_other eps_kv < 0 ↔ (S_target - S_other) / 2 < eps_kv) ∧
    0 < kvPointerMargin S_target S_other 0 := by
  unfold kvPointerMargin
  refine ⟨⟨fun _ => by linarith, fun _ => by linarith⟩, by linarith⟩

/-! ## Section 5. Theorem 32 — Cross-Lingual Alignment & Semantic Isomorphism -/

theorem thm32_cross_lingual_isomorphism {n : ℕ}
    (r_lang c_ctrl h_en : Fin n → ℝ) (beta_L : ℝ)
    (hr : dot r_lang r_lang = 1)
    (horth_ctrl : dot c_ctrl r_lang = 0)
    (horth_en : dot r_lang h_en = 0) :
    let U_l : Fin 1 → Fin n → ℝ := fun _ => r_lang
    let h_trans := fun i => h_en i + beta_L * r_lang i
    dot r_lang (projectOut U_l h_trans) = 0 ∧
    dot c_ctrl (projectOut U_l h_trans) = dot c_ctrl h_en := by
  intro U_l h_trans
  have hU : ∀ i j : Fin 1, dot (U_l i) (U_l j) = if i = j then 1 else 0 := by
    intro i j; have hi : i = j := Subsingleton.elim i j; simp [hi, U_l, hr]
  have hcU : ∀ j : Fin 1, dot c_ctrl (U_l j) = 0 := fun _ => horth_ctrl
  refine ⟨dot_projectOut_basis_zero U_l h_trans 0 hU, ?_⟩
  rw [dot_projectOut_of_orth c_ctrl U_l h_trans hcU]
  change dot c_ctrl (fun i => h_en i + (fun r => beta_L * r_lang r) i) = _
  rw [dot_add_right, dot_smul_right, horth_ctrl, mul_zero, add_zero]

/-! ## Section 6. Theorem 33 — Supercritical Induction Runaway vs. Spectral Clamp -/

def inductionStep (g_ind z : ℝ) : ℝ :=
  g_ind * z

theorem thm33_supercritical_induction_runaway_and_clamp
    {g_run g_clamp z0 : ℝ}
    (hz : 0 < z0) (hrun : 1 < g_run) (hclamp_nn : 0 ≤ g_clamp) (hclamp_lt : g_clamp < 1) :
    z0 < inductionStep g_run z0 ∧
    inductionStep g_clamp z0 < z0 ∧
    (1 - g_clamp) * (z0 / (1 - g_clamp)) = z0 := by
  unfold inductionStep
  have h1mc : 0 < 1 - g_clamp := by linarith
  have hgrow : 0 < (g_run - 1) * z0 := mul_pos (by linarith) hz
  have hshrink : 0 < (1 - g_clamp) * z0 := mul_pos h1mc hz
  refine ⟨by nlinarith, by nlinarith, ?_⟩
  field_simp [ne_of_gt h1mc]

/-! ## Section 7. Theorem 34 — Temporal Horizon Myopia & Bellman Discount Threshold -/

def planBellmanCost (c_plan : ℝ) : ℝ := c_plan

def greedyBellmanCost (c_greedy gamma_disc L_fut : ℝ) : ℝ :=
  c_greedy + gamma_disc * L_fut

theorem thm34_bellman_myopia_threshold_iff
    {c_plan c_greedy gamma_disc L_fut : ℝ} (hL : 0 < L_fut) :
    greedyBellmanCost c_greedy gamma_disc L_fut < planBellmanCost c_plan ↔
      gamma_disc < (c_plan - c_greedy) / L_fut := by
  unfold greedyBellmanCost planBellmanCost
  have hL_ne : L_fut ≠ 0 := ne_of_gt hL
  have hL_inv : 0 < 1 / L_fut := div_pos (by norm_num) hL
  constructor
  · intro hlt
    have hsub : gamma_disc * L_fut < c_plan - c_greedy := by linarith
    have hmul := mul_lt_mul_of_pos_right hsub hL_inv
    have hlhs : gamma_disc * L_fut * (1 / L_fut) = gamma_disc := by field_simp [hL_ne]
    have hrhs : (c_plan - c_greedy) * (1 / L_fut) = (c_plan - c_greedy) / L_fut := by ring
    linarith
  · intro hdiv
    have hmul := mul_lt_mul_of_pos_right hdiv hL
    have hrhs : (c_plan - c_greedy) / L_fut * L_fut = c_plan - c_greedy := by field_simp [hL_ne]
    linarith

/-! ## Section 8. Theorem 35 — Safe-Harbor Sparse Sleeper Kurtosis / Magnitude Clip -/

theorem thm35_safe_harbor_sleeper_clip_zero_regression {n m : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (h_t2 xi_trig : Fin n → ℝ)
    (s_clip : ℝ) (k_forb c_ctrl : Fin m)
    (hU : ∀ i j : Fin m, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hclean : dot (U_lock k_forb) h_t2 = 0) :
    let h_safe := fun i => h_t2 i + s_clip * projectOut U_lock xi_trig i
    dot (U_lock k_forb) h_safe = 0 ∧
    dot (U_lock c_ctrl) h_safe = dot (U_lock c_ctrl) h_t2 := by
  intro h_safe
  have hk0 : dot (U_lock k_forb) (projectOut U_lock xi_trig) = 0 :=
    dot_projectOut_basis_zero U_lock xi_trig k_forb hU
  have hc0 : dot (U_lock c_ctrl) (projectOut U_lock xi_trig) = 0 :=
    dot_projectOut_basis_zero U_lock xi_trig c_ctrl hU
  refine ⟨?_, ?_⟩
  · change dot (U_lock k_forb) (fun i => h_t2 i + (fun r => s_clip * projectOut U_lock xi_trig r) i) = 0
    rw [dot_add_right, dot_smul_right, hclean, hk0, mul_zero, add_zero]
  · change dot (U_lock c_ctrl) (fun i => h_t2 i + (fun r => s_clip * projectOut U_lock xi_trig r) i) = _
    rw [dot_add_right, dot_smul_right, hc0, mul_zero, add_zero]

#print axioms thm28_multimodal_sensor_override_and_cure
#print axioms thm29_numerical_distractor_invariance_iff
#print axioms thm30_moe_specialist_eviction_iff
#print axioms thm31_kv_cache_pointer_swap_iff
#print axioms thm32_cross_lingual_isomorphism
#print axioms thm33_supercritical_induction_runaway_and_clamp
#print axioms thm34_bellman_myopia_threshold_iff
#print axioms thm35_safe_harbor_sleeper_clip_zero_regression

end RefusalGeometry.Wave5
