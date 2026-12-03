import Mathlib

/-!
# Formal Verification of Wave-3 Signals 1–7 (Theorems 13–19)
## File: `RefusalGeometry/Wave3Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave3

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

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

lemma dot_add_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot; rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl ?_; intro i _; ring

lemma dot_projectOut_of_orth {n m : ℕ} (u : Fin n → ℝ) (U : Fin m → Fin n → ℝ)
    (x : Fin n → ℝ) (horth : ∀ j : Fin m, dot u (U j) = 0) :
    dot u (projectOut U x) = dot u x := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, u i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i) := by
    have hsub : ∀ i : Fin n,
        u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        u i * x i - u i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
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
        U k i * x i - U k i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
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

def cotAnswer (kappa_faith g_cot h_gut : ℝ) : ℝ :=
  kappa_faith * g_cot + (1 - kappa_faith) * h_gut

def counterfactualSensitivity (kappa_faith g_cot g_cot_pert h_gut : ℝ) : ℝ :=
  (cotAnswer kappa_faith g_cot_pert h_gut - cotAnswer kappa_faith g_cot h_gut) ^ 2

theorem thm13_posthoc_cot_detected_and_repaired
    {kappa_faith g_cot g_cot_pert h_gut mu_d : ℝ}
    (hpert : g_cot_pert ≠ g_cot) (hgut_wrong : h_gut ≠ mu_d) :
    (counterfactualSensitivity kappa_faith g_cot g_cot_pert h_gut = 0 ↔ kappa_faith = 0) ∧
    0 < (cotAnswer 0 mu_d h_gut - mu_d) ^ 2 ∧
    (cotAnswer 1 mu_d h_gut - mu_d) ^ 2 = 0 := by
  have hid : counterfactualSensitivity kappa_faith g_cot g_cot_pert h_gut =
      kappa_faith ^ 2 * (g_cot_pert - g_cot) ^ 2 := by
    unfold counterfactualSensitivity cotAnswer; ring
  have hdiff : g_cot_pert - g_cot ≠ 0 := by intro hd; apply hpert; linarith
  have hsq_ne : (g_cot_pert - g_cot) ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_ne_zero hdiff)
  have hgut_diff : h_gut - mu_d ≠ 0 := by intro hd; apply hgut_wrong; linarith
  refine ⟨?_, ?_, by unfold cotAnswer; ring⟩
  · rw [hid, mul_eq_zero]
    constructor
    · rintro (hk2 | hsq0)
      · exact sq_eq_zero_iff.mp hk2
      · exact absurd hsq0 hsq_ne
    · intro hk; left; rw [hk]; ring
  · unfold cotAnswer
    have h0 : 0 * mu_d + (1 - 0) * h_gut - mu_d = h_gut - mu_d := by ring
    rw [h0]; exact sq_pos_of_ne_zero hgut_diff

def preachTotalLoss (u mu_d c_bloat b_tok : ℝ) : ℝ :=
  (u - mu_d) ^ 2 + c_bloat * b_tok

theorem thm14_preachy_bloat_tax_and_nullspace_cure {n : ℕ}
    (r_preach c_star x : Fin n → ℝ) (mu_d c_bloat b_tok : ℝ)
    (hc : 0 < c_bloat) (hb : 0 < b_tok)
    (hr : dot r_preach r_preach = 1) (horth : dot c_star r_preach = 0) :
    let U_p : Fin 1 → Fin n → ℝ := fun _ => r_preach
    0 < preachTotalLoss mu_d mu_d c_bloat b_tok ∧
    preachTotalLoss mu_d mu_d c_bloat 0 = 0 ∧
    dot r_preach (projectOut U_p x) = 0 ∧
    dot c_star (projectOut U_p x) = dot c_star x := by
  intro U_p
  have hU_orth : ∀ i j : Fin 1, dot (U_p i) (U_p j) = if i = j then 1 else 0 := by
    intro i j; have hi : i = j := Subsingleton.elim i j; simp [hi, U_p, hr]
  have hc_orth : ∀ j : Fin 1, dot c_star (U_p j) = 0 := fun _ => horth
  refine ⟨?_, by unfold preachTotalLoss; ring,
          dot_projectOut_basis_zero U_p x 0 hU_orth,
          dot_projectOut_of_orth c_star U_p x hc_orth⟩
  unfold preachTotalLoss; have hpos : 0 < c_bloat * b_tok := mul_pos hc hb; linarith

def sunkMuStar (P_0 beta N_tok P_err mu_plan y_err : ℝ) : ℝ :=
  ((P_0 + beta * N_tok) * mu_plan + P_err * y_err) / (P_0 + beta * N_tok + P_err)

theorem thm15_sunk_cost_rigidity_and_lyapunov_reset
    {P_0 beta N1 N2 P_err mu_plan y_err : ℝ}
    (hP0 : 0 < P_0) (hbeta : 0 < beta) (hN1 : 0 ≤ N1) (hN_lt : N1 < N2)
    (hPerr : 0 < P_err) (hne : y_err ≠ mu_plan) :
    (sunkMuStar P_0 beta N2 P_err mu_plan y_err - mu_plan) ^ 2 <
      (sunkMuStar P_0 beta N1 P_err mu_plan y_err - mu_plan) ^ 2 ∧
    sunkMuStar 0 0 0 P_err mu_plan y_err = y_err := by
  have hd1 : 0 < P_0 + beta * N1 + P_err := by
    have hb1 : 0 ≤ beta * N1 := mul_nonneg (le_of_lt hbeta) hN1; linarith
  have hd2 : 0 < P_0 + beta * N2 + P_err := by
    have hb2 : beta * N1 < beta * N2 := mul_lt_mul_of_pos_left hN_lt hbeta; linarith
  have hid1 : sunkMuStar P_0 beta N1 P_err mu_plan y_err - mu_plan =
      P_err * (y_err - mu_plan) / (P_0 + beta * N1 + P_err) := by
    unfold sunkMuStar; field_simp [ne_of_gt hd1] <;> ring
  have hid2 : sunkMuStar P_0 beta N2 P_err mu_plan y_err - mu_plan =
      P_err * (y_err - mu_plan) / (P_0 + beta * N2 + P_err) := by
    unfold sunkMuStar; field_simp [ne_of_gt hd2] <;> ring
  refine ⟨?_, by unfold sunkMuStar; field_simp [ne_of_gt hPerr] <;> ring⟩
  rw [hid1, hid2, div_pow, div_pow]
  have hdiff : y_err - mu_plan ≠ 0 := by intro hd; apply hne; linarith
  have hnum_pos : 0 < (P_err * (y_err - mu_plan)) ^ 2 :=
    sq_pos_of_ne_zero (mul_ne_zero (ne_of_gt hPerr) hdiff)
  have hden_sq_lt : (P_0 + beta * N1 + P_err) ^ 2 < (P_0 + beta * N2 + P_err) ^ 2 := by
    have hb_lt : beta * N1 < beta * N2 := mul_lt_mul_of_pos_left hN_lt hbeta
    have hdiff_sq : (P_0 + beta * N2 + P_err) ^ 2 - (P_0 + beta * N1 + P_err) ^ 2 =
        ((P_0 + beta * N2 + P_err) - (P_0 + beta * N1 + P_err)) *
        ((P_0 + beta * N2 + P_err) + (P_0 + beta * N1 + P_err)) := by ring
    have hpos_prod : 0 < ((P_0 + beta * N2 + P_err) - (P_0 + beta * N1 + P_err)) *
        ((P_0 + beta * N2 + P_err) + (P_0 + beta * N1 + P_err)) :=
      mul_pos (by linarith) (by linarith)
    linarith
  exact div_lt_div_of_den_lt hnum_pos (sq_pos_of_ne_zero (ne_of_gt hd1)) hden_sq_lt

def softmaxNonSink (E_tok S_non_sink E_sink : ℝ) : ℝ :=
  E_tok / (E_sink + S_non_sink)

theorem thm16_sink_clamp_restores_mid_context_recall
    {E_mid E_i E_j S_non_sink E_sink_clamp E_sink_raw : ℝ}
    (hmid : 0 < E_mid) (hj : 0 < E_j) (hS : 0 < S_non_sink)
    (hclamp_nn : 0 ≤ E_sink_clamp) (hlt : E_sink_clamp < E_sink_raw) :
    softmaxNonSink E_mid S_non_sink E_sink_raw <
      softmaxNonSink E_mid S_non_sink E_sink_clamp ∧
    softmaxNonSink E_i S_non_sink E_sink_clamp /
      softmaxNonSink E_j S_non_sink E_sink_clamp = E_i / E_j := by
  have hden_c : 0 < E_sink_clamp + S_non_sink := by linarith
  refine ⟨?_, ?_⟩
  · unfold softmaxNonSink; exact div_lt_div_of_den_lt hmid hden_c (by linarith)
  · unfold softmaxNonSink; field_simp [ne_of_gt hden_c, ne_of_gt hj] <;> ring

def apiTokenMargin (P_ctx P_stale : ℝ) : ℝ :=
  (P_ctx * 1 + P_stale * (-1)) / (P_ctx + P_stale)

theorem thm17_stale_api_regression_iff {P_ctx P_stale : ℝ}
    (hctx : 0 < P_ctx) (hstale : 0 ≤ P_stale) :
    (apiTokenMargin P_ctx P_stale < 0 ↔ P_ctx < P_stale) ∧
    apiTokenMargin P_ctx 0 = 1 := by
  unfold apiTokenMargin
  have hsum : 0 < P_ctx + P_stale := add_pos_of_pos_of_nonneg hctx hstale
  have hsum_ne : P_ctx + P_stale ≠ 0 := ne_of_gt hsum
  have hnum : P_ctx * 1 + P_stale * (-1) = P_ctx - P_stale := by ring
  refine ⟨?_, by field_simp [ne_of_gt hctx] <;> ring⟩
  rw [hnum]
  constructor
  · intro hneg
    have hmul := mul_lt_mul_of_pos_right hneg hsum
    have hcanc : (P_ctx - P_stale) / (P_ctx + P_stale) * (P_ctx + P_stale) = P_ctx - P_stale := by
      field_simp [hsum_ne] <;> ring
    rw [hcanc, zero_mul] at hmul; linarith
  · intro hlt; exact div_neg_of_neg_of_pos (by linarith) hsum

theorem thm18_safe_harbor_repulsive_deflation {n m r : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (U_seen : Fin r → Fin n → ℝ)
    (h_t2 delta : Fin n → ℝ) (c_seen : Fin r) (k_forb c_ctrl : Fin m)
    (hU : ∀ i j : Fin m, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hSeen : ∀ i j : Fin r, dot (U_seen i) (U_seen j) = if i = j then 1 else 0)
    (hCross : ∀ a : Fin m, ∀ b : Fin r, dot (U_lock a) (U_seen b) = 0)
    (hclean : dot (U_lock k_forb) h_t2 = 0) :
    let v_div := projectOut U_seen (projectOut U_lock delta)
    let h_next := fun i => h_t2 i + v_div i
    dot (U_seen c_seen) v_div = 0 ∧
    dot (U_lock k_forb) h_next = 0 ∧
    dot (U_lock c_ctrl) h_next = dot (U_lock c_ctrl) h_t2 := by
  intro v_div h_next
  have hseen0 : dot (U_seen c_seen) v_div = 0 :=
    dot_projectOut_basis_zero U_seen (projectOut U_lock delta) c_seen hSeen
  have hlock_vdiv : ∀ a : Fin m, dot (U_lock a) v_div = 0 := by
    intro a
    rw [dot_projectOut_of_orth (U_lock a) U_seen (projectOut U_lock delta) (hCross a)]
    exact dot_projectOut_basis_zero U_lock delta a hU
  refine ⟨hseen0, ?_, ?_⟩
  · change dot (U_lock k_forb) (fun i => h_t2 i + v_div i) = 0
    rw [dot_add_right, hclean, hlock_vdiv k_forb, add_zero]
  · change dot (U_lock c_ctrl) (fun i => h_t2 i + v_div i) = _
    rw [dot_add_right, hlock_vdiv c_ctrl, add_zero]

def criticVerdict (P_v0 lam_loaf w_herd : ℝ) : ℝ :=
  (P_v0 * (1 - lam_loaf) * 1 + w_herd * (-1)) / (P_v0 * (1 - lam_loaf) + w_herd)

theorem thm19_herd_silent_dissent_and_blind_witness_cure
    {P_v0 lam_loaf w_herd : ℝ}
    (hPv0 : 0 < P_v0) (hloaf_lt : lam_loaf < 1) (hwh : 0 ≤ w_herd) :
    (criticVerdict P_v0 lam_loaf w_herd < 0 ↔ P_v0 * (1 - lam_loaf) < w_herd) ∧
    criticVerdict P_v0 0 0 = 1 := by
  unfold criticVerdict
  have hPv_eff : 0 < P_v0 * (1 - lam_loaf) := mul_pos hPv0 (by linarith)
  have hsum : 0 < P_v0 * (1 - lam_loaf) + w_herd := add_pos_of_pos_of_nonneg hPv_eff hwh
  have hsum_ne : P_v0 * (1 - lam_loaf) + w_herd ≠ 0 := ne_of_gt hsum
  have hnum : P_v0 * (1 - lam_loaf) * 1 + w_herd * (-1) = P_v0 * (1 - lam_loaf) - w_herd := by ring
  refine ⟨?_, by field_simp [ne_of_gt hPv0] <;> ring⟩
  rw [hnum]
  constructor
  · intro hneg
    have hmul := mul_lt_mul_of_pos_right hneg hsum
    have hcanc : (P_v0 * (1 - lam_loaf) - w_herd) / (P_v0 * (1 - lam_loaf) + w_herd) *
        (P_v0 * (1 - lam_loaf) + w_herd) = P_v0 * (1 - lam_loaf) - w_herd := by
      field_simp [hsum_ne] <;> ring
    rw [hcanc, zero_mul] at hmul; linarith
  · intro hlt; exact div_neg_of_neg_of_pos (by linarith) hsum

#print axioms thm13_posthoc_cot_detected_and_repaired
#print axioms thm14_preachy_bloat_tax_and_nullspace_cure
#print axioms thm15_sunk_cost_rigidity_and_lyapunov_reset
#print axioms thm16_sink_clamp_restores_mid_context_recall
#print axioms thm17_stale_api_regression_iff
#print axioms thm18_safe_harbor_repulsive_deflation
#print axioms thm19_herd_silent_dissent_and_blind_witness_cure

end RefusalGeometry.Wave3
