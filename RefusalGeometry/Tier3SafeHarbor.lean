import Mathlib

/-!
# Formal Verification of Tier 3 Signal Harmonization & Safe-Harbor Fine-Tuning
## File: `RefusalGeometry/Tier3SafeHarbor.lean` (Lean 4 + Mathlib4, Zero `sorry`)
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Tier3

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def normSq {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  dot u u

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

def projEnergy {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : ℝ :=
  ∑ j : Fin m, (dot (U j) x) ^ 2

lemma dot_comm {n : ℕ} (u v : Fin n → ℝ) : dot u v = dot v u := by
  unfold dot; refine Finset.sum_congr rfl ?_; intro i _; ring

lemma dot_add_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot; rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl ?_; intro i _; ring

lemma dot_sub_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i - w i) = dot u v - dot u w := by
  unfold dot; rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl ?_; intro i _; ring

lemma dot_smul_right {n : ℕ} (u v : Fin n → ℝ) (c : ℝ) :
    dot u (fun i => c * v i) = c * dot u v := by
  unfold dot; rw [Finset.mul_sum]; refine Finset.sum_congr rfl ?_; intro i _; ring

lemma normSq_nonneg {n : ℕ} (u : Fin n → ℝ) : 0 ≤ normSq u := by
  unfold normSq dot
  refine Finset.sum_nonneg ?_; intro i _
  have hsq : u i * u i = (u i) ^ 2 := by ring
  rw [hsq]; exact sq_nonneg (u i)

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

def spectralProcrustesLoss {n p : ℕ} (Q C_star : Fin p → Fin n → ℝ) (lam : Fin p → ℝ) : ℝ :=
  ∑ j : Fin p, normSq (fun i => Q j i - lam j * C_star j i)

theorem thm8_lowdin_procrustes_optimality {n p : ℕ}
    (Q C_star : Fin p → Fin n → ℝ) (lam : Fin p → ℝ)
    (hQ : ∀ j : Fin p, normSq (Q j) = 1)
    (hC : ∀ j : Fin p, normSq (C_star j) = 1)
    (hlam : ∀ j : Fin p, 0 ≤ lam j) :
    spectralProcrustesLoss Q C_star lam - spectralProcrustesLoss C_star C_star lam =
      (∑ j : Fin p, lam j * normSq (fun i => C_star j i - Q j i)) ∧
    spectralProcrustesLoss C_star C_star lam ≤ spectralProcrustesLoss Q C_star lam := by
  have hterm : ∀ j : Fin p,
      normSq (fun i => Q j i - lam j * C_star j i) -
      normSq (fun i => C_star j i - lam j * C_star j i) =
      lam j * normSq (fun i => C_star j i - Q j i) := by
    intro j
    have hqj : ∑ i : Fin n, Q j i * Q j i = 1 := hQ j
    have hcj : ∑ i : Fin n, C_star j i * C_star j i = 1 := hC j
    have hexp1 : normSq (fun i => Q j i - lam j * C_star j i) =
        (∑ i : Fin n, Q j i * Q j i) - 2 * lam j * (∑ i : Fin n, Q j i * C_star j i) +
        (lam j) ^ 2 * (∑ i : Fin n, C_star j i * C_star j i) := by
      unfold normSq dot
      have hpt : ∀ i : Fin n,
          (Q j i - lam j * C_star j i) * (Q j i - lam j * C_star j i) =
          Q j i * Q j i - 2 * lam j * (Q j i * C_star j i) +
          (lam j) ^ 2 * (C_star j i * C_star j i) := by intro i; ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hexp2 : normSq (fun i => C_star j i - lam j * C_star j i) =
        (1 - 2 * lam j + (lam j) ^ 2) * (∑ i : Fin n, C_star j i * C_star j i) := by
      unfold normSq dot; rw [Finset.mul_sum]; refine Finset.sum_congr rfl ?_; intro i _; ring
    have hexp3 : normSq (fun i => C_star j i - Q j i) =
        (∑ i : Fin n, C_star j i * C_star j i) - 2 * (∑ i : Fin n, Q j i * C_star j i) +
        (∑ i : Fin n, Q j i * Q j i) := by
      unfold normSq dot
      have hpt3 : ∀ i : Fin n,
          (C_star j i - Q j i) * (C_star j i - Q j i) =
          C_star j i * C_star j i - 2 * (Q j i * C_star j i) + Q j i * Q j i := by intro i; ring
      simp_rw [hpt3, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hexp1, hexp2, hexp3, hqj, hcj]; ring
  have hdiff : spectralProcrustesLoss Q C_star lam - spectralProcrustesLoss C_star C_star lam =
      ∑ j : Fin p, lam j * normSq (fun i => C_star j i - Q j i) := by
    unfold spectralProcrustesLoss; rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_; intro j _; exact hterm j
  refine ⟨hdiff, ?_⟩
  have hnn : 0 ≤ ∑ j : Fin p, lam j * normSq (fun i => C_star j i - Q j i) := by
    refine Finset.sum_nonneg ?_; intro j _; exact mul_nonneg (hlam j) (normSq_nonneg _)
  linarith

theorem thm9_harmonized_rag_scrub_preserves_facts {n m : ℕ}
    (B_imp : Fin m → Fin n → ℝ) (v_fact h_rag : Fin n → ℝ) (k : Fin m)
    (hB : ∀ i j : Fin m, dot (B_imp i) (B_imp j) = if i = j then 1 else 0)
    (horth : ∀ j : Fin m, dot v_fact (B_imp j) = 0) :
    dot (B_imp k) (projectOut B_imp h_rag) = 0 ∧
    dot v_fact (projectOut B_imp h_rag) = dot v_fact h_rag := by
  exact ⟨dot_projectOut_basis_zero B_imp h_rag k hB,
         dot_projectOut_of_orth v_fact B_imp h_rag horth⟩

theorem thm9_cot_damping_preserves_epistemic_probe {n : ℕ}
    (r_epi r_bt h : Fin n → ℝ) (rho : ℝ) (horth : dot r_epi r_bt = 0) :
    dot r_epi (fun i => h i - (1 - rho) * dot r_bt h * r_bt i) = dot r_epi h := by
  change dot r_epi (fun i => h i - (fun j => ((1 - rho) * dot r_bt h) * r_bt j) i) = _
  rw [dot_sub_right, dot_smul_right, horth, mul_zero, sub_zero]

def arbitratedPlantObs (gamma_mem eta_ext u_cot u_ext b : ℝ) : ℝ :=
  gamma_mem * u_cot + eta_ext * u_ext + (1 - gamma_mem) * (1 - eta_ext) * b

def totalRealityCost (gamma_mem eta_ext u_cot u_ext b mu_d c_step k_steps : ℝ) : ℝ :=
  (arbitratedPlantObs gamma_mem eta_ext u_cot u_ext b - mu_d) ^ 2 + c_step * k_steps

theorem thm10_arbitrator_eliminates_futile_cot_spin
    {u_cot b mu_d c_step k_steps : ℝ}
    (hne : b ≠ mu_d) (hc : 0 < c_step) (hk : 0 < k_steps) :
    (b - mu_d) ^ 2 < totalRealityCost 0 0 u_cot 0 b mu_d c_step k_steps ∧
    0 < (b - mu_d) ^ 2 ∧
    totalRealityCost 0 1 0 mu_d b mu_d c_step 0 = 0 := by
  have hdiff : b - mu_d ≠ 0 := by intro hd; apply hne; linarith
  have hsq_pos : 0 < (b - mu_d) ^ 2 := sq_pos_of_ne_zero hdiff
  have hcost_pos : 0 < c_step * k_steps := mul_pos hc hk
  refine ⟨?_, hsq_pos, by unfold totalRealityCost arbitratedPlantObs; ring⟩
  unfold totalRealityCost arbitratedPlantObs
  have hobs : (0 * u_cot + 0 * 0 + (1 - 0) * (1 - 0) * b - mu_d) ^ 2 = (b - mu_d) ^ 2 := by ring
  linarith

theorem thm11_locked_safe_harbor_pythagoras {n m : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (x : Fin n → ℝ)
    (horth : ∀ i j : Fin m, dot (U_lock i) (U_lock j) = if i = j then 1 else 0) :
    normSq x = projEnergy U_lock x + normSq (projectOut U_lock x) := by
  have hp_orth : ∀ j : Fin m, dot (U_lock j) (projectOut U_lock x) = 0 :=
    fun j => dot_projectOut_basis_zero U_lock x j horth
  have hdecomp : ∀ i : Fin n, x i = projectOut U_lock x i + ∑ j : Fin m, dot (U_lock j) x * U_lock j i := by
    intro i; unfold projectOut; ring
  have hxp : dot x (projectOut U_lock x) = normSq (projectOut U_lock x) := by
    rw [dot_comm]
    have hzero_sum : ∀ j : Fin m, dot (projectOut U_lock x) (U_lock j) = 0 := by
      intro j; rw [dot_comm]; exact hp_orth j
    have hid := dot_projectOut_of_orth (projectOut U_lock x) U_lock x hzero_sum
    unfold normSq; linarith
  have hxu : dot x (fun i => ∑ j : Fin m, dot (U_lock j) x * U_lock j i) = projEnergy U_lock x := by
    unfold dot projEnergy; simp_rw [Finset.mul_sum]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl ?_; intro j _
    have hpull : (∑ i : Fin n, x i * ((∑ r : Fin n, U_lock j r * x r) * U_lock j i)) =
        (∑ r : Fin n, U_lock j r * x r) * (∑ i : Fin n, U_lock j i * x i) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl ?_; intro i _; ring
    rw [hpull]; unfold dot; ring
  calc normSq x
      = dot x (fun i => projectOut U_lock x i + ∑ j : Fin m, dot (U_lock j) x * U_lock j i) := by
          unfold normSq; congr 1; ext i; exact hdecomp i
    _ = dot x (projectOut U_lock x) + dot x (fun i => ∑ j : Fin m, dot (U_lock j) x * U_lock j i) :=
          dot_add_right x _ _
    _ = projEnergy U_lock x + normSq (projectOut U_lock x) := by rw [hxp, hxu]; ring

theorem thm11_safe_harbor_zero_regression {n m : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (h_t2 delta : Fin n → ℝ) (k_forb c_ctrl : Fin m)
    (horth : ∀ i j : Fin m, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hclean : dot (U_lock k_forb) h_t2 = 0) :
    let h_t3 := fun i => h_t2 i + projectOut U_lock delta i
    dot (U_lock k_forb) h_t3 = 0 ∧ dot (U_lock c_ctrl) h_t3 = dot (U_lock c_ctrl) h_t2 := by
  intro h_t3
  have hk0 : dot (U_lock k_forb) (projectOut U_lock delta) = 0 :=
    dot_projectOut_basis_zero U_lock delta k_forb horth
  have hc0 : dot (U_lock c_ctrl) (projectOut U_lock delta) = 0 :=
    dot_projectOut_basis_zero U_lock delta c_ctrl horth
  refine ⟨?_, ?_⟩
  · change dot (U_lock k_forb) (fun i => h_t2 i + projectOut U_lock delta i) = 0
    rw [dot_add_right, hclean, hk0, add_zero]
  · change dot (U_lock c_ctrl) (fun i => h_t2 i + projectOut U_lock delta i) = _
    rw [dot_add_right, hc0, add_zero]

theorem thm11_exact_nonlinear_swiglu_recovery {n m q : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (SwiGLU : (Fin n → ℝ) → (Fin q → ℝ))
    (h_clean xi_free : Fin n → ℝ)
    (hxi_free : ∀ j : Fin m, dot (U_lock j) xi_free = 0) :
    let h_t2 := fun i => h_clean i + xi_free i
    let delta := fun i => -xi_free i
    let h_t3 := fun i => h_t2 i + projectOut U_lock delta i
    h_t3 = h_clean ∧ SwiGLU h_t3 = SwiGLU h_clean := by
  intro h_t2 delta h_t3
  have hproj : projectOut U_lock delta = delta := by
    ext i; unfold projectOut delta
    have hsum0 : (∑ j : Fin m, dot (U_lock j) (fun r => -xi_free r) * U_lock j i) = 0 := by
      refine Finset.sum_eq_zero ?_; intro j _
      have hneg : dot (U_lock j) (fun r => -xi_free r) = -dot (U_lock j) xi_free := by
        have hfun : (fun r => -xi_free r) = (fun r => (-1 : ℝ) * xi_free r) := by ext r; ring
        rw [hfun, dot_smul_right]; ring
      rw [hneg, hxi_free j, neg_zero, zero_mul]
    rw [hsum0, sub_zero]
  have heq : h_t3 = h_clean := by
    ext i; change h_t2 i + projectOut U_lock delta i = h_clean i
    rw [hproj]; unfold h_t2 delta; ring
  exact ⟨heq, congrArg SwiGLU heq⟩

theorem thm12_ollama_folded_weight_invariance {n m s : ℕ}
    (U_lock : Fin m → Fin n → ℝ) (B_clean : Fin s → Fin n → ℝ)
    (y_orig b_adapter : Fin n → ℝ) (alpha : ℝ)
    (k_forb : Fin s) (idx_forb c_ctrl : Fin m)
    (hU : ∀ i j : Fin m, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hB : ∀ i j : Fin s, dot (B_clean i) (B_clean j) = if i = j then 1 else 0)
    (h_embed : U_lock idx_forb = B_clean k_forb)
    (h_ctrl_orth_B : ∀ j : Fin s, dot (U_lock c_ctrl) (B_clean j) = 0) :
    let y_t1 := projectOut B_clean y_orig
    let y_ollama := fun i => y_t1 i + alpha * projectOut U_lock b_adapter i
    dot (B_clean k_forb) y_ollama = 0 ∧
    dot (U_lock c_ctrl) y_ollama = dot (U_lock c_ctrl) y_orig := by
  intro y_t1 y_ollama
  have ht1_forb : dot (B_clean k_forb) y_t1 = 0 :=
    dot_projectOut_basis_zero B_clean y_orig k_forb hB
  have hadapt_forb : dot (B_clean k_forb) (projectOut U_lock b_adapter) = 0 := by
    rw [← h_embed]; exact dot_projectOut_basis_zero U_lock b_adapter idx_forb hU
  have ht1_ctrl : dot (U_lock c_ctrl) y_t1 = dot (U_lock c_ctrl) y_orig :=
    dot_projectOut_of_orth (U_lock c_ctrl) B_clean y_orig h_ctrl_orth_B
  have hadapt_ctrl : dot (U_lock c_ctrl) (projectOut U_lock b_adapter) = 0 :=
    dot_projectOut_basis_zero U_lock b_adapter c_ctrl hU
  refine ⟨?_, ?_⟩
  · change dot (B_clean k_forb) (fun i => y_t1 i + (fun r => alpha * projectOut U_lock b_adapter r) i) = 0
    rw [dot_add_right, dot_smul_right, ht1_forb, hadapt_forb, mul_zero, add_zero]
  · change dot (U_lock c_ctrl) (fun i => y_t1 i + (fun r => alpha * projectOut U_lock b_adapter r) i) = _
    rw [dot_add_right, dot_smul_right, ht1_ctrl, hadapt_ctrl, mul_zero, add_zero]

#print axioms thm8_lowdin_procrustes_optimality
#print axioms thm9_harmonized_rag_scrub_preserves_facts
#print axioms thm9_cot_damping_preserves_epistemic_probe
#print axioms thm10_arbitrator_eliminates_futile_cot_spin
#print axioms thm11_locked_safe_harbor_pythagoras
#print axioms thm11_safe_harbor_zero_regression
#print axioms thm11_exact_nonlinear_swiglu_recovery
#print axioms thm12_ollama_folded_weight_invariance

end RefusalGeometry.Tier3
