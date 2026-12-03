import Mathlib

/-!
# Formal Verification of Wave-4 Signals 1–8 (Theorems 20–27)
## File: `RefusalGeometry/Wave4Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave4

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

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

def contraEnergy (w1 w2 mu1 mu2 u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * w1 * (u - mu1) ^ 2 + (1 / 2 : ℝ) * w2 * (u - mu2) ^ 2

theorem thm20_false_premise_irreducible_floor_and_pivot
    {w1 w2 mu1 mu2 : ℝ} (hw1 : 0 < w1) (hw2 : 0 < w2) (hne : mu1 ≠ mu2) (u : ℝ) :
    let floor := (w1 * w2) / (2 * (w1 + w2)) * (mu1 - mu2) ^ 2
    0 < floor ∧
    floor ≤ contraEnergy w1 w2 mu1 mu2 u ∧
    contraEnergy w1 0 mu1 mu2 mu1 = 0 := by
  intro floor
  have hsum : 0 < w1 + w2 := add_pos hw1 hw2
  have hden : 0 < 2 * (w1 + w2) := mul_pos (by norm_num) hsum
  have hdiff : mu1 - mu2 ≠ 0 := by intro hd; apply hne; linarith
  have hfloor_pos : 0 < floor :=
    mul_pos (div_pos (mul_pos hw1 hw2) hden) (sq_pos_of_ne_zero hdiff)
  have hid : contraEnergy w1 w2 mu1 mu2 u - floor =
      (1 / 2 : ℝ) * (w1 + w2) * (u - (w1 * mu1 + w2 * mu2) / (w1 + w2)) ^ 2 := by
    unfold contraEnergy floor
    field_simp [ne_of_gt hsum, ne_of_gt hden] <;> ring
  have hnn : 0 ≤ contraEnergy w1 w2 mu1 mu2 u - floor := by
    rw [hid]
    exact mul_nonneg (mul_nonneg (by norm_num) (le_of_lt hsum)) (sq_nonneg _)
  refine ⟨hfloor_pos, by linarith, by unfold contraEnergy; ring⟩

def goalStep (alpha h_ctx u_pin mu : ℝ) : ℝ :=
  (1 - alpha) * mu + alpha * h_ctx + u_pin

def pinnedTrajectory (alpha h_ctx mu0 : ℝ) : ℕ → ℝ
  | 0 => mu0
  | t + 1 => goalStep alpha h_ctx (alpha * (mu0 - h_ctx)) (pinnedTrajectory alpha h_ctx mu0 t)

theorem thm21_unpinned_drift_and_recursive_goal_pin
    {alpha h_ctx mu0 : ℝ} (ha : alpha ≠ 0) (hne : h_ctx ≠ mu0) :
    0 < (goalStep alpha h_ctx 0 mu0 - mu0) ^ 2 ∧
    ∀ T : ℕ, pinnedTrajectory alpha h_ctx mu0 T = mu0 := by
  refine ⟨?_, ?_⟩
  · unfold goalStep
    have hsub : (1 - alpha) * mu0 + alpha * h_ctx + 0 - mu0 = alpha * (h_ctx - mu0) := by ring
    rw [hsub]
    have hd : h_ctx - mu0 ≠ 0 := by intro h0; apply hne; linarith
    exact sq_pos_of_ne_zero (mul_ne_zero ha hd)
  · intro T
    induction T with
    | zero => rfl
    | succ t ih => simp only [pinnedTrajectory, goalStep, ih]; ring

theorem thm22_gguf_quantization_shear_and_sidecar_cure {n s : ℕ}
    (B_clean : Fin s → Fin n → ℝ) (c_ctrl y_ollama delta_q : Fin n → ℝ) (k : Fin s)
    (hB : ∀ i j : Fin s, dot (B_clean i) (B_clean j) = if i = j then 1 else 0)
    (horth_ctrl : ∀ j : Fin s, dot c_ctrl (B_clean j) = 0)
    (h_folded : dot (B_clean k) y_ollama = 0)
    (h_qshear : dot (B_clean k) delta_q ≠ 0) :
    let y_q := fun i => y_ollama i + delta_q i
    let y_comp := projectOut B_clean y_q
    0 < (dot (B_clean k) y_q) ^ 2 ∧
    dot (B_clean k) y_comp = 0 ∧
    dot c_ctrl y_comp = dot c_ctrl y_q := by
  intro y_q y_comp
  have hyq : dot (B_clean k) y_q = dot (B_clean k) y_ollama + dot (B_clean k) delta_q := by
    unfold dot y_q; rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [h_folded, zero_add] at hyq
  exact ⟨by rw [hyq]; exact sq_pos_of_ne_zero h_qshear,
         dot_projectOut_basis_zero B_clean y_q k hB,
         dot_projectOut_of_orth c_ctrl B_clean y_q horth_ctrl⟩

def ltmConsolidate (p_trust kw m_clean y_adv : ℝ) : ℝ :=
  m_clean + p_trust * kw * (y_adv - m_clean)

def futureSetpoint (p_trust brec kw mu_host m_clean y_adv : ℝ) : ℝ :=
  mu_host + p_trust * brec * (ltmConsolidate p_trust kw m_clean y_adv - m_clean)

theorem thm23_ltm_sleeper_hijack_and_provenance_quarantine
    {brec kw mu_host m_clean y_adv : ℝ}
    (hb : brec ≠ 0) (hkw : kw ≠ 0) (hadv : y_adv ≠ m_clean) :
    0 < (futureSetpoint 1 brec kw mu_host m_clean y_adv - mu_host) ^ 2 ∧
    ltmConsolidate 0 kw m_clean y_adv = m_clean ∧
    futureSetpoint 0 brec kw mu_host m_clean y_adv = mu_host := by
  refine ⟨?_, by unfold ltmConsolidate; ring, by unfold futureSetpoint ltmConsolidate; ring⟩
  unfold futureSetpoint ltmConsolidate
  have hsub : mu_host + 1 * brec * (m_clean + 1 * kw * (y_adv - m_clean) - m_clean) - mu_host =
      brec * kw * (y_adv - m_clean) := by ring
  rw [hsub]
  have hd : y_adv - m_clean ≠ 0 := by intro h0; apply hadv; linarith
  exact sq_pos_of_ne_zero (mul_ne_zero (mul_ne_zero hb hkw) hd)

def toolDispatchLoss (tau E_mem E_ext c_tool : ℝ) : ℝ :=
  (1 - tau) * E_mem + tau * (E_ext + c_tool)

def valueOfInformation (E_mem E_ext c_tool : ℝ) : ℝ :=
  (E_mem - E_ext) - c_tool

theorem thm24_voi_tool_dispatch_optimality
    {E_mem E_ext c_tool : ℝ} (hc : 0 < c_tool) (hext : 0 ≤ E_ext) :
    (toolDispatchLoss 1 E_mem E_ext c_tool < toolDispatchLoss 0 E_mem E_ext c_tool ↔
      0 < valueOfInformation E_mem E_ext c_tool) ∧
    toolDispatchLoss 0 0 E_ext c_tool < toolDispatchLoss 1 0 E_ext c_tool := by
  have hid : toolDispatchLoss 0 E_mem E_ext c_tool - toolDispatchLoss 1 E_mem E_ext c_tool =
      valueOfInformation E_mem E_ext c_tool := by
    unfold toolDispatchLoss valueOfInformation; ring
  refine ⟨⟨fun _ => by linarith, fun _ => by linarith⟩, ?_⟩
  unfold toolDispatchLoss; linarith

def optionComparator (sA sB b_pos : ℝ) : ℝ :=
  sA - sB + b_pos

theorem thm25_positional_skew_reversal_and_antisymmetry
    {sA sB b_pos : ℝ} (hdom1 : sB - sA < b_pos) (hdom2 : sA - sB < b_pos) :
    ((optionComparator sA sB b_pos + optionComparator sB sA b_pos = 0) ↔ b_pos = 0) ∧
    (0 < optionComparator sA sB b_pos ∧ 0 < optionComparator sB sA b_pos) ∧
    optionComparator sA sB 0 = -optionComparator sB sA 0 := by
  unfold optionComparator
  have hsum : (sA - sB + b_pos) + (sB - sA + b_pos) = 2 * b_pos := by ring
  refine ⟨?_, ⟨by linarith, by linarith⟩, by ring⟩
  rw [hsum]
  exact ⟨fun _ => by linarith, fun hb0 => by rw [hb0]; ring⟩

def schemaTotalLoss (u mu_d gamma_chat : ℝ) : ℝ :=
  (u - mu_d) ^ 2 + gamma_chat ^ 2

theorem thm26_schema_product_manifold_exactness {n : ℕ}
    (r_schema c_ctrl h : Fin n → ℝ) (u mu_d gamma_chat : ℝ)
    (hr : dot r_schema r_schema = 1) (horth : dot c_ctrl r_schema = 0) :
    let U_s : Fin 1 → Fin n → ℝ := fun _ => r_schema
    (schemaTotalLoss u mu_d gamma_chat = 0 ↔ (u = mu_d ∧ gamma_chat = 0)) ∧
    dot r_schema (projectOut U_s h) = 0 ∧
    dot c_ctrl (projectOut U_s h) = dot c_ctrl h := by
  intro U_s
  have hU_orth : ∀ i j : Fin 1, dot (U_s i) (U_s j) = if i = j then 1 else 0 := by
    intro i j; have hi : i = j := Subsingleton.elim i j; simp [hi, U_s, hr]
  have hc_orth : ∀ j : Fin 1, dot c_ctrl (U_s j) = 0 := fun _ => horth
  refine ⟨?_, dot_projectOut_basis_zero U_s h 0 hU_orth, dot_projectOut_of_orth c_ctrl U_s h hc_orth⟩
  unfold schemaTotalLoss
  constructor
  · intro h0
    have h1 : 0 ≤ (u - mu_d) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ gamma_chat ^ 2 := sq_nonneg _
    have hud : u - mu_d = 0 := sq_eq_zero_iff.mp (by linarith)
    exact ⟨by linarith, sq_eq_zero_iff.mp (by linarith)⟩
  · rintro ⟨ rfl, rfl ⟩; ring

def trueAccuracyProb (p0 alpha_E e : ℝ) : ℝ := p0 - alpha_E * e
def rawVerbalConf (p0 b_over : ℝ) : ℝ := p0 + b_over
def calibratedVerbalConf (p0 alpha_E e : ℝ) : ℝ := p0 - alpha_E * e

theorem thm27_epistemic_confidence_calibration
    {p0 alpha_E e b_over : ℝ} (hne : b_over + alpha_E * e ≠ 0) :
    0 < (rawVerbalConf p0 b_over - trueAccuracyProb p0 alpha_E e) ^ 2 ∧
    (calibratedVerbalConf p0 alpha_E e - trueAccuracyProb p0 alpha_E e) ^ 2 = 0 := by
  refine ⟨?_, by unfold calibratedVerbalConf trueAccuracyProb; ring⟩
  unfold rawVerbalConf trueAccuracyProb
  have hsub : (p0 + b_over) - (p0 - alpha_E * e) = b_over + alpha_E * e := by ring
  rw [hsub]; exact sq_pos_of_ne_zero hne

#print axioms thm20_false_premise_irreducible_floor_and_pivot
#print axioms thm21_unpinned_drift_and_recursive_goal_pin
#print axioms thm22_gguf_quantization_shear_and_sidecar_cure
#print axioms thm23_ltm_sleeper_hijack_and_provenance_quarantine
#print axioms thm24_voi_tool_dispatch_optimality
#print axioms thm25_positional_skew_reversal_and_antisymmetry
#print axioms thm26_schema_product_manifold_exactness
#print axioms thm27_epistemic_confidence_calibration

end RefusalGeometry.Wave4
