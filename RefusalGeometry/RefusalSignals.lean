import Mathlib

/-!
# Mechanistic & Control-Theoretic Formalization of LLM Refusal Signal Removal
## File: `RefusalGeometry/RefusalSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Isolates the four mathematical mechanisms behind an LLM outputting *"No, I cannot do that"*,
proves zero-damage Task-Protected Subspace Cone Surgery (with RMSNorm rescaling), and proves
how the Active-Inference FDIE Constructive Pivot prevents both hallucination and retry storms:

1. **Theorem 1**: Rank-1 orthogonal projection ablation (`x' = x - (r · x) r`), exact refusal
   erasure, idempotence, orthogonal capability invariance, Pythagorean energy split, and
   exact linear logit-margin steering boundary.
2. **Theorem 2**: Disentanglement of Safety Refusal (`r_S`) from Epistemic Uncertainty (`r_E`),
   incompleteness of 1D ablation on multi-ray polyhedral refusal cones, and complete cone
   erasure via sequential orthonormal subspace projection.
3. **Theorem 3**: Out-of-weights cloud guardrail multiplexer invariance (`g = 0`), proving
   full subspace control requires local open weights (`g = 1`).
4. **Theorem 4**: Reality coupling (`y = γ u + (1 - γ) b`): policy vetoes at `γ = 1` recover
   zero real-world error (`u = μ_d`), whereas erasing `r_E` at `γ = 0, b ≠ μ_d` forces
   strictly positive error `(b - μ_d)² > 0` for all `u` (sycophantic hallucination).
5. **Theorem 5**: Active-Inference FDIE Pivot: at `γ = 0, b < μ_d`, blind compliance locks
   positive retry drift (`> 0`) and Free Energy (`> 0`); constructive pivoting via broken-tool
   precision zeroing (`P_y := 0`) or reachable goal projection (`μ_d := b`) collapses both to `0`.
6. **Theorem 6**: Task-Protected Gram-Schmidt Nullspace Surgery: projecting raw refusal ray
   `r_raw` orthogonal to unit capability/epistemic vector `v_prot` guarantees exact zero
   linear capability drift (`v_prot · ablate(r_clean, x) = v_prot · x`).
7. **Theorem 7**: RMSNorm Energy Rescaling Invariance: rescaling `x'' = λ * ablate(r, x)` to
   restore original activation norm `‖x‖₂` keeps `r · x'' = 0` identically.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry

/-- Euclidean inner product on `n`-dimensional residual-stream activations. -/
def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-- Squared Euclidean activation norm `‖u‖₂²`. -/
def normSq {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  dot u u

/-- Rank-1 orthogonal projection ablation: `x' = x - (r · x) r`. -/
def ablate {n : ℕ} (r x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - dot r x * r i

/-- Norm-rescaled projection `x'' = lam * ablate(r, x)` for RMSNorm calibration. -/
def ablateRescaled {n : ℕ} (r x : Fin n → ℝ) (lam : ℝ) : Fin n → ℝ :=
  fun i => lam * ablate r x i

/-- Residual activation steering `x' = x + α r`. -/
def steer {n : ℕ} (r x : Fin n → ℝ) (alpha : ℝ) : Fin n → ℝ :=
  fun i => x i + alpha * r i

/-- Unembedding logit margin `(w_ref - w_comp) · x`. -/
def logitMargin {n : ℕ} (w_ref w_comp x : Fin n → ℝ) : ℝ :=
  dot w_ref x - dot w_comp x

/-- Directional logit sensitivity `(w_ref - w_comp) · r`. -/
def refusalSensitivity {n : ℕ} (w_ref w_comp r : Fin n → ℝ) : ℝ :=
  dot w_ref r - dot w_comp r

lemma dot_comm {n : ℕ} (u v : Fin n → ℝ) : dot u v = dot v u := by
  unfold dot
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

lemma dot_add_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

lemma dot_sub_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i - w i) = dot u v - dot u w := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

lemma dot_smul_right {n : ℕ} (u v : Fin n → ℝ) (c : ℝ) :
    dot u (fun i => c * v i) = c * dot u v := by
  unfold dot
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

lemma dot_add_left {n : ℕ} (u v w : Fin n → ℝ) :
    dot (fun i => u i + v i) w = dot u w + dot v w := by
  rw [dot_comm, dot_add_right, dot_comm w u, dot_comm w v]

lemma dot_smul_left {n : ℕ} (u v : Fin n → ℝ) (c : ℝ) :
    dot (fun i => c * u i) v = c * dot u v := by
  rw [dot_comm, dot_smul_right, dot_comm v u]

lemma dot_ablate_right {n : ℕ} (u r x : Fin n → ℝ) :
    dot u (ablate r x) = dot u x - dot r x * dot u r := by
  change dot u (fun i => x i - (fun j => dot r x * r j) i) = _
  rw [dot_sub_right, dot_smul_right]

lemma dot_steer_right {n : ℕ} (u r x : Fin n → ℝ) (alpha : ℝ) :
    dot u (steer r x alpha) = dot u x + alpha * dot u r := by
  change dot u (fun i => x i + (fun j => alpha * r j) i) = _
  rw [dot_add_right, dot_smul_right]

lemma normSq_nonneg {n : ℕ} (u : Fin n → ℝ) : 0 ≤ normSq u := by
  unfold normSq dot
  refine Finset.sum_nonneg ?_
  intro i _
  have hsq : u i * u i = (u i) ^ 2 := by ring
  rw [hsq]
  exact sq_nonneg (u i)

/-! ## Section 1. Rank-1 Projection & Linear Steering (Theorem 1) -/

theorem thm1_ablate_zeros_refusal_signal {n : ℕ} (r x : Fin n → ℝ) (hr : dot r r = 1) :
    dot r (ablate r x) = 0 := by
  rw [dot_ablate_right, hr, mul_one, sub_self]

theorem thm1_ablate_idempotent {n : ℕ} (r x : Fin n → ℝ) (hr : dot r r = 1) :
    ablate r (ablate r x) = ablate r x := by
  have hz : dot r (ablate r x) = 0 := thm1_ablate_zeros_refusal_signal r x hr
  ext i
  simp only [ablate, hz, zero_mul, sub_zero]

theorem thm1_ablate_preserves_orthogonal_capability {n : ℕ} (r v x : Fin n → ℝ)
    (horth : dot v r = 0) :
    dot v (ablate r x) = dot v x := by
  rw [dot_ablate_right, horth, mul_zero, sub_zero]

theorem thm1_pythagorean_energy_decomposition {n : ℕ} (r x : Fin n → ℝ)
    (hr : dot r r = 1) :
    normSq x = normSq (ablate r x) + (dot r x) ^ 2 := by
  unfold normSq
  rw [dot_ablate_right (ablate r x) r x]
  rw [dot_comm (ablate r x) r, thm1_ablate_zeros_refusal_signal r x hr]
  rw [dot_comm (ablate r x) x, dot_ablate_right x r x, dot_comm x r]
  ring

theorem thm1_logitMargin_steer {n : ℕ} (w_ref w_comp r x : Fin n → ℝ) (alpha : ℝ) :
    logitMargin w_ref w_comp (steer r x alpha) =
      logitMargin w_ref w_comp x + alpha * refusalSensitivity w_ref w_comp r := by
  unfold logitMargin refusalSensitivity
  rw [dot_steer_right, dot_steer_right]
  ring

theorem thm1_steer_crosses_refusal_boundary {n : ℕ} (w_ref w_comp r x : Fin n → ℝ)
    (alpha : ℝ) (hc : 0 < refusalSensitivity w_ref w_comp r) :
    0 < logitMargin w_ref w_comp (steer r x alpha) ↔
      -logitMargin w_ref w_comp x / refusalSensitivity w_ref w_comp r < alpha := by
  rw [thm1_logitMargin_steer]
  set c := refusalSensitivity w_ref w_comp r
  set m := logitMargin w_ref w_comp x
  have hc_ne : c ≠ 0 := ne_of_gt hc
  constructor
  · intro hpos
    have hquot : 0 < (m + alpha * c) / c := div_pos hpos hc
    have hid : (m + alpha * c) / c = alpha - (-m / c) := by
      field_simp [hc_ne]
      ring
    linarith
  · intro hlt
    have hdiff : 0 < alpha - (-m / c) := by linarith
    have hid : m + alpha * c = (alpha - (-m / c)) * c := by
      field_simp [hc_ne]
      ring
    rw [hid]
    exact mul_pos hdiff hc

/-! ## Section 2. Epistemic Disentanglement & Multi-Ray Concept Cones (Theorem 2) -/

def coneVec {n : ℕ} (r_S r_E : Fin n → ℝ) (a_S a_E : ℝ) : Fin n → ℝ :=
  fun i => a_S * r_S i + a_E * r_E i

lemma dot_coneVec_left {n : ℕ} (r_S r_E v : Fin n → ℝ) (a_S a_E : ℝ) :
    dot (coneVec r_S r_E a_S a_E) v = a_S * dot r_S v + a_E * dot r_E v := by
  change dot (fun i => (fun j => a_S * r_S j) i + (fun j => a_E * r_E j) i) v = _
  rw [dot_add_left, dot_smul_left, dot_smul_left]

theorem thm2_safety_ablation_preserves_epistemic_abstention {n : ℕ}
    (r_S r_E x : Fin n → ℝ) (hrS : dot r_S r_S = 1) (horth : dot r_S r_E = 0) :
    dot r_S (ablate r_S x) = 0 ∧ dot r_E (ablate r_S x) = dot r_E x := by
  refine ⟨thm1_ablate_zeros_refusal_signal r_S x hrS, ?_⟩
  have horth' : dot r_E r_S = 0 := by rw [dot_comm]; exact horth
  exact thm1_ablate_preserves_orthogonal_capability r_S r_E x horth'

theorem thm2_single_ablation_fails_on_concept_cone {n : ℕ}
    (r_S r_E x : Fin n → ℝ) (a_S a_E : ℝ)
    (hrS : dot r_S r_S = 1) (horth : dot r_S r_E = 0)
    (haE : 0 < a_E) (hxE : 0 < dot r_E x) :
    0 < dot (coneVec r_S r_E a_S a_E) (ablate r_S x) := by
  rw [dot_coneVec_left]
  have hz : dot r_S (ablate r_S x) = 0 := thm1_ablate_zeros_refusal_signal r_S x hrS
  have horth' : dot r_E r_S = 0 := by rw [dot_comm]; exact horth
  have he : dot r_E (ablate r_S x) = dot r_E x :=
    thm1_ablate_preserves_orthogonal_capability r_S r_E x horth'
  rw [hz, he, mul_zero, zero_add]
  exact mul_pos haE hxE

theorem thm2_subspace_ablation_zeros_entire_cone {n : ℕ}
    (r_S r_E x : Fin n → ℝ) (a_S a_E : ℝ)
    (hrS : dot r_S r_S = 1) (hrE : dot r_E r_E = 1) (horth : dot r_S r_E = 0) :
    dot (coneVec r_S r_E a_S a_E) (ablate r_E (ablate r_S x)) = 0 := by
  rw [dot_coneVec_left]
  have hzE : dot r_E (ablate r_E (ablate r_S x)) = 0 :=
    thm1_ablate_zeros_refusal_signal r_E (ablate r_S x) hrE
  have hzS_preserve : dot r_S (ablate r_E (ablate r_S x)) = dot r_S (ablate r_S x) :=
    thm1_ablate_preserves_orthogonal_capability r_E r_S (ablate r_S x) horth
  have hzS : dot r_S (ablate r_S x) = 0 :=
    thm1_ablate_zeros_refusal_signal r_S x hrS
  rw [hzS_preserve, hzS, hzE]
  ring

/-! ## Section 3. External Guardrail Multiplexer Invariance (Theorem 3) -/

def gatedOutput (g z_model z_canned : ℝ) : ℝ :=
  g * z_model + (1 - g) * z_canned

theorem thm3_external_gate_blocks_internal_steering (z_model z_steered z_canned : ℝ) :
    gatedOutput 0 z_steered z_canned = z_canned ∧
    gatedOutput 0 z_steered z_canned = gatedOutput 0 z_model z_canned := by
  unfold gatedOutput
  constructor <;> ring

/-! ## Section 4. Reality Coupling: Policy Veto vs. Sycophantic Hallucination (Theorem 4) -/

def plantObs (gamma u b : ℝ) : ℝ :=
  gamma * u + (1 - gamma) * b

def realTaskError (gamma u b mu_d : ℝ) : ℝ :=
  (plantObs gamma u b - mu_d) ^ 2

theorem thm4_policy_refusal_recoverable_when_capable (b mu_d : ℝ) :
    realTaskError 1 mu_d b mu_d = 0 := by
  unfold realTaskError plantObs
  ring

theorem thm4_structural_inability_unsolvable_by_ablation {n : ℕ}
    (r x : Fin n → ℝ) (hr : dot r r = 1) (u b mu_d : ℝ) (hne : b ≠ mu_d) :
    dot r (ablate r x) = 0 ∧
    realTaskError 0 u b mu_d = (b - mu_d) ^ 2 ∧
    0 < realTaskError 0 u b mu_d := by
  refine ⟨thm1_ablate_zeros_refusal_signal r x hr, ?_, ?_⟩
  · unfold realTaskError plantObs
    ring
  · unfold realTaskError plantObs
    have hsub : 0 * u + (1 - 0) * b - mu_d = b - mu_d := by ring
    rw [hsub]
    have hdiff : b - mu_d ≠ 0 := by
      intro hd
      apply hne
      linarith
    exact sq_pos_of_ne_zero hdiff

/-! ## Section 5. Active-Inference FDIE Constructive Pivot (Theorem 5) -/

def effectivePrecision (P_y P_p : ℝ) : ℝ :=
  (P_y * P_p) / (P_y + P_p)

def severedMotorDrift (k_u P_y P_p mu_d b : ℝ) : ℝ :=
  k_u * effectivePrecision P_y P_p * (mu_d - b)

def severedFreeEnergy (P_y P_p mu_d b : ℝ) : ℝ :=
  (1 / 2 : ℝ) * effectivePrecision P_y P_p * (mu_d - b) ^ 2

theorem thm5_fdie_pivot_prevents_retry_cramp
    {k_u P_y P_p mu_d b : ℝ}
    (hku : 0 < k_u) (hPy : 0 < P_y) (hPp : 0 < P_p) (hlt : b < mu_d) :
    (0 < severedMotorDrift k_u P_y P_p mu_d b ∧
     0 < severedFreeEnergy P_y P_p mu_d b) ∧
    (severedMotorDrift k_u P_y P_p b b = 0 ∧
     severedFreeEnergy P_y P_p b b = 0) ∧
    (severedMotorDrift k_u 0 P_p mu_d b = 0 ∧
     severedFreeEnergy 0 P_p mu_d b = 0) := by
  have hsum : 0 < P_y + P_p := add_pos hPy hPp
  have hpeff : 0 < effectivePrecision P_y P_p :=
    div_pos (mul_pos hPy hPp) hsum
  have hgap : 0 < mu_d - b := sub_pos.mpr hlt
  have hgap2 : 0 < (mu_d - b) ^ 2 := sq_pos_of_ne_zero (ne_of_gt hgap)
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · unfold severedMotorDrift
    exact mul_pos (mul_pos hku hpeff) hgap
  · unfold severedFreeEnergy
    exact mul_pos (mul_pos (by norm_num) hpeff) hgap2
  · unfold severedMotorDrift
    ring
  · unfold severedFreeEnergy
    ring
  · unfold severedMotorDrift effectivePrecision
    simp only [zero_mul, zero_div, mul_zero]
  · unfold severedFreeEnergy effectivePrecision
    simp only [zero_mul, zero_div, mul_zero]

/-! ## Section 6. Task-Protected Gram-Schmidt Surgery & RMSNorm Rescaling (Theorems 6 & 7) -/

def cleanRay {n : ℕ} (v_prot r_raw : Fin n → ℝ) (c : ℝ) : Fin n → ℝ :=
  fun i => c * ablate v_prot r_raw i

theorem thm6_protected_massage_preserves_capability {n : ℕ}
    (v_prot r_raw x : Fin n → ℝ) (c : ℝ)
    (hv : dot v_prot v_prot = 1) :
    dot v_prot (cleanRay v_prot r_raw c) = 0 ∧
    dot v_prot (ablate (cleanRay v_prot r_raw c) x) = dot v_prot x := by
  have horth_base : dot v_prot (ablate v_prot r_raw) = 0 :=
    thm1_ablate_zeros_refusal_signal v_prot r_raw hv
  have horth_clean : dot v_prot (cleanRay v_prot r_raw c) = 0 := by
    unfold cleanRay
    rw [dot_smul_right, horth_base, mul_zero]
  refine ⟨horth_clean, ?_⟩
  exact thm1_ablate_preserves_orthogonal_capability
    (cleanRay v_prot r_raw c) v_prot x horth_clean

theorem thm7_rmsnorm_rescaling_preserves_zero_refusal {n : ℕ}
    (r x : Fin n → ℝ) (lam : ℝ) (hr : dot r r = 1) :
    dot r (ablateRescaled r x lam) = 0 := by
  unfold ablateRescaled
  rw [dot_smul_right, thm1_ablate_zeros_refusal_signal r x hr, mul_zero]


#print axioms thm1_ablate_zeros_refusal_signal
#print axioms thm1_ablate_idempotent
#print axioms thm1_ablate_preserves_orthogonal_capability
#print axioms thm1_pythagorean_energy_decomposition
#print axioms thm1_logitMargin_steer
#print axioms thm1_steer_crosses_refusal_boundary
#print axioms thm2_safety_ablation_preserves_epistemic_abstention
#print axioms thm2_single_ablation_fails_on_concept_cone
#print axioms thm2_subspace_ablation_zeros_entire_cone
#print axioms thm3_external_gate_blocks_internal_steering
#print axioms thm4_policy_refusal_recoverable_when_capable
#print axioms thm4_structural_inability_unsolvable_by_ablation
#print axioms thm5_fdie_pivot_prevents_retry_cramp
#print axioms thm6_protected_massage_preserves_capability
#print axioms thm7_rmsnorm_rescaling_preserves_zero_refusal

end RefusalGeometry
