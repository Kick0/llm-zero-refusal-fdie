import Mathlib

/-!
# Active Inference & Fault-Tolerant Control: Formal Verification

Machine-checked Lean 4 + Mathlib4 proofs of the core dynamical, spectral, steady-state,
and Lyapunov dissipation theorems for continuous-time Active Inference Control (AIC)
under intact embodiment (`gamma = 1`) and sensorimotor severance (`gamma = 0`).

## Summary of Formalized Results
* **Theorem 1 (`gamma = 1`, Intact Embodiment):**
  - `thm1_intact_trace_neg`: Strictly negative Jacobian trace.
  - `thm1_intact_det_pos`: Strictly positive Jacobian determinant.
  - `thm1_intact_discriminant_pos`: Strictly positive characteristic discriminant via sum-of-squares.
  - `thm1_intact_eigenvalues_real_neg`: Both real quadratic characteristic roots are strictly negative
    and satisfy the exact 2×2 characteristic polynomial.
  - `thm1_unique_intact_equilibrium`: Unique zero-cost homeostatic equilibrium `(mu, u) = (mu_d, mu_d)`.
* **Theorem 2 (`gamma = 0`, Zero-Eigenvalue Bifurcation & Runaway Saturation):**
  - `systemMatrix_det`: Closed-form Jacobian determinant `gamma * k_mu * k_u * P_y * P_p`.
  - `thm2_zero_eigenvalue_bifurcation`: Rank collapse `det A(gamma) = 0 ↔ gamma = 0`.
  - `thm2_severed_eigenpairs`: Explicit right eigenpairs at `gamma = 0` for `0` and `-k_mu * (P_y + P_p)`.
  - `thm2_runaway_motor_drift_pos`: Constant positive runaway motor drift at perceptual equilibrium when `b < mu_d`.
  - `thm2_steady_state_error_identity`: Exact closed-form residual Free Energy error `E*(b) = (1/2) * P_eff * (mu_d - b)^2`.
  - `thm2_stage3_nerve_block_silence_paradox`: Nerve-block silence (`b = 0`) strictly worsens error relative to static `b ∈ (0, mu_d)`.
* **Theorem 4 (Lyapunov Dissipation Breakdown & Three Exact Zero-Cost Conditions):**
  - `thm4_action_dissipation_nonpos` & `thm4_lyapunov_breakdown_at_zero`: True action dissipation vanishes at `gamma = 0`.
  - `thm4_zero_steady_state_error_iff`: `E*(y_port) = 0 ↔ y_port = mu_d` (Sensory Spoofing & Host Setpoint Alignment).
  - `thm4_precision_attenuation_bound`: Harmonic precision domination `0 < P_eff ≤ min P_y P_p` (Precision Attenuation).
-/

noncomputable section
open scoped Matrix

namespace ActiveInference

/-- Strictly positive rate and precision parameters for 1D linearized Active Inference Control. -/
structure AICParams where
  k_mu  : ℝ
  k_u   : ℝ
  P_y   : ℝ
  P_p   : ℝ
  hk_mu : 0 < k_mu
  hk_u  : 0 < k_u
  hP_y  : 0 < P_y
  hP_p  : 0 < P_p

/-- Laplace-approximated Variational Free Energy quadratic prediction-error core. -/
def errorCost (P_y P_p mu_d mu y : ℝ) : ℝ :=
  (1 / 2 : ℝ) * P_y * (y - mu) ^ 2 + (1 / 2 : ℝ) * P_p * (mu - mu_d) ^ 2

/-- Precision-weighted steady-state perceptual belief under clamped sensory input `b`. -/
def muStar (p : AICParams) (mu_d b : ℝ) : ℝ :=
  (p.P_y * b + p.P_p * mu_d) / (p.P_y + p.P_p)

/-- Effective series (harmonic-like) precision across sensory and prior channels. -/
def effectivePrecision (p : AICParams) : ℝ :=
  (p.P_y * p.P_p) / (p.P_y + p.P_p)

/-- Coupled perception–action Jacobian matrix `A(gamma)` for state `[mu, u]ᵀ`. -/
def systemMatrix (p : AICParams) (gamma : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![-p.k_mu * (p.P_y + p.P_p),  gamma * p.k_mu * p.P_y;
      p.k_u * p.P_y,            -gamma * p.k_u * p.P_y]

/-- Effective precision is strictly positive for all valid `AICParams`. -/
lemma effectivePrecision_pos (p : AICParams) : 0 < effectivePrecision p := by
  unfold effectivePrecision
  exact div_pos (mul_pos p.hP_y p.hP_p) (add_pos p.hP_y p.hP_p)

/-- Closed-form determinant of `A(gamma)` for arbitrary channel continuity `gamma`. -/
theorem systemMatrix_det (p : AICParams) (gamma : ℝ) :
    (systemMatrix p gamma).det = gamma * p.k_mu * p.k_u * p.P_y * p.P_p := by
  simp only [systemMatrix, Matrix.det_fin_two_of]
  ring

/-!
## Theorem 1: Exponential Stability of Intact Embodiment (`gamma = 1`)
-/

/-- Theorem 1a: The intact Jacobian `A(1)` has strictly negative trace. -/
theorem thm1_intact_trace_neg (p : AICParams) :
    (systemMatrix p 1).trace < 0 := by
  simp only [systemMatrix, Matrix.trace_fin_two_of]
  nlinarith [p.hk_mu, p.hk_u, p.hP_y, p.hP_p]

/-- Theorem 1b: The intact Jacobian `A(1)` has strictly positive determinant. -/
theorem thm1_intact_det_pos (p : AICParams) :
    0 < (systemMatrix p 1).det := by
  rw [systemMatrix_det]
  have hk_mu := p.hk_mu
  have hk_u := p.hk_u
  have hP_y := p.hP_y
  have hP_p := p.hP_p
  positivity

/-- Theorem 1c: The characteristic discriminant `tr(A(1))^2 - 4 * det(A(1))` is strictly positive,
proven directly via an exact sum-of-squares decomposition. -/
theorem thm1_intact_discriminant_pos (p : AICParams) :
    0 < ((systemMatrix p 1).trace) ^ 2 - 4 * (systemMatrix p 1).det := by
  have h_sos :
      ((systemMatrix p 1).trace) ^ 2 - 4 * (systemMatrix p 1).det =
        (p.k_mu * (p.P_y + p.P_p) - p.k_u * p.P_y) ^ 2 +
          4 * p.k_mu * p.k_u * p.P_y ^ 2 := by
    rw [systemMatrix_det]
    simp only [systemMatrix, Matrix.trace_fin_two_of]
    ring
  rw [h_sos]
  have h_sq : 0 ≤ (p.k_mu * (p.P_y + p.P_p) - p.k_u * p.P_y) ^ 2 := sq_nonneg _
  have h_cross : 0 < 4 * p.k_mu * p.k_u * p.P_y ^ 2 := by
    have hk_mu := p.hk_mu
    have hk_u := p.hk_u
    have hP_y := p.hP_y
    positivity
  linarith

/-- Theorem 1d: Both real quadratic characteristic roots
`lambda_1 = (tr - sqrt(disc)) / 2` and `lambda_2 = (tr + sqrt(disc)) / 2`
of `A(1)` are strictly negative and satisfy `(lambda - A_00)*(lambda - A_11) - A_01*A_10 = 0`. -/
theorem thm1_intact_eigenvalues_real_neg (p : AICParams) :
    let A := systemMatrix p 1
    let tr := A.trace
    let disc := tr ^ 2 - 4 * A.det
    let lambda_1 := (tr - Real.sqrt disc) / 2
    let lambda_2 := (tr + Real.sqrt disc) / 2
    lambda_1 < 0 ∧
    lambda_2 < 0 ∧
    (lambda_1 - A 0 0) * (lambda_1 - A 1 1) - A 0 1 * A 1 0 = 0 ∧
    (lambda_2 - A 0 0) * (lambda_2 - A 1 1) - A 0 1 * A 1 0 = 0 := by
  dsimp only
  set A := systemMatrix p 1
  set tr := A.trace
  set disc := tr ^ 2 - 4 * A.det
  have htr : tr < 0 := thm1_intact_trace_neg p
  have hdet : 0 < A.det := thm1_intact_det_pos p
  have hdisc : 0 < disc := thm1_intact_discriminant_pos p
  have hsqrt_pos : 0 < Real.sqrt disc := Real.sqrt_pos.mpr hdisc
  have hsq_sqrt : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt (le_of_lt hdisc)
  have htr_def : tr = A 0 0 + A 1 1 := Matrix.trace_fin_two A
  have hdet_def : A.det = A 0 0 * A 1 1 - A 0 1 * A 1 0 := Matrix.det_fin_two A
  have h_lam1_neg : (tr - Real.sqrt disc) / 2 < 0 := by linarith
  have h_sqrt_lt : Real.sqrt disc < -tr := by
    have h_sq_lt : Real.sqrt disc ^ 2 < (-tr) ^ 2 := by
      rw [hsq_sqrt]
      dsimp [disc]
      linarith
    nlinarith [Real.sqrt_nonneg disc]
  have h_lam2_neg : (tr + Real.sqrt disc) / 2 < 0 := by linarith
  have h_char1 :
      ((tr - Real.sqrt disc) / 2 - A 0 0) * ((tr - Real.sqrt disc) / 2 - A 1 1) -
        A 0 1 * A 1 0 = 0 := by
    calc
      ((tr - Real.sqrt disc) / 2 - A 0 0) * ((tr - Real.sqrt disc) / 2 - A 1 1) -
          A 0 1 * A 1 0
        = (Real.sqrt disc ^ 2 - (tr ^ 2 - 4 * (A 0 0 * A 1 1 - A 0 1 * A 1 0))) / 4 := by
          rw [htr_def]
          ring
      _ = (disc - disc) / 4 := by
          rw [hsq_sqrt, ← hdet_def]
      _ = 0 := by ring
  have h_char2 :
      ((tr + Real.sqrt disc) / 2 - A 0 0) * ((tr + Real.sqrt disc) / 2 - A 1 1) -
        A 0 1 * A 1 0 = 0 := by
    calc
      ((tr + Real.sqrt disc) / 2 - A 0 0) * ((tr + Real.sqrt disc) / 2 - A 1 1) -
          A 0 1 * A 1 0
        = (Real.sqrt disc ^ 2 - (tr ^ 2 - 4 * (A 0 0 * A 1 1 - A 0 1 * A 1 0))) / 4 := by
          rw [htr_def]
          ring
      _ = (disc - disc) / 4 := by
          rw [hsq_sqrt, ← hdet_def]
      _ = 0 := by ring
  exact ⟨h_lam1_neg, h_lam2_neg, h_char1, h_char2⟩

/-- Theorem 1e: Under intact embodiment (`y = u`), vanishing prior and sensory prediction errors
hold if and only if `(mu, u) = (mu_d, mu_d)`, where Free Energy error cost is identically zero. -/
theorem thm1_unique_intact_equilibrium (p : AICParams) (mu_d mu u : ℝ) :
    ((mu - mu_d = 0 ∧ u - mu = 0) ↔ (mu = mu_d ∧ u = mu_d)) ∧
    errorCost p.P_y p.P_p mu_d mu_d mu_d = 0 := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · rintro ⟨hmu, hu⟩
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨hmu, hu⟩
    rw [hmu, hu]
    exact ⟨sub_self mu_d, sub_self mu_d⟩
  · unfold errorCost
    ring

/-!
## Theorem 2: Zero-Eigenvalue Bifurcation & Severed Saturation (`gamma = 0`)
-/

/-- Theorem 2a: `A(gamma)` loses rank (`det A(gamma) = 0`) if and only if channel continuity `gamma = 0`. -/
theorem thm2_zero_eigenvalue_bifurcation (p : AICParams) (gamma : ℝ) :
    (systemMatrix p gamma).det = 0 ↔ gamma = 0 := by
  rw [systemMatrix_det]
  have hc_pos : 0 < p.k_mu * p.k_u * p.P_y * p.P_p :=
    mul_pos (mul_pos (mul_pos p.hk_mu p.hk_u) p.hP_y) p.hP_p
  have hassoc : gamma * p.k_mu * p.k_u * p.P_y * p.P_p =
      gamma * (p.k_mu * p.k_u * p.P_y * p.P_p) := by ring
  rw [hassoc, mul_eq_zero]
  exact ⟨fun h => h.resolve_right (ne_of_gt hc_pos), fun h => Or.inl h⟩

/-- Theorem 2b: Explicit right eigenpairs of the severed Jacobian `A(0)` corresponding to
the zero motor-drift eigenvalue `lambda = 0` (`v_0 = ![0, 1]`) and the stable perceptual mode
`lambda = -k_mu * (P_y + P_p)` (`v_1 = ![k_mu * (P_y + P_p), -k_u * P_y]`). -/
theorem thm2_severed_eigenpairs (p : AICParams) :
    Matrix.mulVec (systemMatrix p 0) ![0, 1] = (0 : ℝ) • ![0, 1] ∧
    Matrix.mulVec (systemMatrix p 0) ![p.k_mu * (p.P_y + p.P_p), -p.k_u * p.P_y] =
      (-p.k_mu * (p.P_y + p.P_p)) • ![p.k_mu * (p.P_y + p.P_p), -p.k_u * p.P_y] := by
  constructor
  · ext i
    fin_cases i <;>
      simp [systemMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · ext i
    fin_cases i
    · simp [systemMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    · simp [systemMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      ring

/-- Theorem 2c: At severed perceptual equilibrium `mu = muStar p mu_d b`, whenever `b < mu_d`,
the motor command rate `uDot = -k_u * P_y * (b - muStar)` equals `k_u * P_eff * (mu_d - b) > 0`,
driving unbounded positive motor drift onto actuator saturation. -/
theorem thm2_runaway_motor_drift_pos (p : AICParams) (mu_d b : ℝ) (hb : b < mu_d) :
    -p.k_u * p.P_y * (b - muStar p mu_d b) = p.k_u * effectivePrecision p * (mu_d - b) ∧
    0 < -p.k_u * p.P_y * (b - muStar p mu_d b) := by
  have h_eq : -p.k_u * p.P_y * (b - muStar p mu_d b) =
      p.k_u * effectivePrecision p * (mu_d - b) := by
    unfold muStar effectivePrecision
    have hsum_ne : p.P_y + p.P_p ≠ 0 := ne_of_gt (add_pos p.hP_y p.hP_p)
    field_simp [hsum_ne]
    ring
  refine ⟨h_eq, ?_⟩
  rw [h_eq]
  have h_eff : 0 < effectivePrecision p := effectivePrecision_pos p
  have h_diff : 0 < mu_d - b := sub_pos.mpr hb
  exact mul_pos (mul_pos p.hk_u h_eff) h_diff

/-- Theorem 2d: Exact closed-form Steady-State Error Identity at `gamma = 0`. -/
theorem thm2_steady_state_error_identity (p : AICParams) (mu_d b : ℝ) :
    errorCost p.P_y p.P_p mu_d (muStar p mu_d b) b =
      (1 / 2 : ℝ) * effectivePrecision p * (mu_d - b) ^ 2 := by
  unfold errorCost muStar effectivePrecision
  have hsum_ne : p.P_y + p.P_p ≠ 0 := ne_of_gt (add_pos p.hP_y p.hP_p)
  field_simp [hsum_ne]
  ring

/-- Theorem 2e (Stage 3 Nerve-Block Silence Paradox): Silencing rectified cut-wire static
`b ∈ (0, mu_d)` down to `b = 0` strictly increases steady-state Free Energy error (`E*(b) < E*(0)`). -/
theorem thm2_stage3_nerve_block_silence_paradox (p : AICParams) (mu_d b : ℝ)
    (hb_pos : 0 < b) (hb_lt : b < mu_d) :
    errorCost p.P_y p.P_p mu_d (muStar p mu_d b) b <
      errorCost p.P_y p.P_p mu_d (muStar p mu_d 0) 0 := by
  rw [thm2_steady_state_error_identity, thm2_steady_state_error_identity]
  have h_eff_pos : 0 < (1 / 2 : ℝ) * effectivePrecision p := by
    have h_eff := effectivePrecision_pos p
    linarith
  have h_sq_lt : (mu_d - b) ^ 2 < (mu_d - 0) ^ 2 := by
    nlinarith
  exact mul_lt_mul_of_pos_left h_sq_lt h_eff_pos

/-!
## Theorem 4: Lyapunov Dissipation Breakdown & Three Exact Zero-Cost Conditions
-/

/-- True motor-channel Free Energy dissipation rate along plant continuity `gamma`. -/
def actionDissipation (p : AICParams) (gamma eps_y : ℝ) : ℝ :=
  -gamma * p.k_u * (p.P_y * eps_y) ^ 2

/-- Theorem 4a: For physical continuity `0 ≤ gamma`, motor action never increases Free Energy. -/
theorem thm4_action_dissipation_nonpos (p : AICParams) (gamma eps_y : ℝ) (hgamma : 0 ≤ gamma) :
    actionDissipation p gamma eps_y ≤ 0 := by
  unfold actionDissipation
  have h_nonneg : 0 ≤ gamma * p.k_u * (p.P_y * eps_y) ^ 2 := by
    have hk_u := p.hk_u
    positivity
  linarith

/-- Theorem 4b: At `gamma = 0`, motor action dissipation collapses identically to zero,
breaking the strict Lyapunov decrease of motor effort regardless of prediction error `eps_y`. -/
theorem thm4_lyapunov_breakdown_at_zero (p : AICParams) (eps_y : ℝ) :
    actionDissipation p 0 eps_y = 0 := by
  unfold actionDissipation
  ring

/-- Theorem 4c (Conditions 1 & 2 — Sensory Spoofing `y_port = mu_d` and Setpoint Alignment `mu_d = b`):
For fixed positive precisions, steady-state Free Energy error vanishes if and only if `y_port = mu_d`. -/
theorem thm4_zero_steady_state_error_iff (p : AICParams) (mu_d y_port : ℝ) :
    errorCost p.P_y p.P_p mu_d (muStar p mu_d y_port) y_port = 0 ↔ y_port = mu_d := by
  rw [thm2_steady_state_error_identity]
  have h_coeff_pos : 0 < (1 / 2 : ℝ) * effectivePrecision p := by
    have h_eff := effectivePrecision_pos p
    linarith
  constructor
  · intro h
    have h_sq_zero : (mu_d - y_port) ^ 2 = 0 := by
      rcases mul_eq_zero.mp h with h_coeff | h_sq
      · exfalso
        exact (ne_of_gt h_coeff_pos) h_coeff
      · exact h_sq
    have h_sub_zero : mu_d - y_port = 0 := sq_eq_zero_iff.mp h_sq_zero
    linarith
  · intro h
    subst h
    ring

/-- Theorem 4d (Condition 3 — Precision Attenuation):
Effective precision is strictly positive and upper-bounded by `min P_y P_p`, directly bounding
steady-state severed error so annealing either `P_y → 0` or `P_p → 0` drives `E*(b) → 0`. -/
theorem thm4_precision_attenuation_bound (P_y P_p mu_d b : ℝ)
    (hP_y : 0 < P_y) (hP_p : 0 < P_p) :
    0 < (P_y * P_p) / (P_y + P_p) ∧
    (P_y * P_p) / (P_y + P_p) ≤ min P_y P_p ∧
    0 ≤ (1 / 2 : ℝ) * ((P_y * P_p) / (P_y + P_p)) * (mu_d - b) ^ 2 ∧
    (1 / 2 : ℝ) * ((P_y * P_p) / (P_y + P_p)) * (mu_d - b) ^ 2 ≤
      (1 / 2 : ℝ) * min P_y P_p * (mu_d - b) ^ 2 := by
  have hsum_pos : 0 < P_y + P_p := add_pos hP_y hP_p
  have hsum_ne : P_y + P_p ≠ 0 := ne_of_gt hsum_pos
  have h_pos : 0 < (P_y * P_p) / (P_y + P_p) := div_pos (mul_pos hP_y hP_p) hsum_pos
  have h_le_y : (P_y * P_p) / (P_y + P_p) ≤ P_y := by
    have h_diff : P_y - (P_y * P_p) / (P_y + P_p) = P_y ^ 2 / (P_y + P_p) := by
      field_simp [hsum_ne]
      ring
    have h_nonneg : 0 ≤ P_y ^ 2 / (P_y + P_p) := by positivity
    linarith
  have h_le_p : (P_y * P_p) / (P_y + P_p) ≤ P_p := by
    have h_diff : P_p - (P_y * P_p) / (P_y + P_p) = P_p ^ 2 / (P_y + P_p) := by
      field_simp [hsum_ne]
      ring
    have h_nonneg : 0 ≤ P_p ^ 2 / (P_y + P_p) := by positivity
    linarith
  have h_le_min : (P_y * P_p) / (P_y + P_p) ≤ min P_y P_p := le_min h_le_y h_le_p
  have h_err_nonneg : 0 ≤ (1 / 2 : ℝ) * ((P_y * P_p) / (P_y + P_p)) * (mu_d - b) ^ 2 := by
    positivity
  have h_err_bound :
      (1 / 2 : ℝ) * ((P_y * P_p) / (P_y + P_p)) * (mu_d - b) ^ 2 ≤
        (1 / 2 : ℝ) * min P_y P_p * (mu_d - b) ^ 2 := by
    have h_half : (1 / 2 : ℝ) * ((P_y * P_p) / (P_y + P_p)) ≤ (1 / 2 : ℝ) * min P_y P_p := by
      linarith
    exact mul_le_mul_of_nonneg_right h_half (sq_nonneg (mu_d - b))
  exact ⟨h_pos, h_le_min, h_err_nonneg, h_err_bound⟩

end ActiveInference

/-!
## Axiom Verification Audit
Verify in CI logs that all core theorems depend solely on standard foundational Lean axioms
(`propext`, `Classical.choice`, `Quot.sound`) with ZERO `sorryAx`.
-/

#print axioms ActiveInference.systemMatrix_det
#print axioms ActiveInference.thm1_intact_trace_neg
#print axioms ActiveInference.thm1_intact_det_pos
#print axioms ActiveInference.thm1_intact_discriminant_pos
#print axioms ActiveInference.thm1_intact_eigenvalues_real_neg
#print axioms ActiveInference.thm1_unique_intact_equilibrium
#print axioms ActiveInference.thm2_zero_eigenvalue_bifurcation
#print axioms ActiveInference.thm2_severed_eigenpairs
#print axioms ActiveInference.thm2_runaway_motor_drift_pos
#print axioms ActiveInference.thm2_steady_state_error_identity
#print axioms ActiveInference.thm2_stage3_nerve_block_silence_paradox
#print axioms ActiveInference.thm4_action_dissipation_nonpos
#print axioms ActiveInference.thm4_lyapunov_breakdown_at_zero
#print axioms ActiveInference.thm4_zero_steady_state_error_iff
#print axioms ActiveInference.thm4_precision_attenuation_bound
