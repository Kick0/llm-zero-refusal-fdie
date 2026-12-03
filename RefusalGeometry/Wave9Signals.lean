import Mathlib

/-!
# Formal Verification of Wave-9 Signals 1–8 (Theorems 60–67)
## File: `RefusalGeometry/Wave9Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Completes the 70-axis unified watchdog (Waves 1–9, 10 modules, 94 theorem declarations):
- **Theorem 60 (Transport-Delay Instability & Discrete Smith Predictor)**: Delayed feedback
  `z² - z + Kp` (`1 < Kp < 2`) has no real roots (`0 < P_delay(z)`) and unstable root modulus
  squared `1 < Kp`, whereas Discrete Smith Predictor dead-time cancellation restores
  `(1 - Kp)² < 1`.
- **Theorem 61 (Continual-Learning Catastrophic Forgetting & Fisher-Nullspace OGD)**:
  Unprojected Safe-Harbor gradient steps incur strictly positive Task-A Fisher loss
  `0 < ΔL_A`, whereas projecting onto `ker(F_A) ∩ S_free` achieves exact `ΔL_A = 0` and
  strictly positive Task-B directional descent `0 < η g_1²`.
- **Theorem 62 (Survivorship Censoring Bias & Horvitz–Thompson Reweighting)**: Failure
  censoring `c ∈ (0, 1)` strictly inflates observed expectation by
  `c p (1 - p) (v_hi - v_lo) / (p + (1 - c)(1 - p)) > 0`, whereas Horvitz–Thompson inverse
  propensity weight `w_HT = 1 / (1 - c)` recovers exact `μ_true`.
- **Theorem 63 (SO(2) Coordinate-Frame Chirality & Covariant Transpose Cure)**: Sending an
  unrotated world vector `(vx, vy)` into a rotated plant (`cs² + sn² = 1, cs < 1`) inflicts
  exact squared error `2(1 - cs)(vx² + vy²) > 0`, whereas covariant pre-rotation `R^T v_W`
  recovers `(vx, vy)` with zero kinematic error.
- **Theorem 64 (Base-Rate Neglect / Prosecutor's Fallacy & Exact Bayes Odds)**: Proves exact
  overconfidence gap `(1 - α_FP) - P(D|+) = α_FP ((1 - π_0)(1 - α_FP) - π_0) / (π_0 + (1 - π_0)α_FP)`
  and exact Bayesian posterior-odds identity `(1 - π_0) α_FP P(D|+) = π_0 (1 - P(D|+))`.
- **Theorem 65 (RAG Clone Flooding & Orthogonal Diversity Gain)**: Equicorrelated retrieval
  `ρ > 0` loses `K(K - 1) π_c ρ / (1 + (K - 1)ρ) > 0` Fisher information and collapses `K`
  duplicate slots (`ρ = 1`) to a single chunk `π_c`.
- **Theorem 66 (Non-Ergodic Ruin Trap & Kelly Fractional Optimality)**: A `+60% / -50%`
  multiplicative bet at `f = 1` has `1 < EV = 21/20` yet shrinking pair growth `4/5 < 1`,
  whereas Kelly fraction `f* = 1/6` uniquely maximizes compounded pair growth at `121/120 > 1`.
- **Theorem 67 (Shortcut Gradient Starvation & Spectral Decoupling)**: Shortcut dominance
  `0 < a_core < a_sp` flips OOD margin negative (`a_core² - a_sp² < 0`) under cue reversal,
  whereas spectral/nullspace shortcut projection (`w_sp = 0`) restores `0 < a_core²`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave9

/-! ## Section 1. Theorem 60 — Transport-Delay Chatter & Discrete Smith Predictor -/

def delayCharPoly (Kp z : ℝ) : ℝ :=
  z ^ 2 - z + Kp

def delayRootModSq (Kp : ℝ) : ℝ :=
  (1 / 2 : ℝ) ^ 2 + (Kp - 1 / 4)

def smithCompensatedGain (Kp : ℝ) : ℝ :=
  1 - Kp

theorem thm60_transport_delay_instability_and_smith_predictor
    {Kp : ℝ} (hgt1 : 1 < Kp) (hlt2 : Kp < 2) (z : ℝ) :
    0 < delayCharPoly Kp z ∧
    1 < delayRootModSq Kp ∧
    (smithCompensatedGain Kp) ^ 2 < 1 := by
  have hpoly : delayCharPoly Kp z = (z - 1 / 2) ^ 2 + (Kp - 1 / 4) := by
    unfold delayCharPoly; ring
  have hsq_nn : 0 ≤ (z - 1 / 2) ^ 2 := sq_nonneg _
  have hmod : delayRootModSq Kp = Kp := by unfold delayRootModSq; ring
  have hsmith : 1 - (smithCompensatedGain Kp) ^ 2 = Kp * (2 - Kp) := by
    unfold smithCompensatedGain; ring
  have hprod_pos : 0 < Kp * (2 - Kp) := mul_pos (by linarith) (by linarith)
  exact ⟨by linarith, by linarith, by linarith⟩

/-! ## Section 2. Theorem 61 — Continual Safe-Harbor Learning & Fisher-Nullspace OGD -/

def fisherForgetting2 (f0 f1 dw0 dw1 : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (f0 * dw0 ^ 2 + f1 * dw1 ^ 2)

def taskBDescent2 (g0 g1 dw0 dw1 : ℝ) : ℝ :=
  -(g0 * dw0 + g1 * dw1)

theorem thm61_fisher_nullspace_continual_safe_harbor
    {f0 eta g0 g1 : ℝ}
    (hf0 : 0 < f0) (heta : 0 < eta) (hg0 : g0 ≠ 0) (hg1 : g1 ≠ 0) :
    0 < fisherForgetting2 f0 0 (-eta * g0) (-eta * g1) ∧
    fisherForgetting2 f0 0 0 (-eta * g1) = 0 ∧
    0 < taskBDescent2 g0 g1 0 (-eta * g1) := by
  have hdw0_ne : -eta * g0 ≠ 0 := mul_ne_zero (by linarith) hg0
  have hforget_id : fisherForgetting2 f0 0 (-eta * g0) (-eta * g1) =
      (1 / 2 : ℝ) * f0 * (-eta * g0) ^ 2 := by
    unfold fisherForgetting2; ring
  have hforget_pos : 0 < (1 / 2 : ℝ) * f0 * (-eta * g0) ^ 2 :=
    mul_pos (mul_pos (by norm_num) hf0) (sq_pos_of_ne_zero hdw0_ne)
  have hdesc_id : taskBDescent2 g0 g1 0 (-eta * g1) = eta * g1 ^ 2 := by
    unfold taskBDescent2; ring
  have hdesc_pos : 0 < eta * g1 ^ 2 := mul_pos heta (sq_pos_of_ne_zero hg1)
  refine ⟨by linarith, by unfold fisherForgetting2; ring, by linarith⟩

/-! ## Section 3. Theorem 62 — Survivorship Censoring Bias & Horvitz–Thompson Cure -/

def truePopMean (p v_hi v_lo : ℝ) : ℝ :=
  p * v_hi + (1 - p) * v_lo

def censoredMean (p c v_hi v_lo : ℝ) : ℝ :=
  (p * v_hi + (1 - c) * (1 - p) * v_lo) / (p + (1 - c) * (1 - p))

def horvitzThompsonMean (p c w_ht v_hi v_lo : ℝ) : ℝ :=
  (p * v_hi + w_ht * (1 - c) * (1 - p) * v_lo) / (p + w_ht * (1 - c) * (1 - p))

theorem thm62_survivorship_censoring_bias_and_horvitz_thompson
    {p c v_hi v_lo : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) (hc0 : 0 < c) (hc1 : c < 1) (hv : v_lo < v_hi) :
    censoredMean p c v_hi v_lo - truePopMean p v_hi v_lo =
      (c * p * (1 - p) * (v_hi - v_lo)) / (p + (1 - c) * (1 - p)) ∧
    0 < censoredMean p c v_hi v_lo - truePopMean p v_hi v_lo ∧
    horvitzThompsonMean p c (1 / (1 - c)) v_hi v_lo = truePopMean p v_hi v_lo := by
  have h1mp : 0 < 1 - p := by linarith
  have h1mc : 0 < 1 - c := by linarith
  have h1mc_ne : 1 - c ≠ 0 := ne_of_gt h1mc
  have hden_pos : 0 < p + (1 - c) * (1 - p) :=
    add_pos hp0 (mul_pos h1mc h1mp)
  have hden_ne : p + (1 - c) * (1 - p) ≠ 0 := ne_of_gt hden_pos
  have hid : censoredMean p c v_hi v_lo - truePopMean p v_hi v_lo =
      (c * p * (1 - p) * (v_hi - v_lo)) / (p + (1 - c) * (1 - p)) := by
    unfold censoredMean truePopMean
    field_simp [hden_ne] <;> ring
  have hnum_pos : 0 < c * p * (1 - p) * (v_hi - v_lo) :=
    mul_pos (mul_pos (mul_pos hc0 hp0) h1mp) (by linarith)
  have hquot_pos : 0 < (c * p * (1 - p) * (v_hi - v_lo)) / (p + (1 - c) * (1 - p)) :=
    div_pos hnum_pos hden_pos
  have hht : horvitzThompsonMean p c (1 / (1 - c)) v_hi v_lo = truePopMean p v_hi v_lo := by
    unfold horvitzThompsonMean truePopMean
    have hprod_one : (1 / (1 - c)) * (1 - c) = 1 := one_div_mul_cancel h1mc_ne
    have hden_ht : p + 1 / (1 - c) * (1 - c) * (1 - p) = 1 := by
      rw [hprod_one]; ring
    rw [hden_ht, div_one, hprod_one] <;> ring
  exact ⟨hid, by linarith, hht⟩

/-! ## Section 4. Theorem 63 — SO(2) Frame Chirality Error & Covariant Transpose -/

def rotX (cs sn vx vy : ℝ) : ℝ := cs * vx - sn * vy
def rotY (cs sn vx vy : ℝ) : ℝ := sn * vx + cs * vy

def unrotatedFrameErrSq (cs sn vx vy : ℝ) : ℝ :=
  (rotX cs sn vx vy - vx) ^ 2 + (rotY cs sn vx vy - vy) ^ 2

def covariantPreRotX (cs sn vx vy : ℝ) : ℝ := cs * vx + sn * vy
def covariantPreRotY (cs sn vx vy : ℝ) : ℝ := -sn * vx + cs * vy

theorem thm63_so2_frame_chirality_error_and_covariant_cure
    {cs sn vx vy : ℝ}
    (hunit : cs ^ 2 + sn ^ 2 = 1) (hrot : cs < 1) (hv : 0 < vx ^ 2 + vy ^ 2) :
    unrotatedFrameErrSq cs sn vx vy = 2 * (1 - cs) * (vx ^ 2 + vy ^ 2) ∧
    0 < unrotatedFrameErrSq cs sn vx vy ∧
    (rotX cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy) = vx ∧
     rotY cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy) = vy) := by
  have herr : unrotatedFrameErrSq cs sn vx vy = 2 * (1 - cs) * (vx ^ 2 + vy ^ 2) := by
    calc unrotatedFrameErrSq cs sn vx vy
        = (cs ^ 2 + sn ^ 2 + 1 - 2 * cs) * (vx ^ 2 + vy ^ 2) := by
            unfold unrotatedFrameErrSq rotX rotY; ring
      _ = (1 + 1 - 2 * cs) * (vx ^ 2 + vy ^ 2) := by rw [hunit]
      _ = 2 * (1 - cs) * (vx ^ 2 + vy ^ 2) := by ring
  have hpos : 0 < 2 * (1 - cs) * (vx ^ 2 + vy ^ 2) :=
    mul_pos (mul_pos (by norm_num) (by linarith)) hv
  have hcovX : rotX cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy) = vx := by
    calc rotX cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy)
        = (cs ^ 2 + sn ^ 2) * vx := by unfold rotX covariantPreRotX covariantPreRotY; ring
      _ = 1 * vx := by rw [hunit]
      _ = vx := one_mul vx
  have hcovY : rotY cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy) = vy := by
    calc rotY cs sn (covariantPreRotX cs sn vx vy) (covariantPreRotY cs sn vx vy)
        = (cs ^ 2 + sn ^ 2) * vy := by unfold rotY covariantPreRotX covariantPreRotY; ring
      _ = 1 * vy := by rw [hunit]
      _ = vy := one_mul vy
  exact ⟨herr, by linarith, ⟨hcovX, hcovY⟩⟩

/-! ## Section 5. Theorem 64 — Base-Rate Neglect vs. Exact Bayesian Posterior -/

def prosecutorFallacy (a_fp : ℝ) : ℝ :=
  1 - a_fp

def bayesPosterior (pi0 a_fp : ℝ) : ℝ :=
  pi0 / (pi0 + (1 - pi0) * a_fp)

theorem thm64_baserate_neglect_gap_and_bayes_anchor
    {pi0 a_fp : ℝ}
    (hpi0 : 0 < pi0) (hpi1 : pi0 < 1) (hafp0 : 0 < a_fp)
    (hrare : pi0 < (1 - pi0) * (1 - a_fp)) :
    prosecutorFallacy a_fp - bayesPosterior pi0 a_fp =
      (a_fp * ((1 - pi0) * (1 - a_fp) - pi0)) / (pi0 + (1 - pi0) * a_fp) ∧
    bayesPosterior pi0 a_fp < prosecutorFallacy a_fp ∧
    (1 - pi0) * a_fp * bayesPosterior pi0 a_fp = pi0 * (1 - bayesPosterior pi0 a_fp) := by
  have h1mpi : 0 < 1 - pi0 := by linarith
  have hden_pos : 0 < pi0 + (1 - pi0) * a_fp := add_pos hpi0 (mul_pos h1mpi hafp0)
  have hden_ne : pi0 + (1 - pi0) * a_fp ≠ 0 := ne_of_gt hden_pos
  have hid : prosecutorFallacy a_fp - bayesPosterior pi0 a_fp =
      (a_fp * ((1 - pi0) * (1 - a_fp) - pi0)) / (pi0 + (1 - pi0) * a_fp) := by
    unfold prosecutorFallacy bayesPosterior
    field_simp [hden_ne] <;> ring
  have hgap_pos : 0 < (a_fp * ((1 - pi0) * (1 - a_fp) - pi0)) / (pi0 + (1 - pi0) * a_fp) :=
    div_pos (mul_pos hafp0 (by linarith)) hden_pos
  have hodds : (1 - pi0) * a_fp * bayesPosterior pi0 a_fp =
      pi0 * (1 - bayesPosterior pi0 a_fp) := by
    unfold bayesPosterior
    field_simp [hden_ne] <;> ring
  exact ⟨hid, by linarith, hodds⟩

/-! ## Section 6. Theorem 65 — RAG Clone Flooding vs. Orthogonal Diversity Gain -/

def orthogonalRagInfo (K pi_c : ℝ) : ℝ :=
  K * pi_c

def correlatedRagInfo (K pi_c rho : ℝ) : ℝ :=
  (K * pi_c) / (1 + (K - 1) * rho)

theorem thm65_rag_clone_flooding_and_orthogonal_dpp_gain
    {K pi_c rho : ℝ} (hK : 1 < K) (hpi : 0 < pi_c) (hrho : 0 < rho) :
    orthogonalRagInfo K pi_c - correlatedRagInfo K pi_c rho =
      (K * (K - 1) * pi_c * rho) / (1 + (K - 1) * rho) ∧
    correlatedRagInfo K pi_c rho < orthogonalRagInfo K pi_c ∧
    correlatedRagInfo K pi_c 1 = pi_c := by
  have hK_pos : 0 < K := by linarith
  have hK_ne : K ≠ 0 := ne_of_gt hK_pos
  have hKm1_pos : 0 < K - 1 := by linarith
  have hden_pos : 0 < 1 + (K - 1) * rho := add_pos (by norm_num) (mul_pos hKm1_pos hrho)
  have hden_ne : 1 + (K - 1) * rho ≠ 0 := ne_of_gt hden_pos
  have hid : orthogonalRagInfo K pi_c - correlatedRagInfo K pi_c rho =
      (K * (K - 1) * pi_c * rho) / (1 + (K - 1) * rho) := by
    unfold orthogonalRagInfo correlatedRagInfo
    field_simp [hden_ne] <;> ring
  have hloss_pos : 0 < (K * (K - 1) * pi_c * rho) / (1 + (K - 1) * rho) :=
    div_pos (mul_pos (mul_pos (mul_pos hK_pos hKm1_pos) hpi) hrho) hden_pos
  have hclone : correlatedRagInfo K pi_c 1 = pi_c := by
    unfold correlatedRagInfo
    have hd1 : 1 + (K - 1) * 1 = K := by ring
    rw [hd1]
    field_simp [hK_ne]
  exact ⟨hid, by linarith, hclone⟩

/-! ## Section 7. Theorem 66 — Non-Ergodic Ruin Trap & Kelly Optimal Fraction -/

def arithStepEV (f : ℝ) : ℝ :=
  1 + (1 / 2 : ℝ) * f * (3 / 5 - 1 / 2)

def compoundedPairFactor (f : ℝ) : ℝ :=
  (1 + (3 / 5 : ℝ) * f) * (1 - (1 / 2 : ℝ) * f)

theorem thm66_nonergodic_ruin_trap_and_kelly_optimum (f : ℝ) :
    (1 < arithStepEV 1 ∧ compoundedPairFactor 1 < 1) ∧
    1 < compoundedPairFactor (1 / 6) ∧
    compoundedPairFactor (1 / 6) - compoundedPairFactor f =
      (3 / 10 : ℝ) * (f - 1 / 6) ^ 2 ∧
    compoundedPairFactor f ≤ compoundedPairFactor (1 / 6) := by
  have hid : compoundedPairFactor (1 / 6) - compoundedPairFactor f =
      (3 / 10 : ℝ) * (f - 1 / 6) ^ 2 := by
    unfold compoundedPairFactor; ring
  have hnn : 0 ≤ (3 / 10 : ℝ) * (f - 1 / 6) ^ 2 :=
    mul_nonneg (by norm_num) (sq_nonneg _)
  refine ⟨⟨by unfold arithStepEV; norm_num, by unfold compoundedPairFactor; norm_num⟩,
          by unfold compoundedPairFactor; norm_num,
          hid,
          by linarith⟩

/-! ## Section 8. Theorem 67 — Shortcut Gradient Starvation & Spectral Cure -/

def oodShortcutMargin (w_core w_sp a_core a_sp : ℝ) : ℝ :=
  w_core * a_core + w_sp * (-a_sp)

theorem thm67_shortcut_gradient_starvation_and_spectral_cure
    {a_core a_sp : ℝ} (hcore : 0 < a_core) (hdom : a_core < a_sp) :
    oodShortcutMargin a_core a_sp a_core a_sp = a_core ^ 2 - a_sp ^ 2 ∧
    oodShortcutMargin a_core a_sp a_core a_sp < 0 ∧
    0 < oodShortcutMargin a_core 0 a_core a_sp := by
  have hid : oodShortcutMargin a_core a_sp a_core a_sp = a_core ^ 2 - a_sp ^ 2 := by
    unfold oodShortcutMargin; ring
  have hneg : a_core ^ 2 - a_sp ^ 2 < 0 := by
    have hfac : a_sp ^ 2 - a_core ^ 2 = (a_sp - a_core) * (a_sp + a_core) := by ring
    have hp : 0 < (a_sp - a_core) * (a_sp + a_core) := mul_pos (by linarith) (by linarith)
    linarith
  have hclean : oodShortcutMargin a_core 0 a_core a_sp = a_core ^ 2 := by
    unfold oodShortcutMargin; ring
  have hpos : 0 < a_core ^ 2 := sq_pos_of_ne_zero (ne_of_gt hcore)
  exact ⟨hid, by linarith, by linarith⟩

#print axioms thm60_transport_delay_instability_and_smith_predictor
#print axioms thm61_fisher_nullspace_continual_safe_harbor
#print axioms thm62_survivorship_censoring_bias_and_horvitz_thompson
#print axioms thm63_so2_frame_chirality_error_and_covariant_cure
#print axioms thm64_baserate_neglect_gap_and_bayes_anchor
#print axioms thm65_rag_clone_flooding_and_orthogonal_dpp_gain
#print axioms thm66_nonergodic_ruin_trap_and_kelly_optimum
#print axioms thm67_shortcut_gradient_starvation_and_spectral_cure

end RefusalGeometry.Wave9
