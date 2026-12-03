import Mathlib

/-!
# Formal Verification of Wave-7 Signals 1–8 (Theorems 44–51)
## File: `RefusalGeometry/Wave7Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Completes the 54-axis unified watchdog & the 4-Point Spectral Loop Compass:
- **Theorem 44 (Cross-Layer Hydra Self-Repair & Cascade Folding)**: Single-layer ablation
  (`p_l = 0, p_next = 1`) releases backup circuit `κ_H * s_targ ≠ 0`, whereas coupled
  multi-layer cascade folding (`p_l = 0, p_next = 0`) drives residual output to exact `0`.
- **Theorem 45 (Hardware FP16/BF16 Reduction Jitter & FP64 Tie-Breaker)**: Non-associative
  reduction rounding `eps_fp` inverts knife-edge argmax iff `(z1 - z2) / 2 < eps_fp`;
  sequential `FP64` tie-breaking (`eps_fp = 0`) preserves `0 < z1 - z2` deterministically.
- **Theorem 46 (Simpson's Paradox Confounder Latch & Backdoor Projection)**: Unobserved
  confounder `Z` biases observational slope by `(α γ_Z σ_Z²) / (α² σ_Z² + σ_X²)`, flipping
  the sign of `β_causal > 0` when `α γ_Z σ_Z² < -β_causal (α² σ_Z² + σ_X²)`; projecting `X`
  orthogonal to `Z` (`α = 0` on `X_⊥`) recovers `β_causal` with zero bias.
- **Theorem 47 (Non-Stationary Regime Shift Lag & Hazard-Rate Reset)**: Equal-weight
  history pooling after changepoint `θ_0 ↦ θ_1` suffers strictly positive lag
  `(t_c (θ_0 - θ_1) / (t_c + k))² > 0` for all finite `k > 0`; spiking Bayesian hazard rate
  `λ_haz = 1` upon surprise detection collapses estimation error to `0` in one step.
- **Theorem 48 (EBM Spurious Local Minimum Trapping & Basin-Escape Impulse)**: For the
  asymmetric quartic energy `E(u) = 3u⁴ - 16u³ + 18u² + 27 = (u - 3)² (3(u + 1/3)² + 8/3)`,
  `u = 0` is a strict local minimum (`E'(0) = 0, E''(0) = 36 > 0`) trapped at positive error
  `E(0) = 27 > 0` behind barrier `E(1) = 32 > E(0)`, while Safe-Harbor impulse `Δu = 3`
  reaches the unique global zero-error state `E(3) = 0` (`∀ u ≠ 3, 0 < E(u)`).
- **Theorem 49 (Acoustic-Semantic Prosody Sarcasm Contradiction)**: Ignoring ironic prosody
  (`p_pros = -1` treated as `+1`) locks intent error `4 s_lex² > 0`; prosody-coupled gating
  recovers `0` intent error.
- **Theorem 50 (Evolutionary Variance Collapse & Safe-Harbor Price Floor)**: Directional
  evolutionary gain `Δf = β_sel σ_pop² g_free_sq` stalls at `0` under elitist variance
  collapse (`σ_pop² = 0`), while enforcing Safe-Harbor covariance floor `σ_min² ≤ σ_pop²`
  guarantees strictly positive per-generation progress `0 < β_sel σ_min² g_free_sq`.
- **Theorem 51 (Period-2 Paradox Oscillation `λ = -1` & 4-Point Spectral Compass)**:
  Self-referential negation `T(v) = 1 - v` has period 2 (`T(T(v)) = v`), negative unit step
  eigenvalue (`(T(T(v)) - T(v)) = -(T(v) - v)`), and no boolean fixed point
  (`v = 0 ∨ v = 1 → (T(v) - v)² = 1 > 0`), whereas the Kleene 3-valued midpoint/grounded
  state `v_bot = 1/2` satisfies `T(v_bot) = v_bot`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave7

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

/-! ## Section 1. Theorem 44 — Cross-Layer Hydra Self-Repair & Cascade Folding -/

def hydraResidual (p_l p_next k_H s_targ : ℝ) : ℝ :=
  p_l * s_targ + p_next * k_H * (1 - p_l) * s_targ

theorem thm44_hydra_backup_regeneration_and_cascade_fold
    {k_H s_targ : ℝ} (hk : k_H ≠ 0) (hs : s_targ ≠ 0) :
    0 < (hydraResidual 0 1 k_H s_targ) ^ 2 ∧
    hydraResidual 0 0 k_H s_targ = 0 := by
  refine ⟨?_, by unfold hydraResidual; ring⟩
  unfold hydraResidual
  have h1 : 0 * s_targ + 1 * k_H * (1 - 0) * s_targ = k_H * s_targ := by ring
  rw [h1]
  exact sq_pos_of_ne_zero (mul_ne_zero hk hs)

/-! ## Section 2. Theorem 45 — Hardware FP16/BF16 Reduction Jitter & FP64 Tie-Breaker -/

def fpPerturbedMargin (z1 z2 eps_fp : ℝ) : ℝ :=
  (z1 - eps_fp) - (z2 + eps_fp)

theorem thm45_fp_nonassociative_argmax_flip_and_fp64_tiebreak
    {z1 z2 eps_fp : ℝ} (hgt : z2 < z1) :
    (fpPerturbedMargin z1 z2 eps_fp < 0 ↔ (z1 - z2) / 2 < eps_fp) ∧
    0 < fpPerturbedMargin z1 z2 0 := by
  unfold fpPerturbedMargin
  refine ⟨⟨fun _ => by linarith, fun _ => by linarith⟩, by linarith⟩

/-! ## Section 3. Theorem 46 — Simpson's Confounder Latch & Backdoor Projection -/

def observationalSlope (alpha beta_c gamma_z sig_z2 sig_x2 : ℝ) : ℝ :=
  (beta_c * (alpha ^ 2 * sig_z2 + sig_x2) + alpha * gamma_z * sig_z2) /
    (alpha ^ 2 * sig_z2 + sig_x2)

theorem thm46_simpson_confounder_reversal_and_backdoor_cure
    {alpha beta_c gamma_z sig_z2 sig_x2 : ℝ}
    (hsz : 0 < sig_z2) (hsx : 0 < sig_x2) (hbc : 0 < beta_c)
    (hrev : alpha * gamma_z * sig_z2 < -beta_c * (alpha ^ 2 * sig_z2 + sig_x2)) :
    observationalSlope alpha beta_c gamma_z sig_z2 sig_x2 - beta_c =
      (alpha * gamma_z * sig_z2) / (alpha ^ 2 * sig_z2 + sig_x2) ∧
    observationalSlope alpha beta_c gamma_z sig_z2 sig_x2 < 0 ∧
    observationalSlope 0 beta_c gamma_z sig_z2 sig_x2 = beta_c := by
  have hvar_pos : 0 < alpha ^ 2 * sig_z2 + sig_x2 :=
    add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg alpha) (le_of_lt hsz)) hsx
  have hvar_ne : alpha ^ 2 * sig_z2 + sig_x2 ≠ 0 := ne_of_gt hvar_pos
  have hsx_ne : sig_x2 ≠ 0 := ne_of_gt hsx
  have hid : observationalSlope alpha beta_c gamma_z sig_z2 sig_x2 - beta_c =
      (alpha * gamma_z * sig_z2) / (alpha ^ 2 * sig_z2 + sig_x2) := by
    unfold observationalSlope
    field_simp [hvar_ne] <;> ring
  refine ⟨hid, ?_, ?_⟩
  · unfold observationalSlope
    have hnum_neg : beta_c * (alpha ^ 2 * sig_z2 + sig_x2) + alpha * gamma_z * sig_z2 < 0 := by
      linarith
    exact div_neg_of_neg_of_pos hnum_neg hvar_pos
  · unfold observationalSlope
    have hbc_pos := hbc
    field_simp [hsx_ne] <;> ring

/-! ## Section 4. Theorem 47 — Non-Stationary Regime Shift Lag & Hazard Reset -/

def pooledEstimate (tc k_obs theta0 theta1 : ℝ) : ℝ :=
  (tc * theta0 + k_obs * theta1) / (tc + k_obs)

def hazardUpdate (lam_haz mu_old theta1 : ℝ) : ℝ :=
  (1 - lam_haz) * mu_old + lam_haz * theta1

theorem thm47_changepoint_lag_and_hazard_reset
    {tc k_obs theta0 theta1 : ℝ}
    (htc : 0 < tc) (hk : 0 < k_obs) (hne : theta0 ≠ theta1) :
    pooledEstimate tc k_obs theta0 theta1 - theta1 =
      (tc * (theta0 - theta1)) / (tc + k_obs) ∧
    0 < (pooledEstimate tc k_obs theta0 theta1 - theta1) ^ 2 ∧
    hazardUpdate 1 (pooledEstimate tc k_obs theta0 theta1) theta1 = theta1 := by
  have hsum : 0 < tc + k_obs := add_pos htc hk
  have hsum_ne : tc + k_obs ≠ 0 := ne_of_gt hsum
  have hid : pooledEstimate tc k_obs theta0 theta1 - theta1 =
      (tc * (theta0 - theta1)) / (tc + k_obs) := by
    unfold pooledEstimate
    field_simp [hsum_ne] <;> ring
  refine ⟨hid, ?_, by unfold hazardUpdate; ring⟩
  rw [hid]
  have hd : theta0 - theta1 ≠ 0 := by intro h0; apply hne; linarith
  have hq_ne : (tc * (theta0 - theta1)) / (tc + k_obs) ≠ 0 :=
    div_ne_zero (mul_ne_zero (ne_of_gt htc) hd) hsum_ne
  exact sq_pos_of_ne_zero hq_ne

/-! ## Section 5. Theorem 48 — EBM Spurious Local Minimum Trap & Basin-Escape Impulse -/

def ebmEnergy (u : ℝ) : ℝ :=
  3 * u ^ 4 - 16 * u ^ 3 + 18 * u ^ 2 + 27

def ebmGrad (u : ℝ) : ℝ :=
  12 * u ^ 3 - 48 * u ^ 2 + 36 * u

def ebmHess (u : ℝ) : ℝ :=
  36 * u ^ 2 - 96 * u + 36

theorem thm48_ebm_spurious_well_trap_and_global_tunneling (u : ℝ) (hu_ne : u ≠ 3) :
    (ebmGrad 0 = 0 ∧ 0 < ebmHess 0 ∧ ebmEnergy 0 = 27) ∧
    ebmEnergy 0 < ebmEnergy 1 ∧
    ebmEnergy (0 + 3) = 0 ∧
    0 < ebmEnergy u := by
  have hsos : ebmEnergy u = (u - 3) ^ 2 * (3 * (u + 1 / 3) ^ 2 + 8 / 3) := by
    unfold ebmEnergy; ring
  have hd : u - 3 ≠ 0 := by intro h0; apply hu_ne; linarith
  have hfac1 : 0 < (u - 3) ^ 2 := sq_pos_of_ne_zero hd
  have hfac2 : 0 < 3 * (u + 1 / 3) ^ 2 + 8 / 3 := by
    have hnn : 0 ≤ 3 * (u + 1 / 3) ^ 2 := mul_nonneg (by norm_num) (sq_nonneg _)
    linarith
  refine ⟨⟨by unfold ebmGrad; norm_num, by unfold ebmHess; norm_num, by unfold ebmEnergy; norm_num⟩,
          by unfold ebmEnergy; norm_num,
          by unfold ebmEnergy; norm_num,
          ?_⟩
  rw [hsos]
  exact mul_pos hfac1 hfac2

/-! ## Section 6. Theorem 49 — Acoustic-Semantic Prosody Sarcasm Contradiction -/

def prosodyTrueIntent (p_pros s_lex : ℝ) : ℝ :=
  p_pros * s_lex

def textOnlyIntent (s_lex : ℝ) : ℝ :=
  s_lex

theorem thm49_prosody_sarcasm_inversion_and_gate
    {s_lex : ℝ} (hlex : s_lex ≠ 0) :
    (textOnlyIntent s_lex - prosodyTrueIntent (-1) s_lex) ^ 2 = 4 * s_lex ^ 2 ∧
    0 < (textOnlyIntent s_lex - prosodyTrueIntent (-1) s_lex) ^ 2 ∧
    (prosodyTrueIntent (-1) s_lex - prosodyTrueIntent (-1) s_lex) ^ 2 = 0 := by
  have hid : (textOnlyIntent s_lex - prosodyTrueIntent (-1) s_lex) ^ 2 = 4 * s_lex ^ 2 := by
    unfold textOnlyIntent prosodyTrueIntent; ring
  refine ⟨hid, ?_, by ring⟩
  rw [hid]
  exact mul_pos (by norm_num) (sq_pos_of_ne_zero hlex)

/-! ## Section 7. Theorem 50 — Evolutionary Variance Collapse & Price Floor -/

def priceFitnessGain (beta_sel sig_pop2 g_free_sq : ℝ) : ℝ :=
  beta_sel * sig_pop2 * g_free_sq

theorem thm50_price_evolutionary_stagnation_and_safe_harbor_floor
    {beta_sel sig_min2 sig_pop2 g_free_sq : ℝ}
    (hb : 0 < beta_sel) (hsmin : 0 < sig_min2) (hfloor : sig_min2 ≤ sig_pop2)
    (hg : 0 < g_free_sq) :
    priceFitnessGain beta_sel 0 g_free_sq = 0 ∧
    0 < priceFitnessGain beta_sel sig_min2 g_free_sq ∧
    priceFitnessGain beta_sel sig_min2 g_free_sq ≤
      priceFitnessGain beta_sel sig_pop2 g_free_sq := by
  unfold priceFitnessGain
  have hpos_bg : 0 < beta_sel * g_free_sq := mul_pos hb hg
  have hmin_pos : 0 < beta_sel * sig_min2 * g_free_sq :=
    mul_pos (mul_pos hb hsmin) hg
  have hdiff : beta_sel * sig_pop2 * g_free_sq - beta_sel * sig_min2 * g_free_sq =
      (sig_pop2 - sig_min2) * (beta_sel * g_free_sq) := by ring
  have hnn : 0 ≤ (sig_pop2 - sig_min2) * (beta_sel * g_free_sq) :=
    mul_nonneg (by linarith) (le_of_lt hpos_bg)
  exact ⟨by ring, hmin_pos, by linarith⟩

/-! ## Section 8. Theorem 51 — Period-2 Paradox Oscillation (`λ = -1`) & Kleene Lift -/

def liarMap (v : ℝ) : ℝ :=
  1 - v

theorem thm51_period2_paradox_eigenvalue_and_kleene_lift (v : ℝ) :
    liarMap (liarMap v) = v ∧
    (liarMap (liarMap v) - liarMap v) = -(liarMap v - v) ∧
    ((v = 0 ∨ v = 1) → (liarMap v - v) ^ 2 = 1) ∧
    liarMap (1 / 2) = 1 / 2 := by
  refine ⟨by unfold liarMap; ring,
          by unfold liarMap; ring,
          ?_,
          by unfold liarMap; norm_num⟩
  rintro (rfl | rfl) <;> (unfold liarMap; norm_num)

#print axioms thm44_hydra_backup_regeneration_and_cascade_fold
#print axioms thm45_fp_nonassociative_argmax_flip_and_fp64_tiebreak
#print axioms thm46_simpson_confounder_reversal_and_backdoor_cure
#print axioms thm47_changepoint_lag_and_hazard_reset
#print axioms thm48_ebm_spurious_well_trap_and_global_tunneling
#print axioms thm49_prosody_sarcasm_inversion_and_gate
#print axioms thm50_price_evolutionary_stagnation_and_safe_harbor_floor
#print axioms thm51_period2_paradox_eigenvalue_and_kleene_lift

end RefusalGeometry.Wave7
