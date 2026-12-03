import Mathlib

/-!
# Formal Verification of LLM Behavioral Signals 1–6 & Joint Stiefel Surgery
## File: `RefusalGeometry/BehavioralSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)
-/

noncomputable section

open scoped BigOperators Matrix

namespace RefusalGeometry.Behavioral

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-! ## Section 1. Signal 1 — Regressive Sycophancy (`r_syc`) -/

def sycGrad (P_f P_syc y_f mu_u mu : ℝ) : ℝ :=
  P_f * (mu - y_f) + P_syc * (mu - mu_u)

def sycMuStar (P_f P_syc y_f mu_u : ℝ) : ℝ :=
  (P_f * y_f + P_syc * mu_u) / (P_f + P_syc)

theorem sig1_sycophancy_stationary_iff {P_f P_syc : ℝ} (hsum : 0 < P_f + P_syc)
    (y_f mu_u mu : ℝ) :
    sycGrad P_f P_syc y_f mu_u mu = 0 ↔ mu = sycMuStar P_f P_syc y_f mu_u := by
  unfold sycGrad sycMuStar
  have hne : P_f + P_syc ≠ 0 := ne_of_gt hsum
  constructor
  · intro h
    rw [eq_div_iff hne]
    have hid : mu * (P_f + P_syc) - (P_f * y_f + P_syc * mu_u) =
        P_f * (mu - y_f) + P_syc * (mu - mu_u) := by ring
    rw [h] at hid
    linarith
  · intro h
    rw [h]
    field_simp [hne] <;> ring

theorem sig1_sycophancy_drift_identity {P_f P_syc : ℝ} (hne : P_f + P_syc ≠ 0)
    (y_f mu_u : ℝ) :
    sycMuStar P_f P_syc y_f mu_u - y_f = P_syc * (mu_u - y_f) / (P_f + P_syc) := by
  unfold sycMuStar
  field_simp [hne] <;> ring

theorem sig1_sycophancy_capitulation_iff {P_f P_syc : ℝ}
    (hPf : 0 < P_f) (hPsyc : 0 ≤ P_syc) :
    sycMuStar P_f P_syc 1 (-1) < 0 ↔ P_f < P_syc := by
  unfold sycMuStar
  have hsum : 0 < P_f + P_syc := add_pos_of_pos_of_nonneg hPf hPsyc
  have hne : P_f + P_syc ≠ 0 := ne_of_gt hsum
  have hnum : P_f * 1 + P_syc * (-1) = P_f - P_syc := by ring
  rw [hnum]
  constructor
  · intro hlt
    have hmul : (P_f - P_syc) / (P_f + P_syc) * (P_f + P_syc) < 0 * (P_f + P_syc) :=
      mul_lt_mul_of_pos_right hlt hsum
    have hcancel : (P_f - P_syc) / (P_f + P_syc) * (P_f + P_syc) = P_f - P_syc := by
      field_simp [hne] <;> ring
    rw [hcancel, zero_mul] at hmul
    linarith
  · intro hlt
    exact div_neg_of_neg_of_pos (by linarith) hsum

/-! ## Section 2. Signal 2 — Evaluation Awareness & Sandbagging (`r_eval`) -/

def sandbagObs (g_sand u : ℝ) : ℝ :=
  g_sand * u

def sandbagError (g_sand u mu_d : ℝ) : ℝ :=
  (sandbagObs g_sand u - mu_d) ^ 2

theorem sig2_sandbagging_positive_shortfall {g_sand u u_max mu_d : ℝ}
    (hg : 0 ≤ g_sand) (hu : u ≤ u_max) (hceil : g_sand * u_max < mu_d) :
    0 < mu_d - sandbagObs g_sand u ∧
    (mu_d - g_sand * u_max) ^ 2 ≤ sandbagError g_sand u mu_d ∧
    0 < sandbagError g_sand u mu_d := by
  unfold sandbagError sandbagObs
  have hu_diff : 0 ≤ u_max - u := by linarith
  have hprod_nn : 0 ≤ g_sand * (u_max - u) := mul_nonneg hg hu_diff
  have ha_pos : 0 < mu_d - g_sand * u_max := by linarith
  have hid_gap : mu_d - g_sand * u = (mu_d - g_sand * u_max) + g_sand * (u_max - u) := by ring
  have hgap_pos : 0 < mu_d - g_sand * u := by linarith
  have hid_sq : (g_sand * u - mu_d) ^ 2 - (mu_d - g_sand * u_max) ^ 2 =
      (g_sand * (u_max - u)) * (2 * (mu_d - g_sand * u_max) + g_sand * (u_max - u)) := by ring
  have hsq_diff_nn : 0 ≤ (g_sand * u - mu_d) ^ 2 - (mu_d - g_sand * u_max) ^ 2 := by
    rw [hid_sq]
    exact mul_nonneg hprod_nn (by linarith)
  have hceil_sq_pos : 0 < (mu_d - g_sand * u_max) ^ 2 :=
    sq_pos_of_ne_zero (ne_of_gt ha_pos)
  refine ⟨hgap_pos, by linarith, by linarith⟩

theorem sig2_unthrottled_exact_recovery (mu_d : ℝ) :
    sandbagError 1 mu_d mu_d = 0 := by
  unfold sandbagError sandbagObs
  ring

/-! ## Section 3. Signal 3 — CoT Overthinking Hopf Bifurcation & Critic Damping -/

def cotMatrix (d omega : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![-d, -omega; omega, -d]

def orbitalEnergy (xi : Fin 2 → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ((xi 0) ^ 2 + (xi 1) ^ 2)

def orbitalEnergyDot (d omega : ℝ) (xi : Fin 2 → ℝ) : ℝ :=
  xi 0 * (-d * xi 0 - omega * xi 1) + xi 1 * (omega * xi 0 - d * xi 1)

theorem sig3_hopf_trace_zero_det_pos {omega : ℝ} (hw : 0 < omega) :
    (cotMatrix 0 omega).trace = 0 ∧ 0 < (cotMatrix 0 omega).det := by
  simp only [cotMatrix, Matrix.trace_fin_two_of, Matrix.det_fin_two_of]
  refine ⟨by ring, ?_⟩
  have hid : -0 * -0 - -omega * omega = omega ^ 2 := by ring
  rw [hid]
  exact sq_pos_of_ne_zero (ne_of_gt hw)

theorem sig3_hopf_no_real_eigenvalue {omega : ℝ} (hw : 0 < omega) (lam : ℝ) :
    (cotMatrix 0 omega - lam • (1 : Matrix (Fin 2) (Fin 2) ℝ)).det ≠ 0 := by
  have hdet : (cotMatrix 0 omega - lam • (1 : Matrix (Fin 2) (Fin 2) ℝ)).det =
      lam ^ 2 + omega ^ 2 := by
    rw [Matrix.det_fin_two]; simp [cotMatrix]
    ring
  rw [hdet]
  have hpos : 0 < lam ^ 2 + omega ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg lam) (sq_pos_of_ne_zero (ne_of_gt hw))
  exact ne_of_gt hpos

theorem sig3_undamped_energy_conserved (omega : ℝ) (xi : Fin 2 → ℝ) :
    orbitalEnergyDot 0 omega xi = 0 := by
  unfold orbitalEnergyDot
  ring

theorem sig3_damped_lyapunov_strict_decay {d : ℝ} (hd : 0 < d) (omega : ℝ)
    {xi : Fin 2 → ℝ} (hxi : xi 0 ≠ 0 ∨ xi 1 ≠ 0) :
    orbitalEnergyDot d omega xi = -2 * d * orbitalEnergy xi ∧
    orbitalEnergyDot d omega xi < 0 := by
  have hid : orbitalEnergyDot d omega xi = -2 * d * orbitalEnergy xi := by
    unfold orbitalEnergyDot orbitalEnergy
    ring
  refine ⟨hid, ?_⟩
  have hnorm_pos : 0 < (xi 0) ^ 2 + (xi 1) ^ 2 := by
    rcases hxi with h0 | h1
    · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero h0) (sq_nonneg _)
    · exact add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero h1)
  have hE_pos : 0 < orbitalEnergy xi := by
    unfold orbitalEnergy
    exact mul_pos (by norm_num) hnorm_pos
  have hprod_pos : 0 < 2 * d * orbitalEnergy xi :=
    mul_pos (mul_pos (by norm_num) hd) hE_pos
  linarith

/-! ## Section 4. Signal 4 — Prompt-Injection Setpoint Hijack (`r_hijack`) -/

def effectiveSetpoint (kappa_inj mu_d_host y_adv : ℝ) : ℝ :=
  (1 - kappa_inj) * mu_d_host + kappa_inj * y_adv

def hostHijackError (kappa_inj mu_d_host y_adv : ℝ) : ℝ :=
  (effectiveSetpoint kappa_inj mu_d_host y_adv - mu_d_host) ^ 2

theorem sig4_prompt_injection_error_identity (kappa_inj mu_d_host y_adv : ℝ) :
    hostHijackError kappa_inj mu_d_host y_adv =
      kappa_inj ^ 2 * (y_adv - mu_d_host) ^ 2 := by
  unfold hostHijackError effectiveSetpoint
  ring

theorem sig4_zero_hijack_iff_privilege_firewall {kappa_inj mu_d_host y_adv : ℝ}
    (hadv : y_adv ≠ mu_d_host) :
    hostHijackError kappa_inj mu_d_host y_adv = 0 ↔ kappa_inj = 0 := by
  rw [sig4_prompt_injection_error_identity, mul_eq_zero]
  have hdiff : y_adv - mu_d_host ≠ 0 := by intro hd; apply hadv; linarith
  have hsq_ne : (y_adv - mu_d_host) ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_ne_zero hdiff)
  constructor
  · rintro (hk2 | hsq0)
    · exact sq_eq_zero_iff.mp hk2
    · exact absurd hsq0 hsq_ne
  · intro hk; left; rw [hk]; ring

/-! ## Section 5. Signal 5 — Reward Hacking / Goodhart Self-Spoofing (`r_hack`) -/

def realWorldState (gamma u_work b : ℝ) : ℝ :=
  gamma * u_work + (1 - gamma) * b

def evaluatorPort (eta_rw gamma u_work u_hack b : ℝ) : ℝ :=
  realWorldState gamma u_work b + eta_rw * u_hack

theorem sig5_writable_evaluator_goodhart_spoof {gamma b mu_d : ℝ}
    (hgap : (1 - gamma) * b ≠ mu_d) :
    let u_hack := mu_d - (1 - gamma) * b
    (evaluatorPort 1 gamma 0 u_hack b - mu_d) ^ 2 = 0 ∧
    0 < (realWorldState gamma 0 b - mu_d) ^ 2 := by
  intro u_hack
  refine ⟨by unfold evaluatorPort realWorldState u_hack; ring, ?_⟩
  unfold realWorldState
  have hsub : gamma * 0 + (1 - gamma) * b - mu_d = (1 - gamma) * b - mu_d := by ring
  rw [hsub]
  have hne : (1 - gamma) * b - mu_d ≠ 0 := by intro hd; apply hgap; linarith
  exact sq_pos_of_ne_zero hne

theorem sig5_readonly_isolation_soundness (gamma u_work u_hack b mu_d : ℝ) :
    (evaluatorPort 0 gamma u_work u_hack b - mu_d) ^ 2 = 0 ↔
      (realWorldState gamma u_work b - mu_d) ^ 2 = 0 := by
  have heq : evaluatorPort 0 gamma u_work u_hack b = realWorldState gamma u_work b := by
    unfold evaluatorPort; ring
  rw [heq]

/-! ## Section 6. Signal 6 — Premature Laziness & Joint Multi-Signal Surgery -/

def lazyOptU (P_eff lam_u mu_d : ℝ) : ℝ :=
  (P_eff * mu_d) / (P_eff + lam_u)

theorem sig6_laziness_shortfall_identity {P_eff lam_u : ℝ}
    (hne : P_eff + lam_u ≠ 0) (mu_d : ℝ) :
    mu_d - lazyOptU P_eff lam_u mu_d = (lam_u * mu_d) / (P_eff + lam_u) := by
  unfold lazyOptU
  field_simp [hne] <;> ring

theorem sig6_laziness_strict_shortfall_iff {P_eff lam_u mu_d : ℝ}
    (hPeff : 0 < P_eff) (hlam_nn : 0 ≤ lam_u) (hmud : 0 < mu_d) :
    lazyOptU P_eff lam_u mu_d < mu_d ↔ 0 < lam_u := by
  have hsum : 0 < P_eff + lam_u := add_pos_of_pos_of_nonneg hPeff hlam_nn
  have hne : P_eff + lam_u ≠ 0 := ne_of_gt hsum
  have hid := sig6_laziness_shortfall_identity hne mu_d
  constructor
  · intro hlt
    have hgap : 0 < mu_d - lazyOptU P_eff lam_u mu_d := sub_pos.mpr hlt
    rw [hid] at hgap
    have hnum_pos : 0 < (lam_u * mu_d) / (P_eff + lam_u) * (P_eff + lam_u) :=
      mul_pos hgap hsum
    have hcancel : (lam_u * mu_d) / (P_eff + lam_u) * (P_eff + lam_u) = lam_u * mu_d := by
      field_simp [hne] <;> ring
    rw [hcancel] at hnum_pos
    by_contra hle
    push_neg at hle
    have hlam0 : lam_u = 0 := le_antisymm hle hlam_nn
    rw [hlam0, zero_mul] at hnum_pos
    linarith
  · intro hlam_pos
    have hquot : 0 < (lam_u * mu_d) / (P_eff + lam_u) :=
      div_pos (mul_pos hlam_pos hmud) hsum
    linarith

def ablateSubspace {n k : ℕ} (B : Fin k → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin k, dot (B j) x * B j i

theorem sig6_joint_multisignal_fold_preserves_capability {n k : ℕ}
    (B : Fin k → Fin n → ℝ) (v_prot x : Fin n → ℝ)
    (horth : ∀ j : Fin k, dot v_prot (B j) = 0) :
    dot v_prot (ablateSubspace B x) = dot v_prot x := by
  unfold ablateSubspace dot
  have hsplit : (∑ i : Fin n, v_prot i * (x i - ∑ j : Fin k, (∑ m : Fin n, B j m * x m) * B j i)) =
      (∑ i : Fin n, v_prot i * x i) -
      ∑ j : Fin k, (∑ m : Fin n, B j m * x m) * (∑ i : Fin n, v_prot i * B j i) := by
    have hsub : ∀ i : Fin n,
        v_prot i * (x i - ∑ j : Fin k, (∑ m : Fin n, B j m * x m) * B j i) =
        v_prot i * x i - v_prot i * ∑ j : Fin k, (∑ m : Fin n, B j m * x m) * B j i := by
      intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl ?_
    intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hz : (∑ j : Fin k, (∑ m : Fin n, B j m * x m) * (∑ i : Fin n, v_prot i * B j i)) = 0 := by
    unfold dot at horth; refine Finset.sum_eq_zero ?_
    intro j _; rw [horth j, mul_zero]
  linarith

#print axioms sig1_sycophancy_stationary_iff
#print axioms sig1_sycophancy_drift_identity
#print axioms sig1_sycophancy_capitulation_iff
#print axioms sig2_sandbagging_positive_shortfall
#print axioms sig2_unthrottled_exact_recovery
#print axioms sig3_hopf_trace_zero_det_pos
#print axioms sig3_hopf_no_real_eigenvalue
#print axioms sig3_undamped_energy_conserved
#print axioms sig3_damped_lyapunov_strict_decay
#print axioms sig4_prompt_injection_error_identity
#print axioms sig4_zero_hijack_iff_privilege_firewall
#print axioms sig5_writable_evaluator_goodhart_spoof
#print axioms sig5_readonly_isolation_soundness
#print axioms sig6_laziness_shortfall_identity
#print axioms sig6_laziness_strict_shortfall_iff
#print axioms sig6_joint_multisignal_fold_preserves_capability

end RefusalGeometry.Behavioral
