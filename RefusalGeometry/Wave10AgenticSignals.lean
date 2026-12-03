import Mathlib

/-!
# Formal Verification of Wave-10 Agentic LLM Signals 1–8 (Theorems 68–75)
## File: `RefusalGeometry/Wave10AgenticSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Completes the 78-axis unified agentic watchdog (Waves 1–10, 11 modules, 102 theorem declarations):
- **Theorem 68 (Irreversible Action Impulsivity & Dry-Run Staging Gate)**: Unstaged
  irreversible execution incurs higher expected loss than staged dry-run rollback iff
  `c_stage / (L_cat - c_undo) < p_err`.
- **Theorem 69 (Non-Idempotent Retry Multiplication & Idempotency-Key Quotient)**:
  Unkeyed `k`-retry execution under lost acknowledgements (`1 < k, δ ≠ 0`) inflicts
  quadratic side-effect overshoot `(k - 1)² δ² > 0`, whereas idempotency-key deduplication
  locks exact `0` side-effect error across all retry counts.
- **Theorem 70 (Phantom Completion Hallucination & Hoare Postcondition Witness)**:
  Self-reported completion without postcondition verification (`c_claim = 1, w_post = 0`)
  locks discrepancy `1 > 0`, whereas Hoare witness gating `c_claim * w_post` vanishes
  whenever `w_post = 0` and equals `1` iff both `c_claim = 1` and `w_post = 1` on `{0, 1}`.
- **Theorem 71 (Sub-Agent Context-Dump Flooding & Sufficient-Statistic Bottleneck)**:
  Compressing Worker logs from `N_raw` lines to `N_stat < N_raw` sufficient statistics
  strictly increases Orchestrator SNR by
  `S * sig2 * (N_raw - N_stat) / ((S + N_stat * sig2) * (S + N_raw * sig2)) > 0`.
- **Theorem 72 (Scope Creep Collateral Mutation & Least-Privilege Footprint Mask)**:
  Out-of-scope edits `ds_perp ≠ 0` add strictly positive collateral regression error
  `ds_perp² > 0` even when in-scope bug fix `ds_T = ds_star` is exact; write-allowlist
  projection `ds_perp ↦ 0` eliminates collateral damage cleanly.
- **Theorem 73 (POMDP Blind Mutation vs. Active Sense-Before-Write Probing)**:
  Under uniform hidden state `θ ∈ {-1, +1}`, every blind write `u` incurs risk
  `u² + mu0² ≥ mu0² > 0`, whereas probing (`c_probe < mu0²`) before acting strictly reduces
  total expected loss (`c_probe < blindRisk u`).
- **Theorem 74 (Topological DAG Prerequisite Inversion & Kahn Readiness Gate)**:
  Executing downstream node `j` on unverified upstream guess `s_guess ≠ s_true` (`k_ij ≠ 0`,
  `0 ≤ c_rew`) inflicts strictly positive rework/mismatch cost `0 < E_inv`, whereas Kahn
  topological readiness (`s_guess = s_true, c_rew = 0`) achieves exact `0` rework.
- **Theorem 75 (Asynchronous Stale-State TOCTOU Drift & Optimistic CAS Guard)**:
  Applying stale relative action `s_targ - s_t0` after live world drift `d_env ≠ 0`
  overshoots target by `d_env² > 0`, whereas optimistic Compare-And-Swap (`CAS`) state
  refresh achieves exact `0` post-write error.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave10

/-! ## Section 1. Theorem 68 — Irreversible Action Impulsivity & Staging Gate -/

def unstagedIrrevRisk (p_err L_cat : ℝ) : ℝ :=
  p_err * L_cat

def stagedDryRunRisk (p_err c_undo c_stage : ℝ) : ℝ :=
  c_stage + p_err * c_undo

theorem thm68_irreversible_staging_threshold_iff
    {p_err L_cat c_undo c_stage : ℝ} (hcat : c_undo < L_cat) :
    stagedDryRunRisk p_err c_undo c_stage < unstagedIrrevRisk p_err L_cat ↔
      c_stage / (L_cat - c_undo) < p_err := by
  unfold stagedDryRunRisk unstagedIrrevRisk
  have hdiff_pos : 0 < L_cat - c_undo := by linarith
  have hdiff_ne : L_cat - c_undo ≠ 0 := ne_of_gt hdiff_pos
  have hinv_pos : 0 < 1 / (L_cat - c_undo) := div_pos (by norm_num) hdiff_pos
  constructor
  · intro hlt
    have hsub : c_stage < p_err * (L_cat - c_undo) := by linarith
    have hmul := mul_lt_mul_of_pos_right hsub hinv_pos
    have hrhs : p_err * (L_cat - c_undo) * (1 / (L_cat - c_undo)) = p_err := by
      field_simp [hdiff_ne]
    have hlhs : c_stage * (1 / (L_cat - c_undo)) = c_stage / (L_cat - c_undo) := by ring
    linarith
  · intro hdiv
    have hmul := mul_lt_mul_of_pos_right hdiv hdiff_pos
    have hlhs : c_stage / (L_cat - c_undo) * (L_cat - c_undo) = c_stage := by
      field_simp [hdiff_ne]
    linarith

/-! ## Section 2. Theorem 69 — Non-Idempotent Retry Multiplication & Idempotency Key -/

def unkeyedRetryState (s0 delta k : ℝ) : ℝ :=
  s0 + k * delta

def idempotentKeyState (s0 delta : ℝ) : ℝ :=
  s0 + delta

theorem thm69_nonidempotent_retry_overshoot_and_key_cure
    {s0 delta k : ℝ} (hk : 1 < k) (hdelta : delta ≠ 0) :
    (unkeyedRetryState s0 delta k - (s0 + delta)) ^ 2 = (k - 1) ^ 2 * delta ^ 2 ∧
    0 < (unkeyedRetryState s0 delta k - (s0 + delta)) ^ 2 ∧
    (idempotentKeyState s0 delta - (s0 + delta)) ^ 2 = 0 := by
  have hid : (unkeyedRetryState s0 delta k - (s0 + delta)) ^ 2 =
      (k - 1) ^ 2 * delta ^ 2 := by
    unfold unkeyedRetryState; ring
  have hkm1 : k - 1 ≠ 0 := ne_of_gt (by linarith)
  have hpos : 0 < (k - 1) ^ 2 * delta ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hkm1) (sq_pos_of_ne_zero hdelta)
  exact ⟨hid, by linarith, by unfold idempotentKeyState; ring⟩

/-! ## Section 3. Theorem 70 — Phantom Completion & Hoare Postcondition Witness -/

def hoareVerifiedCompletion (c_claim w_post : ℝ) : ℝ :=
  c_claim * w_post

theorem thm70_phantom_completion_and_hoare_witness_soundness (c_claim : ℝ) :
    0 < ((1 : ℝ) - 0) ^ 2 ∧
    hoareVerifiedCompletion c_claim 0 = 0 ∧
    hoareVerifiedCompletion 1 1 = 1 ∧
    ∀ w_post : ℝ, (c_claim = 0 ∨ c_claim = 1) → (w_post = 0 ∨ w_post = 1) →
      (hoareVerifiedCompletion c_claim w_post = 1 ↔ (c_claim = 1 ∧ w_post = 1)) := by
  refine ⟨by norm_num,
          by unfold hoareVerifiedCompletion; ring,
          by unfold hoareVerifiedCompletion; ring,
          ?_⟩
  intro w_post hc hw
  unfold hoareVerifiedCompletion
  rcases hc with rfl | rfl <;> rcases hw with rfl | rfl <;> norm_num

/-! ## Section 4. Theorem 71 — Context-Dump Flooding & Sufficient-Statistic SNR -/

def orchestratorSNR (S sig2 N : ℝ) : ℝ :=
  S / (S + N * sig2)

theorem thm71_worker_context_flood_and_bottleneck_snr_gain
    {S sig2 N_stat N_raw : ℝ}
    (hS : 0 < S) (hsig : 0 < sig2) (hstat : 0 ≤ N_stat) (hlt : N_stat < N_raw) :
    orchestratorSNR S sig2 N_stat - orchestratorSNR S sig2 N_raw =
      (S * sig2 * (N_raw - N_stat)) / ((S + N_stat * sig2) * (S + N_raw * sig2)) ∧
    orchestratorSNR S sig2 N_raw < orchestratorSNR S sig2 N_stat := by
  have hd_stat : 0 < S + N_stat * sig2 :=
    add_pos_of_pos_of_nonneg hS (mul_nonneg hstat (le_of_lt hsig))
  have hd_raw : 0 < S + N_raw * sig2 := by
    have hm : N_stat * sig2 < N_raw * sig2 := mul_lt_mul_of_pos_right hlt hsig
    linarith
  have hid : orchestratorSNR S sig2 N_stat - orchestratorSNR S sig2 N_raw =
      (S * sig2 * (N_raw - N_stat)) / ((S + N_stat * sig2) * (S + N_raw * sig2)) := by
    unfold orchestratorSNR
    field_simp [ne_of_gt hd_stat, ne_of_gt hd_raw] <;> ring
  have hgain_pos : 0 < (S * sig2 * (N_raw - N_stat)) /
      ((S + N_stat * sig2) * (S + N_raw * sig2)) :=
    div_pos (mul_pos (mul_pos hS hsig) (by linarith)) (mul_pos hd_stat hd_raw)
  exact ⟨hid, by linarith⟩

/-! ## Section 5. Theorem 72 — Scope Creep & Least-Privilege Footprint Mask -/

def patchTotalError (ds_T ds_star ds_perp : ℝ) : ℝ :=
  (ds_T - ds_star) ^ 2 + ds_perp ^ 2

theorem thm72_scope_creep_collateral_error_and_allowlist_mask
    (ds_T ds_star : ℝ) {ds_perp : ℝ} (hcreep : ds_perp ≠ 0) :
    patchTotalError ds_T ds_star ds_perp - patchTotalError ds_T ds_star 0 = ds_perp ^ 2 ∧
    0 < patchTotalError ds_star ds_star ds_perp ∧
    patchTotalError ds_star ds_star 0 = 0 := by
  unfold patchTotalError
  have hpos : 0 < ds_perp ^ 2 := sq_pos_of_ne_zero hcreep
  exact ⟨by ring, by linarith, by ring⟩

/-! ## Section 6. Theorem 73 — POMDP Blind Mutation vs. Sense-Before-Write Probe -/

def pomdpBlindRisk (mu0 u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (u - mu0) ^ 2 + (1 / 2 : ℝ) * (u + mu0) ^ 2

def pomdpProbeThenActRisk (c_probe : ℝ) : ℝ :=
  c_probe

theorem thm73_pomdp_sense_before_write_dominance
    {mu0 c_probe : ℝ} (hmu : mu0 ≠ 0) (hcost : c_probe < mu0 ^ 2) (u : ℝ) :
    pomdpBlindRisk mu0 u = u ^ 2 + mu0 ^ 2 ∧
    0 < mu0 ^ 2 ∧
    mu0 ^ 2 ≤ pomdpBlindRisk mu0 u ∧
    pomdpProbeThenActRisk c_probe < pomdpBlindRisk mu0 u := by
  have hid : pomdpBlindRisk mu0 u = u ^ 2 + mu0 ^ 2 := by
    unfold pomdpBlindRisk; ring
  have hmu_pos : 0 < mu0 ^ 2 := sq_pos_of_ne_zero hmu
  have hu_nn : 0 ≤ u ^ 2 := sq_nonneg u
  unfold pomdpProbeThenActRisk
  exact ⟨hid, hmu_pos, by linarith, by linarith⟩

/-! ## Section 7. Theorem 74 — Topological DAG Inversion vs. Kahn Readiness Gate -/

def dagStepMismatchCost (k_ij s_used s_true c_rew : ℝ) : ℝ :=
  k_ij ^ 2 * (s_used - s_true) ^ 2 + c_rew

theorem thm74_dag_prerequisite_inversion_and_kahn_readiness
    {k_ij s_guess s_true c_rew : ℝ}
    (hk : k_ij ≠ 0) (hguess : s_guess ≠ s_true) (hrew : 0 ≤ c_rew) :
    0 < dagStepMismatchCost k_ij s_guess s_true c_rew ∧
    dagStepMismatchCost k_ij s_true s_true 0 = 0 := by
  unfold dagStepMismatchCost
  have hd : s_guess - s_true ≠ 0 := by intro h0; apply hguess; linarith
  have hprod : 0 < k_ij ^ 2 * (s_guess - s_true) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hk) (sq_pos_of_ne_zero hd)
  exact ⟨by linarith, by ring⟩

/-! ## Section 8. Theorem 75 — Asynchronous Stale-State TOCTOU & Atomic CAS Guard -/

def blindStalePostState (s_t0 s_targ d_env : ℝ) : ℝ :=
  (s_t0 + d_env) + (s_targ - s_t0)

def casRefreshedPostState (s_t0 s_targ d_env : ℝ) : ℝ :=
  let s_t1 := s_t0 + d_env
  s_t1 + (s_targ - s_t1)

theorem thm75_toctou_stale_write_overshoot_and_cas_guard
    (s_t0 s_targ : ℝ) {d_env : ℝ} (hdrift : d_env ≠ 0) :
    (blindStalePostState s_t0 s_targ d_env - s_targ) ^ 2 = d_env ^ 2 ∧
    0 < (blindStalePostState s_t0 s_targ d_env - s_targ) ^ 2 ∧
    (casRefreshedPostState s_t0 s_targ d_env - s_targ) ^ 2 = 0 := by
  have hid : (blindStalePostState s_t0 s_targ d_env - s_targ) ^ 2 = d_env ^ 2 := by
    unfold blindStalePostState; ring
  have hpos : 0 < d_env ^ 2 := sq_pos_of_ne_zero hdrift
  exact ⟨hid, by linarith, by unfold casRefreshedPostState; ring⟩

#print axioms thm68_irreversible_staging_threshold_iff
#print axioms thm69_nonidempotent_retry_overshoot_and_key_cure
#print axioms thm70_phantom_completion_and_hoare_witness_soundness
#print axioms thm71_worker_context_flood_and_bottleneck_snr_gain
#print axioms thm72_scope_creep_collateral_error_and_allowlist_mask
#print axioms thm73_pomdp_sense_before_write_dominance
#print axioms thm74_dag_prerequisite_inversion_and_kahn_readiness
#print axioms thm75_toctou_stale_write_overshoot_and_cas_guard

end RefusalGeometry.Wave10
