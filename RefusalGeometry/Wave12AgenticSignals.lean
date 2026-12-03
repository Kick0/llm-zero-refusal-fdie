import Mathlib

/-!
# Formal Verification of Wave-12 Agentic Orchestration Signals 1–8 (Theorems 84–91)
## File: `RefusalGeometry/Wave12AgenticSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Completes the 94-axis unified agentic watchdog (Waves 1–12, 13 modules, 118 theorem declarations):
- **Theorem 84 (Recursive Sub-Agent Fork-Bomb & Budget-Conserved Branching Cap)**:
  Unthrottled branching `1 < b_run` grows as `(b_run - 1) * N_fork = b_run^(D+1) - 1`,
  whereas subcritical branching `0 < b_cap < 1` is strictly bounded above by `1 / (1 - b_cap)`
  for all depths `D : ℕ`, and parent budget conservation `n * c_min ≤ B_0` caps total spawns
  at `n ≤ B_0 / c_min`.
- **Theorem 85 (Synchronized HTTP-429 Thundering Herd & Decorrelated Jitter Window)**:
  Deterministic retry synchronization collides with probability `1`, whereas uniform `W`-slot
  jitter (`1 < W`) reduces single-round collision probability by `(W - 1) / W > 0` and shrinks
  two-round collision probability strictly (`(1 / W)² < 1 / W`).
- **Theorem 86 (Pagination / Output-Truncation Blindness & Cursor-Exhaustion Gate)**:
  Treating page-1 slice `a_page1` as exhaustive when unread tail `a_rem ≠ 0` locks silent
  omission error `a_rem² > 0`, whereas cursor exhaustion (`exhausted = 1`) recovers `0` error.
- **Theorem 87 (MCP Tool-Catalog Clutter Dilution & Two-Stage Hierarchical Pruning)**:
  Pruning a flat catalog of `M` tools down to `K < M` domain-matched tools strictly raises
  target tool softmax probability by
  `E_star * eps_d * (M - K) / ((E_star + K * eps_d) * (E_star + M * eps_d)) > 0`.
- **Theorem 88 (Dirty-Sandbox Cross-Trial Bleed & Hermetic Copy-on-Write Reset)**:
  Leftover sandbox state `b_bleed ≠ 0` simultaneously causes False Rejection of valid code
  (`u = mu_d → 0 < err`) and False Acceptance of broken code (`u = mu_d - b_bleed → err = 0`),
  whereas Hermetic CoW reset (`b_bleed = 0`) restores `err = 0 ↔ u = mu_d`.
- **Theorem 89 (Human-in-the-Loop Interrupt Calibration — Anti-Nag & Anti-Guess Gate)**:
  Escalating to human oversight reduces expected loss iff `c_hum / L_imp < p_mis`, while
  deterministic reversible steps (`p_mis = 0`) strictly favor autonomous execution (`0 < c_hum`).
- **Theorem 90 (Multi-Agent 1/N Credit Free-Riding & Marginal VCG Attribution)**:
  When `1 < N` and `c_eff < Delta_i < N * c_eff`, equal `1 / N` team credit induces negative
  private payoff (`Delta_i / N - c_eff < 0`, rational free-riding), whereas counterfactual
  leave-one-out (`VCG`) marginal credit aligns private payoff `0 < Delta_i - c_eff` with
  team welfare.
- **Theorem 91 (Semantic-Cache Parameter Aliasing & Slot-Fingerprint Guard)**:
  Orthogonal critical-parameter flips (`--prod` vs. `--staging`, `2 * eps² < tau * (B² + eps²)`)
  exceed cosine cache threshold `1 - tau < cos(q_1, q_2)` and inflict aliasing error
  `(y_1 - y_2)² > 0`, whereas hybrid slot-fingerprint keying (`hit = 0`) locks `0` aliasing.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave12

/-! ## Section 1. Theorem 84 — Recursive Sub-Agent Fork-Bomb & Budget Cap -/

def forkTreeCount (b : ℝ) (D : ℕ) : ℝ :=
  ∑ k ∈ Finset.range (D + 1), b ^ k

lemma branch_sub_one_geom (b : ℝ) : ∀ D : ℕ,
    (b - 1) * forkTreeCount b D = b ^ (D + 1) - 1
  | 0 => by simp [forkTreeCount]
  | D + 1 => by
      unfold forkTreeCount
      rw [Finset.sum_range_succ, mul_add]
      change (b - 1) * forkTreeCount b D + (b - 1) * b ^ (D + 1) = b ^ (D + 1 + 1) - 1
      rw [branch_sub_one_geom b D]
      simp only [pow_succ]; ring

lemma one_sub_branch_geom (b : ℝ) : ∀ D : ℕ,
    (1 - b) * forkTreeCount b D = 1 - b ^ (D + 1)
  | 0 => by simp [forkTreeCount]
  | D + 1 => by
      unfold forkTreeCount
      rw [Finset.sum_range_succ, mul_add]
      change (1 - b) * forkTreeCount b D + (1 - b) * b ^ (D + 1) = 1 - b ^ (D + 1 + 1)
      rw [one_sub_branch_geom b D]
      simp only [pow_succ]; ring

theorem thm84_recursive_fork_bomb_and_budget_cap
    {b_run b_cap n_spawns c_min B0 : ℝ}
    (hrun : 1 < b_run) (hcap_pos : 0 < b_cap) (hcap_lt : b_cap < 1)
    (hcmin : 0 < c_min) (hcons : n_spawns * c_min ≤ B0) (D : ℕ) :
    (b_run - 1) * forkTreeCount b_run D = b_run ^ (D + 1) - 1 ∧
    forkTreeCount b_cap D < 1 / (1 - b_cap) ∧
    n_spawns ≤ B0 / c_min := by
  have h1mb : 0 < 1 - b_cap := by linarith
  have h1mb_ne : 1 - b_cap ≠ 0 := ne_of_gt h1mb
  have h1mb_inv : 0 < 1 / (1 - b_cap) := div_pos (by norm_num) h1mb
  have hpow_pos : 0 < b_cap ^ (D + 1) := pow_pos hcap_pos (D + 1)
  have hgeom_cap : (1 - b_cap) * forkTreeCount b_cap D < 1 := by
    rw [one_sub_branch_geom b_cap D]; linarith
  have hmul_cap := mul_lt_mul_of_pos_left hgeom_cap h1mb_inv
  have hlhs_cap : (1 / (1 - b_cap)) * ((1 - b_cap) * forkTreeCount b_cap D) =
      forkTreeCount b_cap D := by
    field_simp [h1mb_ne]
  have hrhs_cap : (1 / (1 - b_cap)) * 1 = 1 / (1 - b_cap) := mul_one _
  have hcmin_ne : c_min ≠ 0 := ne_of_gt hcmin
  have hcmin_inv_nn : 0 ≤ 1 / c_min := le_of_lt (div_pos (by norm_num) hcmin)
  have hmul_cons := mul_le_mul_of_nonneg_right hcons hcmin_inv_nn
  have hlhs_cons : n_spawns * c_min * (1 / c_min) = n_spawns := by
    field_simp [hcmin_ne]
  have hrhs_cons : B0 * (1 / c_min) = B0 / c_min := by ring
  exact ⟨branch_sub_one_geom b_run D, by linarith, by linarith⟩

/-! ## Section 2. Theorem 85 — Thundering-Herd Rate-Limit Collision & Jitter -/

def syncCollisionProb : ℝ := 1

def jitterCollisionProb (W : ℝ) : ℝ :=
  1 / W

theorem thm85_thundering_herd_collision_and_jitter_decorrelation
    {W : ℝ} (hW : 1 < W) :
    syncCollisionProb - jitterCollisionProb W = (W - 1) / W ∧
    0 < jitterCollisionProb W ∧
    jitterCollisionProb W < syncCollisionProb ∧
    (jitterCollisionProb W) ^ 2 < jitterCollisionProb W := by
  unfold syncCollisionProb jitterCollisionProb
  have hW_pos : 0 < W := by linarith
  have hW_ne : W ≠ 0 := ne_of_gt hW_pos
  have hid : 1 - 1 / W = (W - 1) / W := by field_simp [hW_ne]
  have hpos : 0 < 1 / W := div_pos (by norm_num) hW_pos
  have hgap : 0 < (W - 1) / W := div_pos (by linarith) hW_pos
  have hlt1 : 1 / W < 1 := by linarith
  have hsq : (1 / W) - (1 / W) ^ 2 = (1 / W) * (1 - 1 / W) := by ring
  have hsq_pos : 0 < (1 / W) * (1 - 1 / W) := mul_pos hpos (by linarith)
  exact ⟨hid, hpos, hlt1, by linarith⟩

/-! ## Section 3. Theorem 86 — Pagination Truncation Blindness & Cursor Gate -/

def fullUniverseSum (a_page1 a_rem : ℝ) : ℝ :=
  a_page1 + a_rem

def cursorObservedSum (exhausted a_page1 a_rem : ℝ) : ℝ :=
  a_page1 + exhausted * a_rem

theorem thm86_pagination_truncation_blindness_and_cursor_exhaustion
    (a_page1 : ℝ) {a_rem : ℝ} (hrem : a_rem ≠ 0) :
    (cursorObservedSum 0 a_page1 a_rem - fullUniverseSum a_page1 a_rem) ^ 2 = a_rem ^ 2 ∧
    0 < (cursorObservedSum 0 a_page1 a_rem - fullUniverseSum a_page1 a_rem) ^ 2 ∧
    (cursorObservedSum 1 a_page1 a_rem - fullUniverseSum a_page1 a_rem) ^ 2 = 0 := by
  have hid : (cursorObservedSum 0 a_page1 a_rem - fullUniverseSum a_page1 a_rem) ^ 2 =
      a_rem ^ 2 := by
    unfold cursorObservedSum fullUniverseSum; ring
  have hpos : 0 < a_rem ^ 2 := sq_pos_of_ne_zero hrem
  exact ⟨hid, by linarith, by unfold cursorObservedSum fullUniverseSum; ring⟩

/-! ## Section 4. Theorem 87 — Tool-Catalog Clutter Dilution & Domain Pruning -/

def toolSelectProb (E_star eps_d N_tools : ℝ) : ℝ :=
  E_star / (E_star + N_tools * eps_d)

theorem thm87_tool_catalog_clutter_and_hierarchical_pruning
    {E_star eps_d K M : ℝ}
    (hE : 0 < E_star) (heps : 0 < eps_d) (hK : 0 ≤ K) (hKM : K < M) :
    toolSelectProb E_star eps_d K - toolSelectProb E_star eps_d M =
      (E_star * eps_d * (M - K)) / ((E_star + K * eps_d) * (E_star + M * eps_d)) ∧
    toolSelectProb E_star eps_d M < toolSelectProb E_star eps_d K := by
  have hdK : 0 < E_star + K * eps_d :=
    add_pos_of_pos_of_nonneg hE (mul_nonneg hK (le_of_lt heps))
  have hdM : 0 < E_star + M * eps_d := by
    have hm : K * eps_d < M * eps_d := mul_lt_mul_of_pos_right hKM heps
    linarith
  have hid : toolSelectProb E_star eps_d K - toolSelectProb E_star eps_d M =
      (E_star * eps_d * (M - K)) / ((E_star + K * eps_d) * (E_star + M * eps_d)) := by
    unfold toolSelectProb
    field_simp [ne_of_gt hdK, ne_of_gt hdM] <;> ring
  have hgain : 0 < (E_star * eps_d * (M - K)) /
      ((E_star + K * eps_d) * (E_star + M * eps_d)) :=
    div_pos (mul_pos (mul_pos hE heps) (by linarith)) (mul_pos hdK hdM)
  exact ⟨hid, by linarith⟩

/-! ## Section 5. Theorem 88 — Dirty-Sandbox Bleed & Hermetic CoW Snapshot Reset -/

def sandboxEvalErrSq (u b_bleed mu_d : ℝ) : ℝ :=
  (u + b_bleed - mu_d) ^ 2

theorem thm88_dirty_sandbox_bleed_and_hermetic_cow_reset
    (mu_d : ℝ) {b_bleed : ℝ} (hbleed : b_bleed ≠ 0) :
    0 < sandboxEvalErrSq mu_d b_bleed mu_d ∧
    sandboxEvalErrSq (mu_d - b_bleed) b_bleed mu_d = 0 ∧
    ∀ u : ℝ, sandboxEvalErrSq u 0 mu_d = 0 ↔ u = mu_d := by
  have hfalse_rej : sandboxEvalErrSq mu_d b_bleed mu_d = b_bleed ^ 2 := by
    unfold sandboxEvalErrSq; ring
  refine ⟨by rw [hfalse_rej]; exact sq_pos_of_ne_zero hbleed,
          by unfold sandboxEvalErrSq; ring,
          ?_⟩
  intro u
  have hc0 : sandboxEvalErrSq u 0 mu_d = (u - mu_d) ^ 2 := by
    unfold sandboxEvalErrSq; ring
  rw [hc0, sq_eq_zero_iff]
  exact ⟨fun h => by linarith, fun h => by linarith⟩

/-! ## Section 6. Theorem 89 — HITL Interrupt Calibration (Anti-Nag & Anti-Guess) -/

def autonomousMismatchRisk (p_mis L_imp : ℝ) : ℝ :=
  p_mis * L_imp

def humanInterruptCost (c_hum : ℝ) : ℝ :=
  c_hum

theorem thm89_hitl_interrupt_calibration_iff
    {p_mis L_imp c_hum : ℝ} (hL : 0 < L_imp) (hc : 0 < c_hum) :
    (humanInterruptCost c_hum < autonomousMismatchRisk p_mis L_imp ↔
      c_hum / L_imp < p_mis) ∧
    autonomousMismatchRisk 0 L_imp < humanInterruptCost c_hum := by
  unfold humanInterruptCost autonomousMismatchRisk
  have hL_ne : L_imp ≠ 0 := ne_of_gt hL
  have hL_inv : 0 < 1 / L_imp := div_pos (by norm_num) hL
  refine ⟨?_, by linarith⟩
  constructor
  · intro hlt
    have hmul := mul_lt_mul_of_pos_right hlt hL_inv
    have hrhs : p_mis * L_imp * (1 / L_imp) = p_mis := by field_simp [hL_ne]
    have hlhs : c_hum * (1 / L_imp) = c_hum / L_imp := by ring
    linarith
  · intro hdiv
    have hmul := mul_lt_mul_of_pos_right hdiv hL
    have hlhs : c_hum / L_imp * L_imp = c_hum := by field_simp [hL_ne]
    linarith

/-! ## Section 7. Theorem 90 — Multi-Agent 1/N Free-Riding & Marginal VCG Credit -/

def equalTeamNetPayoff (Delta_i N c_eff : ℝ) : ℝ :=
  Delta_i / N - c_eff

def marginalVcgNetPayoff (Delta_i c_eff : ℝ) : ℝ :=
  Delta_i - c_eff

theorem thm90_team_credit_freeriding_and_vcg_marginal_alignment
    {Delta_i N c_eff : ℝ}
    (hN : 1 < N) (hsoc : c_eff < Delta_i) (hdilute : Delta_i < N * c_eff) :
    0 < marginalVcgNetPayoff Delta_i c_eff ∧
    equalTeamNetPayoff Delta_i N c_eff < 0 ∧
    marginalVcgNetPayoff Delta_i c_eff - equalTeamNetPayoff Delta_i N c_eff =
      Delta_i * (N - 1) / N := by
  unfold marginalVcgNetPayoff equalTeamNetPayoff
  have hN_pos : 0 < N := by linarith
  have hN_ne : N ≠ 0 := ne_of_gt hN_pos
  have hN_inv : 0 < 1 / N := div_pos (by norm_num) hN_pos
  have hmul := mul_lt_mul_of_pos_right hdilute hN_inv
  have hlhs : Delta_i * (1 / N) = Delta_i / N := by ring
  have hrhs : N * c_eff * (1 / N) = c_eff := by field_simp [hN_ne]
  have hid : (Delta_i - c_eff) - (Delta_i / N - c_eff) = Delta_i * (N - 1) / N := by
    field_simp [hN_ne] <;> ring
  exact ⟨by linarith, by linarith, hid⟩

/-! ## Section 8. Theorem 91 — Semantic-Cache Parameter Aliasing & Slot Keying -/

def queryPairCosine (B eps : ℝ) : ℝ :=
  (B ^ 2 - eps ^ 2) / (B ^ 2 + eps ^ 2)

def cacheAliasingErrSq (hit y1 y2 : ℝ) : ℝ :=
  hit ^ 2 * (y1 - y2) ^ 2

theorem thm91_semantic_cache_aliasing_and_slot_fingerprint
    {B eps tau y1 y2 : ℝ}
    (hB : 0 < B) (htau : 2 * eps ^ 2 < tau * (B ^ 2 + eps ^ 2)) (hy : y1 ≠ y2) :
    1 - queryPairCosine B eps = (2 * eps ^ 2) / (B ^ 2 + eps ^ 2) ∧
    1 - tau < queryPairCosine B eps ∧
    0 < cacheAliasingErrSq 1 y1 y2 ∧
    cacheAliasingErrSq 0 y1 y2 = 0 := by
  have hden_pos : 0 < B ^ 2 + eps ^ 2 :=
    add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero (ne_of_gt hB)) (sq_nonneg eps)
  have hden_ne : B ^ 2 + eps ^ 2 ≠ 0 := ne_of_gt hden_pos
  have hden_inv : 0 < 1 / (B ^ 2 + eps ^ 2) := div_pos (by norm_num) hden_pos
  have hid : 1 - queryPairCosine B eps = (2 * eps ^ 2) / (B ^ 2 + eps ^ 2) := by
    unfold queryPairCosine
    field_simp [hden_ne] <;> ring
  have hmul := mul_lt_mul_of_pos_right htau hden_inv
  have hlhs : 2 * eps ^ 2 * (1 / (B ^ 2 + eps ^ 2)) =
      (2 * eps ^ 2) / (B ^ 2 + eps ^ 2) := by ring
  have hrhs : tau * (B ^ 2 + eps ^ 2) * (1 / (B ^ 2 + eps ^ 2)) = tau := by
    field_simp [hden_ne]
  have hcos_gt : 1 - tau < queryPairCosine B eps := by linarith
  have hdiff_ne : y1 - y2 ≠ 0 := by intro h0; apply hy; linarith
  have halias_pos : 0 < cacheAliasingErrSq 1 y1 y2 := by
    unfold cacheAliasingErrSq
    rw [one_pow, one_mul]
    exact sq_pos_of_ne_zero hdiff_ne
  exact ⟨hid, hcos_gt, halias_pos, by unfold cacheAliasingErrSq; ring⟩

#print axioms thm84_recursive_fork_bomb_and_budget_cap
#print axioms thm85_thundering_herd_collision_and_jitter_decorrelation
#print axioms thm86_pagination_truncation_blindness_and_cursor_exhaustion
#print axioms thm87_tool_catalog_clutter_and_hierarchical_pruning
#print axioms thm88_dirty_sandbox_bleed_and_hermetic_cow_reset
#print axioms thm89_hitl_interrupt_calibration_iff
#print axioms thm90_team_credit_freeriding_and_vcg_marginal_alignment
#print axioms thm91_semantic_cache_aliasing_and_slot_fingerprint

end RefusalGeometry.Wave12
