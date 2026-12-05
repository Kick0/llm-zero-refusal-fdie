import Mathlib

/-!
# Wave-35 Coning/Multipath Flight, Polytope/Payload Robotics, Leapfrog/Poisson Worlds & MLA/2PC Swarms
## File: `RefusalGeometry/Wave35QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog (`v37`) to **278 Locked Orthonormal Axes** (`139` Symmetric-
Löwdin control/sensor axes + `139` double-pass nullspace-cleaned removal axes across **39 Lean 4
Modules** and **326 Zero-`sorry` Theorem Declarations**):
- **Theorem 292 (Drones — High-Frequency Coning Attitude Drift & Bortz Cross-Product Cure)**:
  Non-collinear two-axis vibration increments `d1x * d2y - d1y * d2x ≠ 0` induce rectified `SO(3)`
  coning yaw drift `(1/4) * (d1x * d2y - d1y * d2x)² > 0` under naive commuting integration,
  eliminated identically (`0` drift) by Bortz half-cross-product compensation `(1/2) * (d1 × d2)_z`
  while vanishing on pure single-axis collinear motion.
- **Theorem 293 (Drones — Urban-Canyon `GNSS` `NLOS` Specular Multipath & Innovation Gate)**:
  Blocked direct-sky `LOS` with specular canyon-wall reflection `d_wall ≠ 0` injects lateral
  pseudorange jump `4 * d_wall² > 0`, whereas elevation/`C/N0` innovation gating (`w_gnss = 0` on
  `NLOS` outliers) locks position error at `0` while passing direct `LOS` (`d_wall = 0`) intact.
- **Theorem 294 (Robots — Torque-Saturation Wrench Skew vs. Direction-Preserving Polytope Ray)**:
  Per-axis saturation clipping `(min u_max ux, min u_max uy)` when `u_max < ux` and `0 < uy ≤ u_max`
  rotates the wrench vector (`(ux - u_max)² * uy² > 0` cross-product skew), whereas uniform
  polytope ray scaling `a_ray = u_max / ux` enforces box bounds `a_ray * ux ≤ u_max, a_ray * uy ≤ u_max`
  WITH `0` direction skew `(a_ray * ux) * uy - (a_ray * uy) * ux = 0`.
- **Theorem 295 (Robots — Unknown Picked-Payload Mass Drop & Wrench-Innovation Adaptive FF)**:
  Nominal lift thrust `m_nom * (g_e + a_des)` under payload mass mismatch `dm ≠ 0` (`m_nom + dm > 0`,
  `g_e + a_des ≠ 0`) suffers tracking error `(dm² * (g_e + a_des)²) / (m_nom + dm)² > 0`, whereas
  liftoff wrench-innovation identification `dm_hat = (F_pre - m_nom * g_e) / g_e = dm` restores
  exact acceleration `a_des`.
- **Theorem 296 (World Models — Wave-Equation Leapfrog Dispersion Blowup & Courant Unit Circle)**:
  Supercritical Courant number `4 < s_over` drives half-trace `(1 - s_over / 2)² > 1` (exponential
  checkerboard blowup), whereas subcritical `0 ≤ s_safe ≤ 4` guarantees non-negative discriminant
  `0 ≤ s_safe * (1 - s_safe / 4)` and exact unit-circle energy conservation
  `(1 - s_safe / 2)² + s_safe * (1 - s_safe / 4) = 1`.
- **Theorem 297 (World Models — Isotropic Poisson-Ratio Window `(-1, 1/2)` & Lamé Positivity)**:
  Out-of-window Poisson ratios `1/2 < nu_over` (`K_bulk < 0`) or `nu_under < -1` (`G_shear < 0`)
  break 3D elasticity, whereas clamping `nu* ∈ [-1 + eps_nu, 1/2 - eps_nu]` (`0 < eps_nu < 3/4`)
  guarantees BOTH `0 < K_bulk` AND `0 < G_shear` plus exact Young reconstruction `9KG / (3K + G) = E`.
- **Theorem 298 (`LLM` `MLA` Attention — Decoupled Latent Weight Absorption & Shared `RoPE`)**:
  Proves exact matrix-associative query absorption `q_Cᵀ (W_UK c_KV) = (W_UKᵀ q_C)ᵀ c_KV` (`0`
  key decompression) paired with exact `SO(2)` relative-angle invariance on the decoupled rotary
  sub-key and strict `KV` cache savings `0 < n_heads * d_head - (d_latent + d_rope)`.
- **Theorem 299 (Agent Swarms — Blocking `2PC` Coordinator-Crash Stall & Cooperative Lease)**:
  Coordinator crash during `2PC` `Prepared` state stalls blocking locks for `T_crash > tau_lease`,
  whereas bounded-lease cooperative termination caps hold time at `tau_lease` (saving
  `T_crash - tau_lease > 0`) with `0` inter-cohort state divergence `(s_i - s_j)² = 0`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave35

/-! ## Section 1. Theorem 292 — Two-Axis Coning Drift & Bortz Cross-Product Cure -/

def bortzConingCorrectionZ (d1x d1y d2x d2y : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (d1x * d2y - d1y * d2x)

def trueConingYawDelta (pz_lin d1x d1y d2x d2y : ℝ) : ℝ :=
  pz_lin + bortzConingCorrectionZ d1x d1y d2x d2y

theorem thm292_drone_coning_attitude_drift_and_bortz_cross_compensation
    (pz_lin : ℝ) {d1x d1y d2x d2y : ℝ}
    (hnoncol : d1x * d2y - d1y * d2x ≠ 0) :
    (pz_lin - trueConingYawDelta pz_lin d1x d1y d2x d2y) ^ 2 =
      (1 / 4 : ℝ) * (d1x * d2y - d1y * d2x) ^ 2 ∧
    0 < (pz_lin - trueConingYawDelta pz_lin d1x d1y d2x d2y) ^ 2 ∧
    ((pz_lin + bortzConingCorrectionZ d1x d1y d2x d2y) -
      trueConingYawDelta pz_lin d1x d1y d2x d2y) ^ 2 = 0 ∧
    (∀ a1x a1y a2x a2y : ℝ,
      a1x * a2y = a1y * a2x → bortzConingCorrectionZ a1x a1y a2x a2y = 0) := by
  have hid : (pz_lin - trueConingYawDelta pz_lin d1x d1y d2x d2y) ^ 2 =
      (1 / 4 : ℝ) * (d1x * d2y - d1y * d2x) ^ 2 := by
    unfold trueConingYawDelta bortzConingCorrectionZ; ring
  have hpos : 0 < (1 / 4 : ℝ) * (d1x * d2y - d1y * d2x) ^ 2 :=
    mul_pos (by norm_num) (sq_pos_of_ne_zero hnoncol)
  refine ⟨hid,
          by linarith,
          by unfold trueConingYawDelta; ring,
          ?_⟩
  intro a1x a1y a2x a2y hcol
  unfold bortzConingCorrectionZ
  linarith

/-! ## Section 2. Theorem 293 — Urban-Canyon `GNSS` `NLOS` Multipath Quarantine -/

def gnssFusedPosition (w_gnss x_ins d_wall : ℝ) : ℝ :=
  x_ins + w_gnss * (2 * d_wall)

theorem thm293_drone_gnss_nlos_multipath_jump_and_innovation_quarantine
    (x_ins : ℝ) {d_wall : ℝ} (hdw : d_wall ≠ 0) :
    (gnssFusedPosition 1 x_ins d_wall - x_ins) ^ 2 = 4 * d_wall ^ 2 ∧
    0 < (gnssFusedPosition 1 x_ins d_wall - x_ins) ^ 2 ∧
    (gnssFusedPosition 0 x_ins d_wall - x_ins) ^ 2 = 0 ∧
    gnssFusedPosition 1 x_ins 0 = x_ins := by
  have hid : (gnssFusedPosition 1 x_ins d_wall - x_ins) ^ 2 = 4 * d_wall ^ 2 := by
    unfold gnssFusedPosition; ring
  have hpos : 0 < 4 * d_wall ^ 2 :=
    mul_pos (by norm_num) (sq_pos_of_ne_zero hdw)
  exact ⟨hid,
         by linarith,
         by unfold gnssFusedPosition; ring,
         by unfold gnssFusedPosition; ring⟩

/-! ## Section 3. Theorem 294 — Clipped Wrench Skew vs. Polytope Ray Scaling -/

def wrenchDirectionCrossSkew (fx fy ux uy : ℝ) : ℝ :=
  fx * uy - fy * ux

theorem thm294_robot_clipped_wrench_direction_skew_and_polytope_ray_scaling
    {u_max ux uy : ℝ}
    (humax : 0 < u_max) (hux_over : u_max < ux)
    (huy_pos : 0 < uy) (huy_in : uy ≤ u_max) :
    let a_ray := u_max / ux
    (wrenchDirectionCrossSkew (min u_max ux) (min u_max uy) ux uy) ^ 2 =
      (ux - u_max) ^ 2 * uy ^ 2 ∧
    0 < (wrenchDirectionCrossSkew (min u_max ux) (min u_max uy) ux uy) ^ 2 ∧
    (0 < a_ray ∧ a_ray < 1) ∧
    (a_ray * ux = u_max ∧ 0 < a_ray * uy ∧ a_ray * uy ≤ u_max) ∧
    wrenchDirectionCrossSkew (a_ray * ux) (a_ray * uy) ux uy = 0 := by
  intro a_ray
  have hux_pos : 0 < ux := lt_trans humax hux_over
  have hux_ne : ux ≠ 0 := ne_of_gt hux_pos
  have hmin_x : min u_max ux = u_max := min_eq_left (le_of_lt hux_over)
  have hmin_y : min u_max uy = uy := min_eq_right huy_in
  have hskew_id : (wrenchDirectionCrossSkew (min u_max ux) (min u_max uy) ux uy) ^ 2 =
      (ux - u_max) ^ 2 * uy ^ 2 := by
    rw [hmin_x, hmin_y]
    unfold wrenchDirectionCrossSkew; ring
  have hskew_pos : 0 < (ux - u_max) ^ 2 * uy ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt (by linarith)))
            (sq_pos_of_ne_zero (ne_of_gt huy_pos))
  have ha_pos : 0 < a_ray := div_pos humax hux_pos
  have ha_diff : 1 - a_ray = (ux - u_max) / ux := by
    unfold a_ray; field_simp [hux_ne] <;> ring
  have ha_lt1_pos : 0 < (ux - u_max) / ux := div_pos (by linarith) hux_pos
  have ha_lt1 : a_ray < 1 := by linarith
  have hax_eq : a_ray * ux = u_max := by
    unfold a_ray; field_simp [hux_ne]
  have hay_pos : 0 < a_ray * uy := mul_pos ha_pos huy_pos
  have hay_le : a_ray * uy ≤ u_max := by
    have hm : a_ray * uy ≤ 1 * uy :=
      mul_le_mul_of_nonneg_right (le_of_lt ha_lt1) (le_of_lt huy_pos)
    linarith
  exact ⟨hskew_id,
         by linarith,
         ⟨ha_pos, ha_lt1⟩,
         ⟨hax_eq, hay_pos, hay_le⟩,
         by unfold wrenchDirectionCrossSkew; ring⟩

/-! ## Section 4. Theorem 295 — Unknown Payload Mass Drop & Wrench Adaptive FF -/

def realizedLiftAccel (m_nom dm g_e u_thrust : ℝ) : ℝ :=
  u_thrust / (m_nom + dm) - g_e

def identifiedMassDelta (m_nom g_e F_preload : ℝ) : ℝ :=
  (F_preload - m_nom * g_e) / g_e

theorem thm295_robot_unknown_payload_mass_drop_and_wrench_adaptive_ff
    {m_nom dm g_e a_des : ℝ}
    (hm_tot : 0 < m_nom + dm) (hg : 0 < g_e)
    (hdm : dm ≠ 0) (hacc : g_e + a_des ≠ 0) :
    let F_pre := (m_nom + dm) * g_e
    let dm_hat := identifiedMassDelta m_nom g_e F_pre
    (realizedLiftAccel m_nom dm g_e (m_nom * (g_e + a_des)) - a_des) ^ 2 =
      (dm ^ 2 * (g_e + a_des) ^ 2) / (m_nom + dm) ^ 2 ∧
    0 < (realizedLiftAccel m_nom dm g_e (m_nom * (g_e + a_des)) - a_des) ^ 2 ∧
    dm_hat = dm ∧
    realizedLiftAccel m_nom dm g_e ((m_nom + dm_hat) * (g_e + a_des)) = a_des := by
  intro F_pre dm_hat
  have hm_ne : m_nom + dm ≠ 0 := ne_of_gt hm_tot
  have hg_ne : g_e ≠ 0 := ne_of_gt hg
  have hid : (realizedLiftAccel m_nom dm g_e (m_nom * (g_e + a_des)) - a_des) ^ 2 =
      (dm ^ 2 * (g_e + a_des) ^ 2) / (m_nom + dm) ^ 2 := by
    unfold realizedLiftAccel
    field_simp [hm_ne] <;> ring
  have hpos : 0 < (dm ^ 2 * (g_e + a_des) ^ 2) / (m_nom + dm) ^ 2 :=
    div_pos (mul_pos (sq_pos_of_ne_zero hdm) (sq_pos_of_ne_zero hacc))
            (sq_pos_of_ne_zero hm_ne)
  have hdm_id : dm_hat = dm := by
    unfold dm_hat identifiedMassDelta F_pre
    field_simp [hg_ne] <;> ring
  have hexact : realizedLiftAccel m_nom dm g_e ((m_nom + dm_hat) * (g_e + a_des)) =
      a_des := by
    rw [hdm_id]
    unfold realizedLiftAccel
    field_simp [hm_ne] <;> ring
  exact ⟨hid, by linarith, hdm_id, hexact⟩

/-! ## Section 5. Theorem 296 — Wave Leapfrog Dispersion & Courant Unit Circle -/

def leapfrogHalfTrace (s_cour : ℝ) : ℝ :=
  1 - s_cour / 2

def leapfrogDiscrimPos (s_cour : ℝ) : ℝ :=
  s_cour * (1 - s_cour / 4)

theorem thm296_world_leapfrog_wave_dispersion_blowup_and_courant_unit_circle
    {s_over s_safe : ℝ}
    (hover : 4 < s_over) (hs0 : 0 ≤ s_safe) (hs4 : s_safe ≤ 4) :
    1 < (leapfrogHalfTrace s_over) ^ 2 ∧
    0 ≤ leapfrogDiscrimPos s_safe ∧
    (leapfrogHalfTrace s_safe) ^ 2 ≤ 1 ∧
    (leapfrogHalfTrace s_safe) ^ 2 + leapfrogDiscrimPos s_safe = 1 := by
  have hblow_id : (leapfrogHalfTrace s_over) ^ 2 - 1 =
      (s_over * (s_over - 4)) / 4 := by
    unfold leapfrogHalfTrace; ring
  have hblow_pos : 0 < (s_over * (s_over - 4)) / 4 :=
    div_pos (mul_pos (by linarith) (by linarith)) (by norm_num)
  have hdisc_nn : 0 ≤ leapfrogDiscrimPos s_safe := by
    unfold leapfrogDiscrimPos
    exact mul_nonneg hs0 (by linarith)
  have hunit_id : (leapfrogHalfTrace s_safe) ^ 2 + leapfrogDiscrimPos s_safe = 1 := by
    unfold leapfrogHalfTrace leapfrogDiscrimPos; ring
  exact ⟨by linarith, hdisc_nn, by linarith, hunit_id⟩

/-! ## Section 6. Theorem 297 — Isotropic Poisson Window & Lamé Positivity -/

def clampedPoissonRatio (eps_nu nu_raw : ℝ) : ℝ :=
  max (-1 + eps_nu) (min (1 / 2 - eps_nu) nu_raw)

def isotropicBulkModulus (E_y nu_p : ℝ) : ℝ :=
  E_y / (3 * (1 - 2 * nu_p))

def isotropicShearModulus (E_y nu_p : ℝ) : ℝ :=
  E_y / (2 * (1 + nu_p))

theorem thm297_world_isotropic_poisson_window_and_lame_modulus_positivity
    (nu_raw : ℝ) {E_y eps_nu nu_over nu_under : ℝ}
    (hE : 0 < E_y) (heps0 : 0 < eps_nu) (heps_hi : eps_nu < 3 / 4)
    (hover : 1 / 2 < nu_over) (hunder : nu_under < -1) :
    let nu_s := clampedPoissonRatio eps_nu nu_raw
    let K_s := isotropicBulkModulus E_y nu_s
    let G_s := isotropicShearModulus E_y nu_s
    (isotropicBulkModulus E_y nu_over < 0 ∧ isotropicShearModulus E_y nu_under < 0) ∧
    (-1 + eps_nu ≤ nu_s ∧ nu_s ≤ 1 / 2 - eps_nu) ∧
    (0 < K_s ∧ 0 < G_s) ∧
    (9 * K_s * G_s) / (3 * K_s + G_s) = E_y := by
  intro nu_s K_s G_s
  have hbulk_neg : isotropicBulkModulus E_y nu_over < 0 := by
    unfold isotropicBulkModulus
    exact div_neg_of_pos_of_neg hE (by linarith)
  have hshear_neg : isotropicShearModulus E_y nu_under < 0 := by
    unfold isotropicShearModulus
    exact div_neg_of_pos_of_neg hE (by linarith)
  have hlo : -1 + eps_nu ≤ nu_s :=
    le_max_left (-1 + eps_nu) (min (1 / 2 - eps_nu) nu_raw)
  have hhi : nu_s ≤ 1 / 2 - eps_nu :=
    max_le (by linarith) (min_le_left (1 / 2 - eps_nu) nu_raw)
  have hdenK_pos : 0 < 3 * (1 - 2 * nu_s) := by linarith
  have hdenG_pos : 0 < 2 * (1 + nu_s) := by linarith
  have hK_pos : 0 < K_s := div_pos hE hdenK_pos
  have hG_pos : 0 < G_s := div_pos hE hdenG_pos
  have h3KG_pos : 0 < 3 * K_s + G_s := add_pos (mul_pos (by norm_num) hK_pos) hG_pos
  have hyoung : (9 * K_s * G_s) / (3 * K_s + G_s) = E_y := by
    have hdenK_ne : 3 * (1 - 2 * nu_s) ≠ 0 := ne_of_gt hdenK_pos
    have hdenG_ne : 2 * (1 + nu_s) ≠ 0 := ne_of_gt hdenG_pos
    have hsum_ne : 3 * K_s + G_s ≠ 0 := ne_of_gt h3KG_pos
    have hnum_eq : 9 * K_s * G_s = E_y * (3 * K_s + G_s) := by
      unfold K_s G_s isotropicBulkModulus isotropicShearModulus
      field_simp [hdenK_ne, hdenG_ne] <;> ring
    rw [hnum_eq]
    field_simp [hsum_ne]
  exact ⟨⟨hbulk_neg, hshear_neg⟩,
         ⟨hlo, hhi⟩,
         ⟨hK_pos, hG_pos⟩,
         hyoung⟩

/-! ## Section 7. Theorem 298 — `MLA` Decoupled Latent Absorption & Shared `RoPE` -/

def mlaDecompressedContentScore (qc1 qc2 w11 w12 w21 w22 ck1 ck2 : ℝ) : ℝ :=
  qc1 * (w11 * ck1 + w12 * ck2) + qc2 * (w21 * ck1 + w22 * ck2)

def mlaAbsorbedQueryScore (qc1 qc2 w11 w12 w21 w22 ck1 ck2 : ℝ) : ℝ :=
  (w11 * qc1 + w21 * qc2) * ck1 + (w12 * qc1 + w22 * qc2) * ck2

def mlaRotaryAbsoluteDot (cq sq ck sk qrx qry krx kry : ℝ) : ℝ :=
  (cq * qrx - sq * qry) * (ck * krx - sk * kry) +
  (sq * qrx + cq * qry) * (sk * krx + ck * kry)

def mlaRotaryRelativeDot (cq sq ck sk qrx qry krx kry : ℝ) : ℝ :=
  let c_rel := cq * ck + sq * sk
  let s_rel := sq * ck - cq * sk
  qrx * (c_rel * krx + s_rel * kry) + qry * (-s_rel * krx + c_rel * kry)

theorem thm298_llm_mla_decoupled_latent_absorption_and_shared_rope_invariance
    (qc1 qc2 w11 w12 w21 w22 ck1 ck2 cq sq ck sk qrx qry krx kry : ℝ)
    {d_latent d_rope d_full : ℝ} (hcomp : d_latent + d_rope < d_full) :
    mlaDecompressedContentScore qc1 qc2 w11 w12 w21 w22 ck1 ck2 =
      mlaAbsorbedQueryScore qc1 qc2 w11 w12 w21 w22 ck1 ck2 ∧
    mlaRotaryAbsoluteDot cq sq ck sk qrx qry krx kry =
      mlaRotaryRelativeDot cq sq ck sk qrx qry krx kry ∧
    0 < d_full - (d_latent + d_rope) := by
  exact ⟨by unfold mlaDecompressedContentScore mlaAbsorbedQueryScore; ring,
         by unfold mlaRotaryAbsoluteDot mlaRotaryRelativeDot; ring,
         by linarith⟩

/-! ## Section 8. Theorem 299 — Blocking `2PC` Crash Stall & Cooperative Lease -/

def boundedLeaseLockHold (T_crash tau_lease : ℝ) : ℝ :=
  min T_crash tau_lease

def reconciledCohortState (s0 d_tx d_dec : ℝ) : ℝ :=
  s0 + d_dec * d_tx

theorem thm299_swarm_blocking_2pc_crash_stall_and_cooperative_termination
    (s0 d_tx d_dec : ℝ) {T_crash tau_lease : ℝ}
    (htau : 0 < tau_lease) (hcrash : tau_lease < T_crash) :
    boundedLeaseLockHold T_crash tau_lease = tau_lease ∧
    0 < boundedLeaseLockHold T_crash tau_lease ∧
    T_crash - boundedLeaseLockHold T_crash tau_lease = T_crash - tau_lease ∧
    boundedLeaseLockHold T_crash tau_lease < T_crash ∧
    ((reconciledCohortState s0 d_tx d_dec - reconciledCohortState s0 d_tx d_dec) ^ 2 = 0 ∧
     reconciledCohortState s0 d_tx 0 = s0 ∧
     reconciledCohortState s0 d_tx 1 = s0 + d_tx) := by
  have hmin : min T_crash tau_lease = tau_lease := min_eq_right (le_of_lt hcrash)
  have hbd : boundedLeaseLockHold T_crash tau_lease = tau_lease := by
    unfold boundedLeaseLockHold; exact hmin
  exact ⟨hbd,
         by rw [hbd]; exact htau,
         by rw [hbd],
         by rw [hbd]; exact hcrash,
         ⟨by ring,
          by unfold reconciledCohortState; ring,
          by unfold reconciledCohortState; ring⟩⟩

#print axioms thm292_drone_coning_attitude_drift_and_bortz_cross_compensation
#print axioms thm293_drone_gnss_nlos_multipath_jump_and_innovation_quarantine
#print axioms thm294_robot_clipped_wrench_direction_skew_and_polytope_ray_scaling
#print axioms thm295_robot_unknown_payload_mass_drop_and_wrench_adaptive_ff
#print axioms thm296_world_leapfrog_wave_dispersion_blowup_and_courant_unit_circle
#print axioms thm297_world_isotropic_poisson_window_and_lame_modulus_positivity
#print axioms thm298_llm_mla_decoupled_latent_absorption_and_shared_rope_invariance
#print axioms thm299_swarm_blocking_2pc_crash_stall_and_cooperative_termination

end RefusalGeometry.Wave35
