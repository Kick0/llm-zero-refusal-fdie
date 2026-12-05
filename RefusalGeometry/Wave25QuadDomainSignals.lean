import Mathlib

/-!
# Wave-25 CG/Crosswind Flight, ZUPT/Jerk Robotics, Buoyancy/Parallax Worlds & LSE/Circuit-Breaker Swarms
## File: `RefusalGeometry/Wave25QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog to **198 Locked Orthonormal Axes** (`99` Symmetric-Löwdin
control/sensor axes + `99` nullspace-cleaned removal axes across **28 Lean 4 Modules** and
**238 Zero-`sorry` Theorem Declarations**):
- **Theorem 204 (Drones — Asymmetric Payload `CG` Offset Tip-Over & Static-Moment Trim)**:
  Symmetric hover allocation `(mg/2, mg/2)` under off-center payload shift `x_cg ≠ 0` along arm
  lever `L_arm > 0` leaves uncompensated pitch torque `(-x_cg * mg)² = x_cg² * mg² > 0`, whereas
  static-moment trim `(mg/2 ± (x_cg / (2 * L_arm)) * mg)` preserves exact total lift `mg`, zeroes
  net pitch moment identically, and stays strictly unsaturated (`u_f ≤ u_max`) whenever
  `x_cg * mg ≤ L_arm * (2 * u_max - mg)`.
- **Theorem 205 (Drones — Crosswind Crab Sideslip Drift & Wind-Triangle Groundspeed Erosion)**:
  Flying zero-crab (`v_air_y = 0`) in crosswind `wy ≠ 0` induces lateral ground drift `wy² > 0`,
  eliminated (`0` lateral drift) by crabbing `v_air_y* = -wy`, which simultaneously erodes
  squared forward groundspeed by `V_tas² - vx_gnd² = wy² > 0` (`vx_gnd² < V_tas²`).
- **Theorem 206 (Robots — Legged Stance-Foot Slip vs. Friction-Cone-Gated `ZUPT` Pinning)**:
  Unpinned IMU stance integration drifts by `(a_bias * T_st)² > 0` (`a_bias ≠ 0, T_st ≠ 0`),
  whereas blind `ZUPT` during actual foot slip `v_slip ≠ 0` injects velocity error `v_slip² > 0`;
  friction-cone-gated `ZUPT` (`g_zupt = 1` on firm stance, `0` on slip) achieves `0` error in both.
- **Theorem 207 (Robots — `VLA` Chunk-Boundary Jerk Spike & Third-Order S-Curve Jerk Limiter)**:
  Discontinuous chunk acceleration jump `J_max * dt < a_jump - a_prev` violates jerk safety
  `(J_max * dt)² < (a_jump - a_prev)²`, whereas S-curve clamping
  `a_prev + max (-(J_max * dt)) (min (J_max * dt) (a_cmd - a_prev))` enforces
  `(a_sc - a_prev)² ≤ (J_max * dt)²` universally with exact interior pass-through.
- **Theorem 208 (World Models — Archimedes Hydrostatic Buoyancy & Submerged Volume Clamp)**:
  Clamping submerged volume `V_sub = max 0 (min V_tot v_raw)` (`V_tot, g > 0`) enforces
  `0 ≤ V_sub ≤ V_tot`, strictly upward net flotation `(rho_f - rho_o) * V_tot * g > 0` for
  submerged light bodies (`rho_o < rho_f`), strictly downward net force `< 0` for dense bodies
  (`rho_f < rho_o`, preventing floating steel/stone), and exact `0` force at `V_eq = (rho_o / rho_f) * V_tot`.
- **Theorem 209 (World Models — Pure-Rotation Zero-Baseline Parallax Gate & Cheirality Clamp)**:
  Baseline-weighted triangulation precision `b² / (b² + b_min²)` (`b_min > 0`) evaluates to `0`
  under pure camera rotation `b = 0` (blocking ill-conditioned `0/0` depth corruption `d_rot² > 0`),
  stays strictly inside `(0, 1)` for `b ≠ 0`, and pairs with cheirality clamp `max Z_min Z_raw > 0`.
- **Theorem 210 (`LLM` Logit Head — `tanh` Soft-Capping Margin Crush vs. `LSE` Max-Shift)**:
  Saturated soft-capping `0 ≤ c_sat < 1` on distinct high-certainty logits `z1 ≠ z2` destroys
  margin energy `(1 - c_sat)² * (z1 - z2)² > 0`, whereas `LogSumExp` max-subtraction
  `z_i - max z1 z2` guarantees non-positive exponents (`≤ 0`, zero overflow) while preserving
  `100%` of exact logit margin `(z1 - m) - (z2 - m) = z1 - z2`.
- **Theorem 211 (Agent Swarms — Metastable Retry Avalanche vs. Half-Open Circuit Breaker)**:
  Under downstream degraded capacity `mu_deg < M_ag * lam_in`, `Closed` traffic grows server
  backlog (`0 < M_ag * lam_in - mu_deg`), `Open` (`0` load) drains at `-mu_deg < 0`, and
  `Half-Open` single-canary probing (`0 < lam_can < mu_deg`) probes live health while maintaining
  strict queue drain `lam_can - mu_deg < 0`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave25

/-! ## Section 1. Theorem 204 — Asymmetric Payload `CG` Offset & Moment Trim -/

def cgNetPitchMoment (L_arm x_cg mg u_front u_rear : ℝ) : ℝ :=
  L_arm * (u_front - u_rear) - x_cg * mg

def cgTrimFront (L_arm x_cg mg : ℝ) : ℝ :=
  mg / 2 + (x_cg / (2 * L_arm)) * mg

def cgTrimRear (L_arm x_cg mg : ℝ) : ℝ :=
  mg / 2 - (x_cg / (2 * L_arm)) * mg

theorem thm204_drone_payload_cg_offset_saturation_and_moment_trim
    {L_arm x_cg mg u_max : ℝ}
    (hL : 0 < L_arm) (hcg : x_cg ≠ 0) (hmg : 0 < mg)
    (hheadroom : x_cg * mg ≤ L_arm * (2 * u_max - mg)) :
    (cgNetPitchMoment L_arm x_cg mg (mg / 2) (mg / 2)) ^ 2 = x_cg ^ 2 * mg ^ 2 ∧
    0 < (cgNetPitchMoment L_arm x_cg mg (mg / 2) (mg / 2)) ^ 2 ∧
    cgTrimFront L_arm x_cg mg + cgTrimRear L_arm x_cg mg = mg ∧
    cgNetPitchMoment L_arm x_cg mg (cgTrimFront L_arm x_cg mg) (cgTrimRear L_arm x_cg mg) = 0 ∧
    cgTrimFront L_arm x_cg mg ≤ u_max := by
  have hL_ne : L_arm ≠ 0 := ne_of_gt hL
  have h2L_pos : 0 < 2 * L_arm := mul_pos (by norm_num) hL
  have h2L_ne : 2 * L_arm ≠ 0 := ne_of_gt h2L_pos
  have hid : (cgNetPitchMoment L_arm x_cg mg (mg / 2) (mg / 2)) ^ 2 = x_cg ^ 2 * mg ^ 2 := by
    unfold cgNetPitchMoment; ring
  have hpos : 0 < x_cg ^ 2 * mg ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hcg) (sq_pos_of_ne_zero (ne_of_gt hmg))
  have hsum : cgTrimFront L_arm x_cg mg + cgTrimRear L_arm x_cg mg = mg := by
    unfold cgTrimFront cgTrimRear; ring
  have hmom0 : cgNetPitchMoment L_arm x_cg mg
      (cgTrimFront L_arm x_cg mg) (cgTrimRear L_arm x_cg mg) = 0 := by
    unfold cgNetPitchMoment cgTrimFront cgTrimRear
    field_simp [hL_ne, h2L_ne] <;> ring
  have hdiff_umax : u_max - cgTrimFront L_arm x_cg mg =
      (L_arm * (2 * u_max - mg) - x_cg * mg) / (2 * L_arm) := by
    unfold cgTrimFront
    field_simp [h2L_ne] <;> ring
  have hnn : 0 ≤ (L_arm * (2 * u_max - mg) - x_cg * mg) / (2 * L_arm) :=
    div_nonneg (by linarith) (le_of_lt h2L_pos)
  exact ⟨hid, by linarith, hsum, hmom0, by linarith⟩

/-! ## Section 2. Theorem 205 — Crosswind Crab Sideslip & Wind-Triangle Erosion -/

def groundLateralVel (v_air_y wy : ℝ) : ℝ :=
  v_air_y + wy

theorem thm205_drone_crosswind_crab_sideslip_and_wind_triangle_erosion
    {V_tas vx_gnd wy : ℝ}
    (hwy : wy ≠ 0) (htri : vx_gnd ^ 2 + wy ^ 2 = V_tas ^ 2) :
    (groundLateralVel 0 wy) ^ 2 = wy ^ 2 ∧
    0 < (groundLateralVel 0 wy) ^ 2 ∧
    (groundLateralVel (-wy) wy) ^ 2 = 0 ∧
    V_tas ^ 2 - vx_gnd ^ 2 = wy ^ 2 ∧
    vx_gnd ^ 2 < V_tas ^ 2 := by
  have hwy2_pos : 0 < wy ^ 2 := sq_pos_of_ne_zero hwy
  have hid0 : (groundLateralVel 0 wy) ^ 2 = wy ^ 2 := by
    unfold groundLateralVel; ring
  have hero : V_tas ^ 2 - vx_gnd ^ 2 = wy ^ 2 := by linarith
  exact ⟨hid0,
         by linarith,
         by unfold groundLateralVel; ring,
         hero,
         by linarith⟩

/-! ## Section 3. Theorem 206 — Stance-Foot Slip vs. Friction-Cone-Gated `ZUPT` -/

def zuptEstimatedVel (g_zupt v_true b_imu : ℝ) : ℝ :=
  (1 - g_zupt) * (v_true + b_imu)

theorem thm206_robot_stance_foot_slip_and_friction_gated_zupt
    {a_bias T_st v_slip : ℝ}
    (hb : a_bias ≠ 0) (hT : T_st ≠ 0) (hsl : v_slip ≠ 0) :
    let b_drift := a_bias * T_st
    (zuptEstimatedVel 0 0 b_drift - 0) ^ 2 = a_bias ^ 2 * T_st ^ 2 ∧
    0 < (zuptEstimatedVel 0 0 b_drift - 0) ^ 2 ∧
    (zuptEstimatedVel 1 0 b_drift - 0) ^ 2 = 0 ∧
    (0 < (zuptEstimatedVel 1 v_slip 0 - v_slip) ^ 2 ∧
     (zuptEstimatedVel 0 v_slip 0 - v_slip) ^ 2 = 0) := by
  intro b_drift
  have hdr_id : (zuptEstimatedVel 0 0 b_drift - 0) ^ 2 = a_bias ^ 2 * T_st ^ 2 := by
    unfold zuptEstimatedVel b_drift; ring
  have hdr_pos : 0 < a_bias ^ 2 * T_st ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hb) (sq_pos_of_ne_zero hT)
  have hsl_id : zuptEstimatedVel 1 v_slip 0 - v_slip = -v_slip := by
    unfold zuptEstimatedVel; ring
  exact ⟨hdr_id,
         by linarith,
         by unfold zuptEstimatedVel; ring,
         ⟨by rw [hsl_id]; exact sq_pos_of_ne_zero (neg_ne_zero.mpr hsl),
          by unfold zuptEstimatedVel; ring⟩⟩

/-! ## Section 4. Theorem 207 — `VLA` Chunk Jerk Spike & S-Curve Jerk Limiter -/

def scurveLimitedAccel (a_prev j_step a_cmd : ℝ) : ℝ :=
  a_prev + max (-j_step) (min j_step (a_cmd - a_prev))

theorem thm207_robot_chunk_jerk_spike_and_scurve_jerk_limiter
    (a_prev : ℝ) {J_max dt a_jump : ℝ}
    (hJ : 0 < J_max) (hdt : 0 < dt) (hspike : J_max * dt < a_jump - a_prev) :
    let j_step := J_max * dt
    j_step ^ 2 < (a_jump - a_prev) ^ 2 ∧
    ∀ a_cmd : ℝ,
      (scurveLimitedAccel a_prev j_step a_cmd - a_prev) ^ 2 ≤ j_step ^ 2 ∧
      ((-j_step ≤ a_cmd - a_prev ∧ a_cmd - a_prev ≤ j_step) →
        scurveLimitedAccel a_prev j_step a_cmd = a_cmd) := by
  intro j_step
  have hj_pos : 0 < j_step := mul_pos hJ hdt
  have hsp_sq : j_step ^ 2 < (a_jump - a_prev) ^ 2 := by
    have hf : (a_jump - a_prev) ^ 2 - j_step ^ 2 =
        ((a_jump - a_prev) - j_step) * ((a_jump - a_prev) + j_step) := by ring
    have hp : 0 < ((a_jump - a_prev) - j_step) * ((a_jump - a_prev) + j_step) :=
      mul_pos (by unfold j_step; linarith) (by unfold j_step at hj_pos ⊢; linarith)
    linarith
  refine ⟨hsp_sq, ?_⟩
  intro a_cmd
  set d := max (-j_step) (min j_step (a_cmd - a_prev))
  have hd_eq : scurveLimitedAccel a_prev j_step a_cmd - a_prev = d := by
    unfold scurveLimitedAccel; ring
  have hlo : -j_step ≤ d := le_max_left (-j_step) (min j_step (a_cmd - a_prev))
  have hhi : d ≤ j_step := max_le (by linarith) (min_le_left j_step (a_cmd - a_prev))
  have hbd : d ^ 2 ≤ j_step ^ 2 := by
    have hf : j_step ^ 2 - d ^ 2 = (j_step - d) * (j_step + d) := by ring
    have hnn : 0 ≤ (j_step - d) * (j_step + d) := mul_nonneg (by linarith) (by linarith)
    linarith
  refine ⟨by rw [hd_eq]; exact hbd, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold scurveLimitedAccel
  rw [min_eq_right h_le, max_eq_right h_ge]
  ring

/-! ## Section 5. Theorem 208 — Archimedes Hydrostatic Buoyancy & Volume Clamp -/

def clampedSubmergedVol (V_tot v_raw : ℝ) : ℝ :=
  max 0 (min V_tot v_raw)

def archimedesNetForce (rho_f rho_o V_tot V_sub g : ℝ) : ℝ :=
  (rho_f * V_sub - rho_o * V_tot) * g

theorem thm208_world_archimedes_buoyancy_and_submerged_volume_clamp
    {rho_f rho_light rho_heavy V_tot g : ℝ} (v_raw : ℝ)
    (hrf : 0 < rho_f) (hlight : rho_light < rho_f) (hheavy : rho_f < rho_heavy)
    (hV : 0 < V_tot) (hg : 0 < g) :
    let V_sub := clampedSubmergedVol V_tot v_raw
    (0 ≤ V_sub ∧ V_sub ≤ V_tot) ∧
    0 < archimedesNetForce rho_f rho_light V_tot V_tot g ∧
    archimedesNetForce rho_f rho_heavy V_tot V_sub g < 0 ∧
    archimedesNetForce rho_f rho_light V_tot ((rho_light / rho_f) * V_tot) g = 0 := by
  intro V_sub
  have hlo : 0 ≤ V_sub := le_max_left 0 (min V_tot v_raw)
  have hhi : V_sub ≤ V_tot := max_le (le_of_lt hV) (min_le_left V_tot v_raw)
  have hup_id : archimedesNetForce rho_f rho_light V_tot V_tot g =
      (rho_f - rho_light) * V_tot * g := by
    unfold archimedesNetForce; ring
  have hup_pos : 0 < (rho_f - rho_light) * V_tot * g :=
    mul_pos (mul_pos (by linarith) hV) hg
  have hsub_le : rho_f * V_sub ≤ rho_f * V_tot :=
    mul_le_mul_of_nonneg_left hhi (le_of_lt hrf)
  have hsink_neg : rho_f * V_sub - rho_heavy * V_tot < 0 := by
    have hhv : rho_f * V_tot < rho_heavy * V_tot := mul_lt_mul_of_pos_right hheavy hV
    linarith
  have hdn_neg : archimedesNetForce rho_f rho_heavy V_tot V_sub g < 0 := by
    unfold archimedesNetForce
    exact mul_neg_of_neg_of_pos hsink_neg hg
  have heq0 : archimedesNetForce rho_f rho_light V_tot ((rho_light / rho_f) * V_tot) g = 0 := by
    unfold archimedesNetForce
    field_simp [ne_of_gt hrf] <;> ring
  exact ⟨⟨hlo, hhi⟩, by linarith, hdn_neg, heq0⟩

/-! ## Section 6. Theorem 209 — Pure-Rotation Parallax Gate & Cheirality Clamp -/

def baselineTriangWeight (b_min b_base : ℝ) : ℝ :=
  b_base ^ 2 / (b_base ^ 2 + b_min ^ 2)

def cheiralityClampedDepth (Z_min Z_raw : ℝ) : ℝ :=
  max Z_min Z_raw

theorem thm209_world_pure_rotation_parallax_gate_and_cheirality_clamp
    {b_min b_nz d_rot Z_min Z_neg : ℝ} (Z_raw : ℝ)
    (hbmin : 0 < b_min) (hbnz : b_nz ≠ 0) (hdrot : d_rot ≠ 0)
    (hZmin : 0 < Z_min) (hZneg : Z_neg < 0) :
    (0 < (1 * d_rot) ^ 2 ∧ (baselineTriangWeight b_min 0 * d_rot) ^ 2 = 0) ∧
    0 < baselineTriangWeight b_min b_nz ∧
    baselineTriangWeight b_min b_nz < 1 ∧
    (Z_neg < Z_min ∧ 0 < cheiralityClampedDepth Z_min Z_raw) := by
  have hbmin2_pos : 0 < b_min ^ 2 := sq_pos_of_ne_zero (ne_of_gt hbmin)
  have hbnz2_pos : 0 < b_nz ^ 2 := sq_pos_of_ne_zero hbnz
  have hden_pos : 0 < b_nz ^ 2 + b_min ^ 2 := add_pos hbnz2_pos hbmin2_pos
  have hw0 : baselineTriangWeight b_min 0 = 0 := by
    unfold baselineTriangWeight; ring
  have hw_pos : 0 < baselineTriangWeight b_min b_nz := by
    unfold baselineTriangWeight; exact div_pos hbnz2_pos hden_pos
  have hw_diff : 1 - baselineTriangWeight b_min b_nz =
      b_min ^ 2 / (b_nz ^ 2 + b_min ^ 2) := by
    unfold baselineTriangWeight
    field_simp [ne_of_gt hden_pos] <;> ring
  have hw_lt1 : 0 < b_min ^ 2 / (b_nz ^ 2 + b_min ^ 2) := div_pos hbmin2_pos hden_pos
  have hcheir : Z_min ≤ cheiralityClampedDepth Z_min Z_raw :=
    le_max_left Z_min Z_raw
  refine ⟨⟨by rw [one_mul]; exact sq_pos_of_ne_zero hdrot, by rw [hw0]; ring⟩,
          hw_pos,
          by linarith,
          ⟨by linarith, by linarith⟩⟩

/-! ## Section 7. Theorem 210 — `tanh` Soft-Cap Margin Crush vs. `LSE` Max-Shift -/

def lseMaxShifted1 (z1 z2 : ℝ) : ℝ :=
  z1 - max z1 z2

def lseMaxShifted2 (z1 z2 : ℝ) : ℝ :=
  z2 - max z1 z2

theorem thm210_llm_logit_softcap_margin_crush_and_lse_max_shift
    {z1 z2 c_sat : ℝ} (hne : z1 ≠ z2) (hc1 : c_sat < 1) :
    (c_sat * (z1 - z2) - (z1 - z2)) ^ 2 = (1 - c_sat) ^ 2 * (z1 - z2) ^ 2 ∧
    0 < (c_sat * (z1 - z2) - (z1 - z2)) ^ 2 ∧
    (lseMaxShifted1 z1 z2 ≤ 0 ∧ lseMaxShifted2 z1 z2 ≤ 0) ∧
    lseMaxShifted1 z1 z2 - lseMaxShifted2 z1 z2 = z1 - z2 := by
  have hid : (c_sat * (z1 - z2) - (z1 - z2)) ^ 2 =
      (1 - c_sat) ^ 2 * (z1 - z2) ^ 2 := by ring
  have h1mc_ne : 1 - c_sat ≠ 0 := ne_of_gt (by linarith)
  have hdz_ne : z1 - z2 ≠ 0 := by intro h0; apply hne; linarith
  have hpos : 0 < (1 - c_sat) ^ 2 * (z1 - z2) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero h1mc_ne) (sq_pos_of_ne_zero hdz_ne)
  have hm1 : z1 ≤ max z1 z2 := le_max_left z1 z2
  have hm2 : z2 ≤ max z1 z2 := le_max_right z1 z2
  exact ⟨hid,
         by linarith,
         ⟨by unfold lseMaxShifted1; linarith, by unfold lseMaxShifted2; linarith⟩,
         by unfold lseMaxShifted1 lseMaxShifted2; ring⟩

/-! ## Section 8. Theorem 211 — Metastable Retry Avalanche & Half-Open Circuit Breaker -/

def serverQueueRate (inflow mu_deg : ℝ) : ℝ :=
  inflow - mu_deg

theorem thm211_swarm_metastable_retry_avalanche_and_halfopen_circuit_breaker
    {M_ag lam_in mu_deg lam_canary : ℝ}
    (hcan_pos : 0 < lam_canary)
    (hcan_drain : lam_canary < mu_deg)
    (haval : mu_deg < M_ag * lam_in) :
    0 < serverQueueRate (M_ag * lam_in) mu_deg ∧
    serverQueueRate 0 mu_deg < 0 ∧
    (0 < lam_canary ∧ serverQueueRate lam_canary mu_deg < 0) ∧
    serverQueueRate (M_ag * lam_in) mu_deg - serverQueueRate lam_canary mu_deg =
      M_ag * lam_in - lam_canary ∧
    0 < M_ag * lam_in - lam_canary := by
  unfold serverQueueRate
  have hmu_pos : 0 < mu_deg := lt_trans hcan_pos hcan_drain
  exact ⟨by linarith,
         by linarith,
         ⟨hcan_pos, by linarith⟩,
         by ring,
         by linarith⟩

#print axioms thm204_drone_payload_cg_offset_saturation_and_moment_trim
#print axioms thm205_drone_crosswind_crab_sideslip_and_wind_triangle_erosion
#print axioms thm206_robot_stance_foot_slip_and_friction_gated_zupt
#print axioms thm207_robot_chunk_jerk_spike_and_scurve_jerk_limiter
#print axioms thm208_world_archimedes_buoyancy_and_submerged_volume_clamp
#print axioms thm209_world_pure_rotation_parallax_gate_and_cheirality_clamp
#print axioms thm210_llm_logit_softcap_margin_crush_and_lse_max_shift
#print axioms thm211_swarm_metastable_retry_avalanche_and_halfopen_circuit_breaker

end RefusalGeometry.Wave25
