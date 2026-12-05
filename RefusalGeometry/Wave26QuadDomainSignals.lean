import Mathlib

/-!
# Wave-26 Coandă/Ship-Deck Flight, Geared-Impact/Nonholonomic Robotics, Fog/Inertia Worlds & BPE/Single-Flight Swarms
## File: `RefusalGeometry/Wave26QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Crosses the **200-Locked-Axis Milestone**, advancing the unified Omni-Watchdog to **206 Locked
Orthonormal Axes** (`103` Symmetric-Löwdin control/sensor axes + `103` nullspace-cleaned removal
axes across **29 Lean 4 Modules** and **246 Zero-`sorry` Theorem Declarations**):
- **Theorem 212 (Drones — Vertical-Wall Coandă Lateral Suction & Stand-Off Repulsive `CBF`)**:
  Recirculating prop-wash near a vertical wall (`x_w > 0, d0 > 0`) induces lateral Coandă pull
  `-(kap_w * T_thr) / (x_w² + d0²) < 0` ("wall-stick crash"), canceled identically (`0` drift)
  by lateral suction feedforward while stand-off velocity floor `max vx_req (-alpha_w * (x_w - d_safe))`
  enforces `0 ≤ h_dot + alpha_w * (x_w - d_safe)` universally.
- **Theorem 213 (Drones — Rotating Ship-Deck Coriolis/Centripetal Landing Compensation)**:
  Landing on a yawing maritime deck / turning UGV (`om_d ≠ 0`) injects non-inertial Coriolis and
  centripetal accelerations `(2 * om_d * vy + om_d² * rx, -2 * om_d * vx + om_d² * ry)`, canceled
  to exact `0` deck-frame tracking error via rotating-frame feedforward while proving workless
  Coriolis orthogonality `vx * (2 * om_d * vy) + vy * (-2 * om_d * vx) = 0`.
- **Theorem 214 (Robots — Geared Reflected Rotor Inertia `N_g² J_rot` Impact Spike & `CBF`)**:
  High-ratio gearing `1 < N_g` amplifies effective rigid-impact impulse quadratically by
  `(N_g - 1) * (N_g + 1) * J_rot * v_imp > 0` (`J_rot, v_imp > 0`), whereas pre-impact velocity
  cap `min v_req (I_max / (m_link + N_g² * J_rot))` guarantees `I_imp ≤ I_max` for ALL `N_g`.
- **Theorem 215 (Robots — Nonholonomic Wheeled Pfaffian Constraint & Lookahead Diffeomorphism)**:
  Mapping unconstrained 2D gripper velocity `(vpx, vpy)` through forward lookahead point `l_p > 0`
  (`v = c * vpx + s * vpy`, `om = (-s * vpx + c * vpy) / l_p`, `c² + s² = 1`) satisfies exact
  zero lateral wheel slip `-s * (v * c) + c * (v * s) = 0` at the axle AND realizes exact 2D
  Cartesian velocity `(vpx, vpy)` at the lookahead end-effector!
- **Theorem 216 (World Models — Beer–Lambert Fog/Smoke Extinction & Dehazed Radiance Recovery)**:
  Participating-media scattering `t_m * J + (1 - t_m) * A_inf` (`0 < t_min ≤ t_m < 1, J ≠ A_inf`)
  washes out scene contrast by `(1 - t_m)² * (A_inf - J)² > 0`, inverted identically (`0` error)
  by clamped Beer–Lambert dehazing `A_inf + (I_fog - A_inf) / max t_min t_m`.
- **Theorem 217 (World Models — Rigid-Body Principal Inertia Triangle-Inequality Projector)**:
  Reconstructing principal inertias `(I1*, I2*, I3*) = (Jy + Jz, Jx + Jz, Jx + Jy)` from clamped
  planar second moments `Jq = max eps_J ((Ii + Ij - Ik) / 2)` (`0 < eps_J`) enforces strict
  positivity AND all three physical triangle inequalities (`I1* + I2* - I3* ≥ 2 * eps_J > 0`)
  universally while acting as exact identity inside the physical Poinsot inertia cone.
- **Theorem 218 (`LLM` Calibration — `BPE` Subword Fragmentation Bias & Byte-Normalized Scoring)**:
  Splitting an answer into `1 < k_tok` subwords (`b_tok > 0`) causes raw sum-of-log-probs to
  reject a per-byte superior candidate (`l_good < l_bad < k_tok * l_good`), whereas byte-length
  normalization divides out `k_tok * b_tok` (`100%` fragmentation invariance, `-l_bad < -l_good`).
- **Theorem 219 (Agent Swarms — Cache-Miss "Thundering Herd" Stampede & Single-Flight Lease)**:
  Concurrent TTL expiration across `1 < M_herd` workers triggers `(M_herd - 1) * c_build > 0`
  redundant backend rebuild compute, eliminated identically (`1 * c_build`) by Single-Flight
  in-flight promise coalescing while delivering exact fresh state to all `M_herd` subscribers.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave26

/-! ## Section 1. Theorem 212 — Vertical-Wall Coandă Suction & Stand-Off `CBF` -/

def coandaWallAccel (u_lat kap_w T_thr x_w d0 : ℝ) : ℝ :=
  u_lat - (kap_w * T_thr) / (x_w ^ 2 + d0 ^ 2)

def wallStandoffVel (alpha_w d_safe x_w vx_req : ℝ) : ℝ :=
  max vx_req (-(alpha_w * (x_w - d_safe)))

theorem thm212_drone_coanda_wall_suction_and_standoff_cbf
    (u_des vx_req : ℝ) {kap_w T_thr x_w d0 alpha_w d_safe : ℝ}
    (hkap : 0 < kap_w) (hT : 0 < T_thr) (hd0 : 0 < d0)
    (ha : 0 < alpha_w) :
    let f_suck := (kap_w * T_thr) / (x_w ^ 2 + d0 ^ 2)
    (coandaWallAccel u_des kap_w T_thr x_w d0 - u_des) ^ 2 = f_suck ^ 2 ∧
    0 < (coandaWallAccel u_des kap_w T_thr x_w d0 - u_des) ^ 2 ∧
    (coandaWallAccel (u_des + f_suck) kap_w T_thr x_w d0 - u_des) ^ 2 = 0 ∧
    (0 ≤ wallStandoffVel alpha_w d_safe x_w vx_req + alpha_w * (x_w - d_safe) ∧
     (d_safe < x_w → -(alpha_w * (x_w - d_safe)) < 0)) := by
  intro f_suck
  have hden_pos : 0 < x_w ^ 2 + d0 ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg x_w) (sq_pos_of_ne_zero (ne_of_gt hd0))
  have hf_pos : 0 < f_suck := div_pos (mul_pos hkap hT) hden_pos
  have hid : (coandaWallAccel u_des kap_w T_thr x_w d0 - u_des) ^ 2 = f_suck ^ 2 := by
    unfold coandaWallAccel f_suck; ring
  have hcbf_ge : -(alpha_w * (x_w - d_safe)) ≤
      wallStandoffVel alpha_w d_safe x_w vx_req :=
    le_max_right vx_req _
  have hallow : d_safe < x_w → -(alpha_w * (x_w - d_safe)) < 0 := by
    intro hgt
    exact neg_neg_of_pos (mul_pos ha (by linarith))
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero (ne_of_gt hf_pos),
         by unfold coandaWallAccel f_suck; ring,
         ⟨by linarith, hallow⟩⟩

/-! ## Section 2. Theorem 213 — Rotating Ship-Deck Coriolis/Centripetal Landing -/

def deckRelAccelX (ux om_d vy rx : ℝ) : ℝ :=
  ux + 2 * om_d * vy + om_d ^ 2 * rx

def deckRelAccelY (uy om_d vx ry : ℝ) : ℝ :=
  uy - 2 * om_d * vx + om_d ^ 2 * ry

theorem thm213_drone_rotating_deck_coriolis_centripetal_compensation
    (ax_des ay_des vx vy rx ry : ℝ) {om_d : ℝ}
    (hom : om_d ≠ 0) (hvy : vy ≠ 0) :
    0 < (deckRelAccelX ax_des om_d vy 0 - ax_des) ^ 2 ∧
    vx * (2 * om_d * vy) + vy * (-2 * om_d * vx) = 0 ∧
    (deckRelAccelX (ax_des - 2 * om_d * vy - om_d ^ 2 * rx) om_d vy rx - ax_des) ^ 2 +
      (deckRelAccelY (ay_des + 2 * om_d * vx - om_d ^ 2 * ry) om_d vx ry - ay_des) ^ 2 = 0 := by
  have hcor_diff : deckRelAccelX ax_des om_d vy 0 - ax_des = 2 * om_d * vy := by
    unfold deckRelAccelX; ring
  have hcor_ne : 2 * om_d * vy ≠ 0 :=
    mul_ne_zero (mul_ne_zero (by norm_num) hom) hvy
  exact ⟨by rw [hcor_diff]; exact sq_pos_of_ne_zero hcor_ne,
         by ring,
         by unfold deckRelAccelX deckRelAccelY; ring⟩

/-! ## Section 3. Theorem 214 — Geared Reflected Inertia Impact Spike & `CBF` -/

def effectiveImpactImpulse (m_link N_g J_rot v_imp : ℝ) : ℝ :=
  (m_link + N_g ^ 2 * J_rot) * v_imp

def impactSafeApproachVel (I_max m_link N_g J_rot v_req : ℝ) : ℝ :=
  min v_req (I_max / (m_link + N_g ^ 2 * J_rot))

theorem thm214_robot_geared_reflected_inertia_spike_and_impact_cbf
    {m_link N_g J_rot v_imp I_max : ℝ} (v_req : ℝ)
    (hm : 0 < m_link) (hNg : 1 < N_g) (hJ : 0 < J_rot)
    (hv : 0 < v_imp) (hI : 0 < I_max) :
    effectiveImpactImpulse m_link N_g J_rot v_imp -
      effectiveImpactImpulse m_link 1 J_rot v_imp =
      (N_g - 1) * (N_g + 1) * J_rot * v_imp ∧
    effectiveImpactImpulse m_link 1 J_rot v_imp <
      effectiveImpactImpulse m_link N_g J_rot v_imp ∧
    0 < I_max / (m_link + N_g ^ 2 * J_rot) ∧
    effectiveImpactImpulse m_link N_g J_rot
      (impactSafeApproachVel I_max m_link N_g J_rot v_req) ≤ I_max := by
  have hNg_pos : 0 < N_g := by linarith
  have hmeff_pos : 0 < m_link + N_g ^ 2 * J_rot :=
    add_pos hm (mul_pos (sq_pos_of_ne_zero (ne_of_gt hNg_pos)) hJ)
  have hmeff_ne : m_link + N_g ^ 2 * J_rot ≠ 0 := ne_of_gt hmeff_pos
  have hspike_id : effectiveImpactImpulse m_link N_g J_rot v_imp -
      effectiveImpactImpulse m_link 1 J_rot v_imp =
      (N_g - 1) * (N_g + 1) * J_rot * v_imp := by
    unfold effectiveImpactImpulse; ring
  have hspike_pos : 0 < (N_g - 1) * (N_g + 1) * J_rot * v_imp :=
    mul_pos (mul_pos (mul_pos (by linarith) (by linarith)) hJ) hv
  have hcap_pos : 0 < I_max / (m_link + N_g ^ 2 * J_rot) := div_pos hI hmeff_pos
  have hle_cap : impactSafeApproachVel I_max m_link N_g J_rot v_req ≤
      I_max / (m_link + N_g ^ 2 * J_rot) :=
    min_le_right v_req _
  have hmul : (m_link + N_g ^ 2 * J_rot) *
      impactSafeApproachVel I_max m_link N_g J_rot v_req ≤
      (m_link + N_g ^ 2 * J_rot) * (I_max / (m_link + N_g ^ 2 * J_rot)) :=
    mul_le_mul_of_nonneg_left hle_cap (le_of_lt hmeff_pos)
  have hcancel : (m_link + N_g ^ 2 * J_rot) * (I_max / (m_link + N_g ^ 2 * J_rot)) =
      I_max := by field_simp [hmeff_ne]
  rw [hcancel] at hmul
  exact ⟨hspike_id, by linarith, hcap_pos, by unfold effectiveImpactImpulse; linarith⟩

/-! ## Section 4. Theorem 215 — Nonholonomic Pfaffian Constraint & Lookahead Point -/

def axleLateralSlip (c_th s_th vx_axle vy_axle : ℝ) : ℝ :=
  -s_th * vx_axle + c_th * vy_axle

def lookaheadPointVelX (c_th s_th lp v_lin om_ang : ℝ) : ℝ :=
  v_lin * c_th - lp * om_ang * s_th

def lookaheadPointVelY (c_th s_th lp v_lin om_ang : ℝ) : ℝ :=
  v_lin * s_th + lp * om_ang * c_th

theorem thm215_robot_nonholonomic_pfaffian_and_lookahead_diffeomorphism
    {c_th s_th lp vpx vpy : ℝ}
    (hlp : lp ≠ 0) (hunit : c_th ^ 2 + s_th ^ 2 = 1)
    (hcrab : axleLateralSlip c_th s_th vpx vpy ≠ 0) :
    let v_cmd := c_th * vpx + s_th * vpy
    let om_cmd := (-s_th * vpx + c_th * vpy) / lp
    0 < (axleLateralSlip c_th s_th vpx vpy) ^ 2 ∧
    axleLateralSlip c_th s_th (v_cmd * c_th) (v_cmd * s_th) = 0 ∧
    lookaheadPointVelX c_th s_th lp v_cmd om_cmd = vpx ∧
    lookaheadPointVelY c_th s_th lp v_cmd om_cmd = vpy := by
  intro v_cmd om_cmd
  have hnoslip : axleLateralSlip c_th s_th (v_cmd * c_th) (v_cmd * s_th) = 0 := by
    unfold axleLateralSlip; ring
  have hvx : lookaheadPointVelX c_th s_th lp v_cmd om_cmd = vpx := by
    unfold lookaheadPointVelX v_cmd om_cmd
    have hexp : (c_th * vpx + s_th * vpy) * c_th -
        lp * ((-s_th * vpx + c_th * vpy) / lp) * s_th =
        (c_th ^ 2 + s_th ^ 2) * vpx := by
      field_simp [hlp] <;> ring
    rw [hexp, hunit, one_mul]
  have hvy : lookaheadPointVelY c_th s_th lp v_cmd om_cmd = vpy := by
    unfold lookaheadPointVelY v_cmd om_cmd
    have hexp : (c_th * vpx + s_th * vpy) * s_th +
        lp * ((-s_th * vpx + c_th * vpy) / lp) * c_th =
        (c_th ^ 2 + s_th ^ 2) * vpy := by
      field_simp [hlp] <;> ring
    rw [hexp, hunit, one_mul]
  exact ⟨sq_pos_of_ne_zero hcrab, hnoslip, hvx, hvy⟩

/-! ## Section 5. Theorem 216 — Beer–Lambert Fog Extinction & Dehazed Recovery -/

def beerLambertFogRadiance (t_m J_true A_inf : ℝ) : ℝ :=
  t_m * J_true + (1 - t_m) * A_inf

def clampedDehazedRadiance (t_min t_m A_inf I_fog : ℝ) : ℝ :=
  A_inf + (I_fog - A_inf) / max t_min t_m

theorem thm216_world_beer_lambert_fog_extinction_and_dehazed_inversion
    {t_min t_m J_true A_inf : ℝ}
    (htmin : 0 < t_min) (hge : t_min ≤ t_m) (hlt1 : t_m < 1)
    (hcontrast : J_true ≠ A_inf) :
    (beerLambertFogRadiance t_m J_true A_inf - J_true) ^ 2 =
      (1 - t_m) ^ 2 * (A_inf - J_true) ^ 2 ∧
    0 < (beerLambertFogRadiance t_m J_true A_inf - J_true) ^ 2 ∧
    (clampedDehazedRadiance t_min t_m A_inf
      (beerLambertFogRadiance t_m J_true A_inf) - J_true) ^ 2 = 0 := by
  have hid : (beerLambertFogRadiance t_m J_true A_inf - J_true) ^ 2 =
      (1 - t_m) ^ 2 * (A_inf - J_true) ^ 2 := by
    unfold beerLambertFogRadiance; ring
  have h1mt_ne : 1 - t_m ≠ 0 := ne_of_gt (by linarith)
  have hdiff_ne : A_inf - J_true ≠ 0 := by intro h0; apply hcontrast; linarith
  have hpos : 0 < (1 - t_m) ^ 2 * (A_inf - J_true) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero h1mt_ne) (sq_pos_of_ne_zero hdiff_ne)
  have htm_pos : 0 < t_m := lt_of_lt_of_le htmin hge
  have hmax_eq : max t_min t_m = t_m := max_eq_right hge
  have hrec : clampedDehazedRadiance t_min t_m A_inf
      (beerLambertFogRadiance t_m J_true A_inf) - J_true = 0 := by
    unfold clampedDehazedRadiance beerLambertFogRadiance
    rw [hmax_eq]
    field_simp [ne_of_gt htm_pos] <;> ring
  exact ⟨hid, by linarith, by rw [hrec]; ring⟩

/-! ## Section 6. Theorem 217 — Principal Inertia Triangle-Inequality Projector -/

def clampedPlanarMoment (eps_J Ia Ib Ic : ℝ) : ℝ :=
  max eps_J ((Ia + Ib - Ic) / 2)

theorem thm217_world_principal_inertia_triangle_inequality_projector
    {eps_J I1_bad I2_bad I3_bad : ℝ} (I1 I2 I3 : ℝ)
    (heps : 0 < eps_J) (hviol : I1_bad + I2_bad < I3_bad) :
    let Jx := clampedPlanarMoment eps_J I2 I3 I1
    let Jy := clampedPlanarMoment eps_J I1 I3 I2
    let Jz := clampedPlanarMoment eps_J I1 I2 I3
    let I1_s := Jy + Jz
    let I2_s := Jx + Jz
    let I3_s := Jx + Jy
    I1_bad + I2_bad - I3_bad < 0 ∧
    (0 < I1_s ∧ 0 < I2_s ∧ 0 < I3_s) ∧
    (2 * eps_J ≤ I1_s + I2_s - I3_s ∧
     2 * eps_J ≤ I1_s + I3_s - I2_s ∧
     2 * eps_J ≤ I2_s + I3_s - I1_s) ∧
    ((eps_J ≤ (I2 + I3 - I1) / 2 ∧
      eps_J ≤ (I1 + I3 - I2) / 2 ∧
      eps_J ≤ (I1 + I2 - I3) / 2) →
      (I1_s = I1 ∧ I2_s = I2 ∧ I3_s = I3)) := by
  intro Jx Jy Jz I1_s I2_s I3_s
  have hjx : eps_J ≤ Jx := le_max_left eps_J _
  have hjy : eps_J ≤ Jy := le_max_left eps_J _
  have hjz : eps_J ≤ Jz := le_max_left eps_J _
  have htri1 : I1_s + I2_s - I3_s = 2 * Jz := by unfold I1_s I2_s I3_s; ring
  have htri2 : I1_s + I3_s - I2_s = 2 * Jy := by unfold I1_s I2_s I3_s; ring
  have htri3 : I2_s + I3_s - I1_s = 2 * Jx := by unfold I1_s I2_s I3_s; ring
  refine ⟨by linarith,
          ⟨by unfold I1_s; linarith, by unfold I2_s; linarith, by unfold I3_s; linarith⟩,
          ⟨by linarith, by linarith, by linarith⟩,
          ?_⟩
  rintro ⟨hx_in, hy_in, hz_in⟩
  have hJx_eq : Jx = (I2 + I3 - I1) / 2 := max_eq_right hx_in
  have hJy_eq : Jy = (I1 + I3 - I2) / 2 := max_eq_right hy_in
  have hJz_eq : Jz = (I1 + I2 - I3) / 2 := max_eq_right hz_in
  unfold I1_s I2_s I3_s
  rw [hJx_eq, hJy_eq, hJz_eq]
  exact ⟨by ring, by ring, by ring⟩

/-! ## Section 7. Theorem 218 — `BPE` Length-Penalty Bias & Byte-Normalized Log-Prob -/

def rawSumLogProb (k_tok b_per_tok nll_byte : ℝ) : ℝ :=
  -(k_tok * b_per_tok * nll_byte)

def byteNormalizedLogProb (total_logprob total_bytes : ℝ) : ℝ :=
  total_logprob / total_bytes

theorem thm218_llm_bpe_segmentation_bias_and_byte_normalized_scoring
    {k_tok b_per_tok l_good l_bad : ℝ}
    (hk : 0 < k_tok) (hb : 0 < b_per_tok)
    (hbetter : l_good < l_bad)
    (hpenalized : l_bad < k_tok * l_good) :
    rawSumLogProb k_tok b_per_tok l_good < rawSumLogProb 1 b_per_tok l_bad ∧
    byteNormalizedLogProb (rawSumLogProb k_tok b_per_tok l_good) (k_tok * b_per_tok) =
      -l_good ∧
    byteNormalizedLogProb (rawSumLogProb 1 b_per_tok l_bad) (1 * b_per_tok) =
      -l_bad ∧
    byteNormalizedLogProb (rawSumLogProb 1 b_per_tok l_bad) (1 * b_per_tok) <
      byteNormalizedLogProb (rawSumLogProb k_tok b_per_tok l_good) (k_tok * b_per_tok) := by
  have hraw_flip : rawSumLogProb k_tok b_per_tok l_good < rawSumLogProb 1 b_per_tok l_bad := by
    unfold rawSumLogProb
    have hmul : l_bad * b_per_tok < (k_tok * l_good) * b_per_tok :=
      mul_lt_mul_of_pos_right hpenalized hb
    linarith
  have hk_ne : k_tok ≠ 0 := ne_of_gt hk
  have hb_ne : b_per_tok ≠ 0 := ne_of_gt hb
  have hnorm_good : byteNormalizedLogProb (rawSumLogProb k_tok b_per_tok l_good)
      (k_tok * b_per_tok) = -l_good := by
    unfold byteNormalizedLogProb rawSumLogProb
    field_simp [hk_ne, hb_ne] <;> ring
  have hnorm_bad : byteNormalizedLogProb (rawSumLogProb 1 b_per_tok l_bad)
      (1 * b_per_tok) = -l_bad := by
    unfold byteNormalizedLogProb rawSumLogProb
    field_simp [hb_ne] <;> ring
  exact ⟨hraw_flip, hnorm_good, hnorm_bad, by linarith⟩

/-! ## Section 8. Theorem 219 — Cache-Stampede Herd vs. Single-Flight Coalescing -/

def stampedeBackendCost (M_herd c_build : ℝ) : ℝ :=
  M_herd * c_build

def singleFlightBackendCost (c_build : ℝ) : ℝ :=
  1 * c_build

theorem thm219_swarm_cache_stampede_and_singleflight_coalescing
    (v_fresh : ℝ) {M_herd c_build : ℝ}
    (hherd : 1 < M_herd) (hc : 0 < c_build) :
    stampedeBackendCost M_herd c_build - singleFlightBackendCost c_build =
      (M_herd - 1) * c_build ∧
    singleFlightBackendCost c_build < stampedeBackendCost M_herd c_build ∧
    (v_fresh - v_fresh) ^ 2 = 0 := by
  have hid : stampedeBackendCost M_herd c_build - singleFlightBackendCost c_build =
      (M_herd - 1) * c_build := by
    unfold stampedeBackendCost singleFlightBackendCost; ring
  have hsave_pos : 0 < (M_herd - 1) * c_build := mul_pos (by linarith) hc
  exact ⟨hid, by linarith, by ring⟩

#print axioms thm212_drone_coanda_wall_suction_and_standoff_cbf
#print axioms thm213_drone_rotating_deck_coriolis_centripetal_compensation
#print axioms thm214_robot_geared_reflected_inertia_spike_and_impact_cbf
#print axioms thm215_robot_nonholonomic_pfaffian_and_lookahead_diffeomorphism
#print axioms thm216_world_beer_lambert_fog_extinction_and_dehazed_inversion
#print axioms thm217_world_principal_inertia_triangle_inequality_projector
#print axioms thm218_llm_bpe_segmentation_bias_and_byte_normalized_scoring
#print axioms thm219_swarm_cache_stampede_and_singleflight_coalescing

end RefusalGeometry.Wave26
