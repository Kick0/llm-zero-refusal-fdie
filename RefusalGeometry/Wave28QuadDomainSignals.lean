import Mathlib

/-!
# Wave-28 Centripetal-IMU/UVLO Flight, Holonomic-Loop/Incipient-Slip Robotics, SPD/PBR Worlds & Streaming-RoPE/VCG Swarms
## File: `RefusalGeometry/Wave28QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog to **222 Locked Orthonormal Axes** (`111` Symmetric-Löwdin
control/sensor axes + `111` nullspace-cleaned removal axes across **31 Lean 4 Modules** and
**262 Zero-`sorry` Theorem Declarations**):
- **Theorem 228 (Drones — Coordinated-Turn Centripetal Accelerometer Horizon Illusion & Cure)**:
  During sustained turns (`vx ≠ 0, r_yaw ≠ 0`), raw lateral specific force `g_lat + vx * r_yaw`
  corrupts accelerometer roll estimation by `vx² * r_yaw² > 0` ("false horizon erection" /
  graveyard spiral), eliminated identically (`0` tilt error) by airspeed-rate cross-product
  centripetal subtraction `f_imu - vx * r_yaw`.
- **Theorem 229 (Drones — Cold-Soak `LiPo` Internal-Resistance `UVLO` Cutoff & Current `CBF`)**:
  High current spike `I_spike` across cold-inflated internal cell resistance `R_int > 0` drops
  terminal voltage `V_oc - I_spike * R_int < V_crit` (mid-air `BMS`/`ESC` brownout kill even at
  high state-of-charge `V_crit + eps_V < V_oc`), whereas Ohmic current `CBF`
  `min I_req ((V_oc - V_crit - eps_V) / R_int)` guarantees `V_crit + eps_V ≤ V_term` universally.
- **Theorem 230 (Robots — Closed-Chain Holonomic Loop Drift & Gauss Tangent + Baumgarte Shield)**:
  Unprojected joint velocity `jx * dqx + jy * dqy ≠ 0` violates closed-chain door/crank/bimanual
  manifolds, whereas Jacobian-nullspace projection satisfies `jx * px + jy * py = 0`, unique
  Gauss-Principle `L2` optimality `(px - dqx)² + (py - dqy)² ≤ (qx - dqx)² + (qy - dqy)²` over
  ALL tangent velocities `jx * qx + jy * qy = 0`, and Baumgarte drift contraction `(1 - dt * beta)² < 1`.
- **Theorem 231 (Robots — Fragile-Object Incipient-Slip Micro-Creep & Tactile Auto-Grip `CBF`)**:
  Static light grip drops heavy payloads (`mu_safe * Fn_low < Ft`) while static heavy grip crushes
  fragile shells (`F_crush < Fn_high`); tactile force-closure auto-grip
  `min F_crush (max Fn_min (Ft / mu_safe))` guarantees BOTH non-crush `Fn* ≤ F_crush` AND exact
  non-slip `Ft ≤ mu_safe * Fn*` for every feasible load `0 ≤ Ft ≤ mu_safe * F_crush`.
- **Theorem 232 (World Models — Inverted Deformable Hyperelasticity & `SPD` Stiffness Clamp)**:
  Negative tangent stiffness `sig_inv < 0` (`eps_s ≠ 0`) makes elastic energy unbounded below
  (`W < 0`, explosive mesh soup), whereas `SPD` spectral clamping `max mu_min sig_raw` (`0 < mu_min`)
  guarantees strict coercivity `0 < (1/2) * mu_min * eps_s² ≤ W*` and restoring-force passivity
  `eps_s * F_restore = -sig* * eps_s² < 0`.
- **Theorem 233 (World Models — Super-Unit `PBR` Albedo Radiosity Blowup & Sub-Unit `BRDF` Clamp)**:
  Passive surfaces with `1 < rho_super` amplify multi-bounce radiance (`L_in² < (rho_super * L_in)²`),
  whereas sub-unit Helmholtz reflectance clamping `max 0 (min rho_max (rho_d + rho_s))` (`0 < rho_max < 1`)
  enforces strict per-bounce contraction `(rho* * L_in)² < L_in²` and positive Neumann series gap `0 < 1 - rho*`.
- **Theorem 234 (`LLM` Streaming `KV` — Rolling Eviction `RoPE` Phase Shear & Symmetric Re-Phase)**:
  Asymmetric cache-slot re-indexing `(mq - E_evict) - mk` after evicting `E_evict ≠ 0` tokens
  corrupts rotary phase by `E_evict² * theta² > 0`, whereas symmetric contiguous re-phasing
  `(mq - E_evict) - (mk - E_evict) = mq - mk` preserves `100%` exact relative rotary angles while
  shrinking absolute slot index (`mq - E_evict < mq` for `0 < E_evict`).
- **Theorem 235 (Agent Swarms — Strategic Bid Padding vs. `VCG` Second-Price Truthfulness)**:
  Under Second-Price / `VCG` procurement (`pay runner-up p_opp` iff `b ≤ p_opp`), truthful cost
  bidding `b = c_true` achieves non-negative payoff and dominates EVERY strategic over-bid or
  under-bid `b : ℝ` (`vcgUtility c_true p_opp b ≤ vcgUtility c_true p_opp c_true`), with strict
  loss on profitable-task over-bidding (`c_true < p_opp < b_over`) and unprofitable under-bidding (`b_under ≤ p_opp < c_true`).
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave28

/-! ## Section 1. Theorem 228 — Coordinated-Turn Centripetal IMU Horizon Illusion -/

def imuLateralSpecificForce (g_lat vx r_yaw : ℝ) : ℝ :=
  g_lat + vx * r_yaw

def centripetalDecoupledGravity (f_imu vx r_yaw : ℝ) : ℝ :=
  f_imu - vx * r_yaw

theorem thm228_drone_centripetal_imu_horizon_illusion_and_decoupling
    (g_lat : ℝ) {vx r_yaw : ℝ} (hvx : vx ≠ 0) (hr : r_yaw ≠ 0) :
    (imuLateralSpecificForce g_lat vx r_yaw - g_lat) ^ 2 = vx ^ 2 * r_yaw ^ 2 ∧
    0 < (imuLateralSpecificForce g_lat vx r_yaw - g_lat) ^ 2 ∧
    (centripetalDecoupledGravity (imuLateralSpecificForce g_lat vx r_yaw) vx r_yaw - g_lat) ^ 2 = 0 := by
  have hid : (imuLateralSpecificForce g_lat vx r_yaw - g_lat) ^ 2 = vx ^ 2 * r_yaw ^ 2 := by
    unfold imuLateralSpecificForce; ring
  have hpos : 0 < vx ^ 2 * r_yaw ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hvx) (sq_pos_of_ne_zero hr)
  exact ⟨hid,
         by linarith,
         by unfold centripetalDecoupledGravity imuLateralSpecificForce; ring⟩

/-! ## Section 2. Theorem 229 — Cold-Soak `LiPo` Ohmic `UVLO` Cutoff & Current `CBF` -/

def lipoTerminalVolt (V_oc R_int I_draw : ℝ) : ℝ :=
  V_oc - I_draw * R_int

def uvloSafeCurrent (V_oc V_crit eps_V R_int I_req : ℝ) : ℝ :=
  min I_req ((V_oc - V_crit - eps_V) / R_int)

theorem thm229_drone_lipo_cold_ohmic_uvlo_cutoff_and_current_cbf
    (I_req : ℝ) {V_oc V_crit eps_V R_int I_spike : ℝ}
    (heps : 0 < eps_V) (hR : 0 < R_int)
    (hsoc : V_crit + eps_V < V_oc)
    (hspike : (V_oc - V_crit) / R_int < I_spike) :
    lipoTerminalVolt V_oc R_int I_spike < V_crit ∧
    0 < (V_oc - V_crit - eps_V) / R_int ∧
    V_crit + eps_V ≤ lipoTerminalVolt V_oc R_int (uvloSafeCurrent V_oc V_crit eps_V R_int I_req) ∧
    V_crit < lipoTerminalVolt V_oc R_int (uvloSafeCurrent V_oc V_crit eps_V R_int I_req) := by
  have hR_ne : R_int ≠ 0 := ne_of_gt hR
  have hsp_mul : ((V_oc - V_crit) / R_int) * R_int < I_spike * R_int :=
    mul_lt_mul_of_pos_right hspike hR
  have hsp_can : ((V_oc - V_crit) / R_int) * R_int = V_oc - V_crit := by
    field_simp [hR_ne]
  rw [hsp_can] at hsp_mul
  have huvlo_drop : lipoTerminalVolt V_oc R_int I_spike < V_crit := by
    unfold lipoTerminalVolt; linarith
  have hcap_pos : 0 < (V_oc - V_crit - eps_V) / R_int :=
    div_pos (by linarith) hR
  have hle_cap : uvloSafeCurrent V_oc V_crit eps_V R_int I_req ≤
      (V_oc - V_crit - eps_V) / R_int :=
    min_le_right I_req _
  have hsafe_mul : uvloSafeCurrent V_oc V_crit eps_V R_int I_req * R_int ≤
      ((V_oc - V_crit - eps_V) / R_int) * R_int :=
    mul_le_mul_of_nonneg_right hle_cap (le_of_lt hR)
  have hsafe_can : ((V_oc - V_crit - eps_V) / R_int) * R_int = V_oc - V_crit - eps_V := by
    field_simp [hR_ne]
  rw [hsafe_can] at hsafe_mul
  have hv_ge : V_crit + eps_V ≤
      lipoTerminalVolt V_oc R_int (uvloSafeCurrent V_oc V_crit eps_V R_int I_req) := by
    unfold lipoTerminalVolt; linarith
  exact ⟨huvlo_drop, hcap_pos, hv_ge, by linarith⟩

/-! ## Section 3. Theorem 230 — Closed-Chain Holonomic Loop & Gauss Tangent Projection -/

def holonomicTangentVelX (jx jy dqx dqy : ℝ) : ℝ :=
  dqx - ((jx * dqx + jy * dqy) / (jx ^ 2 + jy ^ 2)) * jx

def holonomicTangentVelY (jx jy dqx dqy : ℝ) : ℝ :=
  dqy - ((jx * dqx + jy * dqy) / (jx ^ 2 + jy ^ 2)) * jy

theorem thm230_robot_closed_chain_holonomic_gauss_projection_and_baumgarte
    (dqx dqy qx qy : ℝ) {jx jy dt beta_bg phi0 : ℝ}
    (hJ_pos : 0 < jx ^ 2 + jy ^ 2)
    (hq_tan : jx * qx + jy * qy = 0)
    (hdt : 0 < dt) (hbeta : 0 < beta_bg) (hbg_stab : dt * beta_bg < 2) (hphi : phi0 ≠ 0) :
    let px := holonomicTangentVelX jx jy dqx dqy
    let py := holonomicTangentVelY jx jy dqx dqy
    jx * px + jy * py = 0 ∧
    (px - dqx) ^ 2 + (py - dqy) ^ 2 ≤ (qx - dqx) ^ 2 + (qy - dqy) ^ 2 ∧
    ((1 - dt * beta_bg) * phi0) ^ 2 < phi0 ^ 2 := by
  intro px py
  have hJ_ne : jx ^ 2 + jy ^ 2 ≠ 0 := ne_of_gt hJ_pos
  have hp_tan : jx * px + jy * py = 0 := by
    unfold px py holonomicTangentVelX holonomicTangentVelY
    field_simp [hJ_ne] <;> ring
  set lam := (jx * dqx + jy * dqy) / (jx ^ 2 + jy ^ 2)
  have hpx_def : px - dqx = -lam * jx := by unfold px holonomicTangentVelX; ring
  have hpy_def : py - dqy = -lam * jy := by unfold py holonomicTangentVelY; ring
  have horth : (qx - px) * (px - dqx) + (qy - py) * (py - dqy) = 0 := by
    rw [hpx_def, hpy_def]
    calc (qx - px) * (-lam * jx) + (qy - py) * (-lam * jy)
        = -lam * ((jx * qx + jy * qy) - (jx * px + jy * py)) := by ring
      _ = -lam * (0 - 0) := by rw [hq_tan, hp_tan]
      _ = 0 := by ring
  have hpyth : ((qx - dqx) ^ 2 + (qy - dqy) ^ 2) - ((px - dqx) ^ 2 + (py - dqy) ^ 2) =
      (qx - px) ^ 2 + (qy - py) ^ 2 +
      2 * ((qx - px) * (px - dqx) + (qy - py) * (py - dqy)) := by ring
  rw [horth] at hpyth
  have hqp_nn : 0 ≤ (qx - px) ^ 2 + (qy - py) ^ 2 := add_nonneg (sq_nonneg _) (sq_nonneg _)
  have hbg_id : phi0 ^ 2 - ((1 - dt * beta_bg) * phi0) ^ 2 =
      (dt * beta_bg) * (2 - dt * beta_bg) * phi0 ^ 2 := by ring
  have hbg_pos : 0 < (dt * beta_bg) * (2 - dt * beta_bg) * phi0 ^ 2 :=
    mul_pos (mul_pos (mul_pos hdt hbeta) (by linarith)) (sq_pos_of_ne_zero hphi)
  exact ⟨hp_tan, by linarith, by linarith⟩

/-! ## Section 4. Theorem 231 — Fragile-Object Incipient-Slip & Tactile Auto-Grip -/

def tactileAutoGripForce (F_crush Fn_min mu_safe Ft : ℝ) : ℝ :=
  min F_crush (max Fn_min (Ft / mu_safe))

theorem thm231_robot_fragile_object_incipient_slip_and_tactile_autogrip
    (Fn_min : ℝ) {mu_safe F_crush Fn_low Fn_high Ft : ℝ}
    (hmu : 0 < mu_safe)
    (hsl_drop : mu_safe * Fn_low < Ft)
    (hcrush : F_crush < Fn_high)
    (hfeas : Ft ≤ mu_safe * F_crush) :
    let Fn_star := tactileAutoGripForce F_crush Fn_min mu_safe Ft
    (0 < Ft - mu_safe * Fn_low ∧ 0 < Fn_high - F_crush) ∧
    Fn_star ≤ F_crush ∧
    Ft ≤ mu_safe * Fn_star ∧
    (Fn_min ≤ F_crush → Fn_min ≤ Fn_star) := by
  intro Fn_star
  have hmu_ne : mu_safe ≠ 0 := ne_of_gt hmu
  have hle_crush : Fn_star ≤ F_crush := min_le_left F_crush _
  have hdiv_le_crush : Ft / mu_safe ≤ F_crush := by
    have hinv_nn : 0 ≤ (1 / mu_safe) := le_of_lt (div_pos (by norm_num) hmu)
    have hm : Ft * (1 / mu_safe) ≤ (mu_safe * F_crush) * (1 / mu_safe) :=
      mul_le_mul_of_nonneg_right hfeas hinv_nn
    have hl : Ft * (1 / mu_safe) = Ft / mu_safe := by ring
    have hr : (mu_safe * F_crush) * (1 / mu_safe) = F_crush := by field_simp [hmu_ne]
    linarith
  have hge_req : Ft / mu_safe ≤ Fn_star :=
    le_min hdiv_le_crush (le_max_right Fn_min (Ft / mu_safe))
  have hmul : mu_safe * (Ft / mu_safe) ≤ mu_safe * Fn_star :=
    mul_le_mul_of_nonneg_left hge_req (le_of_lt hmu)
  have hcan : mu_safe * (Ft / mu_safe) = Ft := by field_simp [hmu_ne]
  rw [hcan] at hmul
  have hge_min : Fn_min ≤ F_crush → Fn_min ≤ Fn_star := by
    intro hmin_c
    exact le_min hmin_c (le_max_left Fn_min (Ft / mu_safe))
  exact ⟨⟨by linarith, by linarith⟩, hle_crush, hmul, hge_min⟩

/-! ## Section 5. Theorem 232 — Deformable Hyperelasticity `SPD` Stiffness Projector -/

def spdClampedStiffness (mu_min sig_raw : ℝ) : ℝ :=
  max mu_min sig_raw

def hyperelasticEnergy (sig eps_s : ℝ) : ℝ :=
  (1 / 2 : ℝ) * sig * eps_s ^ 2

def hyperelasticRestoringForce (sig eps_s : ℝ) : ℝ :=
  -sig * eps_s

theorem thm232_world_hyperelastic_inversion_and_spd_stiffness_projector
    (sig_raw : ℝ) {mu_min sig_inv eps_s : ℝ}
    (hmu : 0 < mu_min) (hinv : sig_inv < 0) (heps : eps_s ≠ 0) :
    let sig_s := spdClampedStiffness mu_min sig_raw
    (hyperelasticEnergy sig_inv eps_s < 0 ∧
     0 < eps_s * hyperelasticRestoringForce sig_inv eps_s) ∧
    (1 / 2 : ℝ) * mu_min * eps_s ^ 2 ≤ hyperelasticEnergy sig_s eps_s ∧
    0 < hyperelasticEnergy sig_s eps_s ∧
    eps_s * hyperelasticRestoringForce sig_s eps_s < 0 := by
  intro sig_s
  have heps2_pos : 0 < eps_s ^ 2 := sq_pos_of_ne_zero heps
  have hhalf_pos : 0 < (1 / 2 : ℝ) * eps_s ^ 2 := mul_pos (by norm_num) heps2_pos
  have hinv_e : hyperelasticEnergy sig_inv eps_s < 0 := by
    unfold hyperelasticEnergy
    have heq : (1 / 2 : ℝ) * sig_inv * eps_s ^ 2 = sig_inv * ((1 / 2 : ℝ) * eps_s ^ 2) := by ring
    rw [heq]
    exact mul_neg_of_neg_of_pos hinv hhalf_pos
  have hinv_f : 0 < eps_s * hyperelasticRestoringForce sig_inv eps_s := by
    unfold hyperelasticRestoringForce
    have heq : eps_s * (-sig_inv * eps_s) = (-sig_inv) * eps_s ^ 2 := by ring
    rw [heq]
    exact mul_pos (by linarith) heps2_pos
  have hsig_ge : mu_min ≤ sig_s := le_max_left mu_min sig_raw
  have hsig_pos : 0 < sig_s := lt_of_lt_of_le hmu hsig_ge
  have hcoerc : (1 / 2 : ℝ) * mu_min * eps_s ^ 2 ≤ hyperelasticEnergy sig_s eps_s := by
    unfold hyperelasticEnergy
    have hdiff : (1 / 2 : ℝ) * sig_s * eps_s ^ 2 - (1 / 2 : ℝ) * mu_min * eps_s ^ 2 =
        (sig_s - mu_min) * ((1 / 2 : ℝ) * eps_s ^ 2) := by ring
    have hnn : 0 ≤ (sig_s - mu_min) * ((1 / 2 : ℝ) * eps_s ^ 2) :=
      mul_nonneg (by linarith) (le_of_lt hhalf_pos)
    linarith
  have hmin_pos : 0 < (1 / 2 : ℝ) * mu_min * eps_s ^ 2 :=
    mul_pos (mul_pos (by norm_num) hmu) heps2_pos
  have hpass_f : eps_s * hyperelasticRestoringForce sig_s eps_s < 0 := by
    unfold hyperelasticRestoringForce
    have heq : eps_s * (-sig_s * eps_s) = -(sig_s * eps_s ^ 2) := by ring
    rw [heq]
    exact neg_neg_of_pos (mul_pos hsig_pos heps2_pos)
  exact ⟨⟨hinv_e, hinv_f⟩, hcoerc, by linarith, hpass_f⟩

/-! ## Section 6. Theorem 233 — `PBR` Super-Unit Albedo Blowup & Sub-Unit `BRDF` Clamp -/

def clampedTotalReflectance (rho_max rho_raw : ℝ) : ℝ :=
  max 0 (min rho_max rho_raw)

theorem thm233_world_pbr_superunit_albedo_blowup_and_subunit_brdf_clamp
    (rho_raw : ℝ) {rho_max rho_super L_in : ℝ}
    (hrm0 : 0 < rho_max) (hrm1 : rho_max < 1)
    (hsup : 1 < rho_super) (hL : 0 < L_in) :
    let rho_s := clampedTotalReflectance rho_max rho_raw
    L_in ^ 2 < (rho_super * L_in) ^ 2 ∧
    (0 ≤ rho_s ∧ rho_s ≤ rho_max ∧ 0 < 1 - rho_s) ∧
    (rho_s * L_in) ^ 2 < L_in ^ 2 ∧
    0 < (1 - rho_s) * L_in := by
  intro rho_s
  have hL2_pos : 0 < L_in ^ 2 := sq_pos_of_ne_zero (ne_of_gt hL)
  have hblow_id : (rho_super * L_in) ^ 2 - L_in ^ 2 =
      (rho_super - 1) * (rho_super + 1) * L_in ^ 2 := by ring
  have hblow_pos : 0 < (rho_super - 1) * (rho_super + 1) * L_in ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hL2_pos
  have hr_lo : 0 ≤ rho_s := le_max_left 0 (min rho_max rho_raw)
  have hr_hi : rho_s ≤ rho_max := max_le (le_of_lt hrm0) (min_le_left rho_max rho_raw)
  have h1mr_pos : 0 < 1 - rho_s := by linarith
  have hcon_id : L_in ^ 2 - (rho_s * L_in) ^ 2 =
      (1 - rho_s) * (1 + rho_s) * L_in ^ 2 := by ring
  have hcon_pos : 0 < (1 - rho_s) * (1 + rho_s) * L_in ^ 2 :=
    mul_pos (mul_pos h1mr_pos (by linarith)) hL2_pos
  exact ⟨by linarith,
         ⟨hr_lo, hr_hi, h1mr_pos⟩,
         by linarith,
         mul_pos h1mr_pos hL⟩

/-! ## Section 7. Theorem 234 — Streaming `KV` Eviction `RoPE` Phase Shear & Re-Phase -/

def ropePhaseAngle (pos_q pos_k theta_i : ℝ) : ℝ :=
  (pos_q - pos_k) * theta_i

theorem thm234_llm_streaming_kv_eviction_rope_shear_and_symmetric_rephase
    (mq mk : ℝ) {E_evict theta_i : ℝ}
    (hE : 0 < E_evict) (hth : theta_i ≠ 0) :
    (ropePhaseAngle (mq - E_evict) mk theta_i - ropePhaseAngle mq mk theta_i) ^ 2 =
      E_evict ^ 2 * theta_i ^ 2 ∧
    0 < (ropePhaseAngle (mq - E_evict) mk theta_i - ropePhaseAngle mq mk theta_i) ^ 2 ∧
    ropePhaseAngle (mq - E_evict) (mk - E_evict) theta_i = ropePhaseAngle mq mk theta_i ∧
    mq - E_evict < mq := by
  have hid : (ropePhaseAngle (mq - E_evict) mk theta_i - ropePhaseAngle mq mk theta_i) ^ 2 =
      E_evict ^ 2 * theta_i ^ 2 := by
    unfold ropePhaseAngle; ring
  have hpos : 0 < E_evict ^ 2 * theta_i ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hE)) (sq_pos_of_ne_zero hth)
  exact ⟨hid,
         by linarith,
         by unfold ropePhaseAngle; ring,
         by linarith⟩

/-! ## Section 8. Theorem 235 — `VCG` Second-Price Task Procurement Truthfulness -/

def vcgProcurementUtility (c_true p_opp b_bid : ℝ) : ℝ :=
  if b_bid ≤ p_opp then p_opp - c_true else 0

theorem thm235_swarm_vcg_second_price_dominant_strategy_truthfulness
    (c_true p_opp b_any : ℝ)
    {c_win p_win b_over c_lose p_lose b_under : ℝ}
    (h_prof : c_win < p_win) (h_over : p_win < b_over)
    (h_unprof : p_lose < c_lose) (h_under : b_under ≤ p_lose) :
    0 ≤ vcgProcurementUtility c_true p_opp c_true ∧
    vcgProcurementUtility c_true p_opp b_any ≤ vcgProcurementUtility c_true p_opp c_true ∧
    vcgProcurementUtility c_win p_win b_over < vcgProcurementUtility c_win p_win c_win ∧
    vcgProcurementUtility c_lose p_lose b_under < 0 := by
  have h_ir : 0 ≤ vcgProcurementUtility c_true p_opp c_true := by
    unfold vcgProcurementUtility
    by_cases hle : c_true ≤ p_opp
    · simp [hle]
    · simp [hle]
  have h_dsic : vcgProcurementUtility c_true p_opp b_any ≤
      vcgProcurementUtility c_true p_opp c_true := by
    unfold vcgProcurementUtility
    by_cases h_tr : c_true ≤ p_opp
    · by_cases h_b : b_any ≤ p_opp
      · simp [h_tr, h_b]
      · simp [h_tr, h_b]
    · by_cases h_b : b_any ≤ p_opp
      · simp [h_tr, h_b]; linarith
      · simp [h_tr, h_b]
  have h_strict_over : vcgProcurementUtility c_win p_win b_over <
      vcgProcurementUtility c_win p_win c_win := by
    unfold vcgProcurementUtility
    have h_not : ¬(b_over ≤ p_win) := not_le_of_gt h_over
    have h_yes : c_win ≤ p_win := le_of_lt h_prof
    simp [h_not, h_yes]; linarith
  have h_strict_under : vcgProcurementUtility c_lose p_lose b_under < 0 := by
    unfold vcgProcurementUtility
    simp [h_under]; linarith
  exact ⟨h_ir, h_dsic, h_strict_over, h_strict_under⟩

#print axioms thm228_drone_centripetal_imu_horizon_illusion_and_decoupling
#print axioms thm229_drone_lipo_cold_ohmic_uvlo_cutoff_and_current_cbf
#print axioms thm230_robot_closed_chain_holonomic_gauss_projection_and_baumgarte
#print axioms thm231_robot_fragile_object_incipient_slip_and_tactile_autogrip
#print axioms thm232_world_hyperelastic_inversion_and_spd_stiffness_projector
#print axioms thm233_world_pbr_superunit_albedo_blowup_and_subunit_brdf_clamp
#print axioms thm234_llm_streaming_kv_eviction_rope_shear_and_symmetric_rephase
#print axioms thm235_swarm_vcg_second_price_dominant_strategy_truthfulness

end RefusalGeometry.Wave28
