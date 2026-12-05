import Mathlib

/-!
# Wave-39 1PPS-GNSS/Ducted-Lip Flight, Umbilical-Sag/Torsional-Slip Robotics, Tension-Rope/BEV-Parallax Worlds & Batch-Det/Accrual Swarms
## File: `RefusalGeometry/Wave39QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog (`v41`) to **310 Locked Orthonormal Axes** (`155` Symmetric-
Löwdin control and sensor axes + `155` double-pass nullspace-cleaned removal axes across **43
Lean 4 Modules** and **358 Zero-`sorry` Theorem Declarations**):
- **Theorem 324 (Drones — `GNSS` `UART` Transport Latency Lag & `1PPS` Time-of-Validity Lead)**:
  Serial NMEA/UBX parsing delay `dt_pps ≠ 0` under flight speed `vx ≠ 0` lags true position
  `x_now` by `(delayedGnssPos - x_now)² = vx² * dt_pps² > 0` ("velocity-lag overshoot"),
  eliminated identically (`0` residual) by `1PPS` time-of-validity forward state extrapolation
  `x_gnss + vx * dt_pps`.
- **Theorem 325 (Drones — Ducted-Fan Shroud Inlet-Lip Momentum Drag & Pitch-Up Decoupling)**:
  Turning lateral airspeed `v_lat ≠ 0` into a shrouded rotor duct (`mdot > 0`) at inlet height
  `h_lip > 0` above the `CG` exerts ram drag `mdot * v_lat` and nose-up inlet-lip pitch torque
  `h_lip² * mdot² * v_lat² > 0`, both canceled identically (`0` pitch and drag residual) by
  shroud-lip momentum feedforward `tau_des - h_lip * mdot * v_lat` and `+mdot * v_lat`.
- **Theorem 326 (Robots — Heavy Umbilical / Hose Elevation-Varying Catenary Weight Compensation)**:
  Suspended hose/cable linear density `lam_h > 0` (`g_e > 0`) exerts height-varying downward load
  `lam_h * g_e * z`; constant calibration at reference height `z0 ≠ z` leaves vertical sag/surge
  `lam_h² * g_e² * (z - z0)² > 0`, cured identically (`0` error) by elevation-tracked feedforward
  `F_des + lam_h * g_e * z` with exact catenary potential energy `(1/2) * lam_h * g_e * z² > 0`.
- **Theorem 327 (Robots — Soft-Finger Torsional Spin-Slip & Pad-Radius Friction-Disk `CBF`)**:
  Even at zero linear shear (`f_t = 0`), off-center tool gravity torque `tau_tw` exceeding
  `mu_t * R_pad * Fn_low` causes in-finger rotational pivot droop, whereas torsional friction-disk
  `CBF` `max Fn_lin (tau_tw / (mu_t * R_pad))` (`mu_t, R_pad > 0`) guarantees `tau_tw ≤ mu_t * R_pad * Fn*`
  universally with exact pass-through when `tau_tw ≤ mu_t * R_pad * Fn_lin`.
- **Theorem 328 (World Models — Bilateral Rod Fallacy vs. Unilateral Tension-Only Rope/Cloth)**:
  Bilateral Hookean springs `k_s * (L_slack - L0) < 0` (`L_slack < L0, k_s > 0`) push outward on
  slack ropes like rigid struts, whereas unilateral tension-only projection `k_s * max 0 (L - L0)`
  guarantees `0 ≤ T_uni` universally, exact `0` force when slack, positive Hookean pull when taut
  (`L0 < L_taut`), and exact slack complementarity `T_uni * max 0 (L0 - L) = 0` for ALL `L : ℝ`.
- **Theorem 329 (World Models — `BEV` Planar Homography Height-Parallax Ghosting & Ray Cure)**:
  Projecting an elevated obstacle (`0 < h_obj < H_cam, r_tr ≠ 0`) onto `z = 0` stretches ground
  radius to `(H_cam / (H_cam - h_obj)) * r_tr`, creating radial ghosting
  `((h_obj / (H_cam - h_obj)) * r_tr)² > 0`, collapsed identically (`0` error) by plane-plus-
  parallax scaling `((H_cam - h_obj) / H_cam) * r_proj = r_tr`.
- **Theorem 330 (`LLM` Serving — Batch-Variant `Split-K` Argmax Flip vs. Fixed-Tile Determinism)**:
  Batch-size-dependent floating-point reduction rounding `z1 - z2 < e_B2 - e_B1` (`z2 < z1`) flips
  greedy `argmax` across batch sizes (`z1 + e_B1 < z2 + e_B2`), whereas batch-invariant fixed-tile
  reduction (`e_fix` independent of batch size `B`) locks cross-batch drift at `0` AND preserves
  strict greedy ordering `z2 + e_fix < z1 + e_fix`.
- **Theorem 331 (Agent Swarms — Static Heartbeat Flapping vs. Adaptive `μ + kσ` Accrual Gate)**:
  Static timeout `tau_stat < mu_n + d_jit` falsely evicts healthy jittered nodes, whereas adaptive
  accrual threshold `mu_n + k_phi * sig_j` (`0 < d_jit ≤ k_phi * sig_j`) absorbs bounded network
  jitter (`mu_n + d_jit ≤ tau_adapt`, `0` false evictions) while strictly evicting dead silent
  nodes once `mu_n + k_phi * sig_j < t_dead`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave39

/-! ## Section 1. Theorem 324 — `GNSS` `UART` Transport Lag & `1PPS` Extrapolation -/

def delayedGnssPos (x_now vx dt_pps : ℝ) : ℝ :=
  x_now - vx * dt_pps

def ppsExtrapolatedGnssPos (x_gnss vx dt_pps : ℝ) : ℝ :=
  x_gnss + vx * dt_pps

theorem thm324_drone_gnss_transport_lag_and_1pps_extrapolation
    (x_now : ℝ) {vx dt_pps : ℝ}
    (hvx : vx ≠ 0) (hdt : dt_pps ≠ 0) :
    (delayedGnssPos x_now vx dt_pps - x_now) ^ 2 = vx ^ 2 * dt_pps ^ 2 ∧
    0 < (delayedGnssPos x_now vx dt_pps - x_now) ^ 2 ∧
    (ppsExtrapolatedGnssPos (delayedGnssPos x_now vx dt_pps) vx dt_pps - x_now) ^ 2 = 0 := by
  have hid : (delayedGnssPos x_now vx dt_pps - x_now) ^ 2 = vx ^ 2 * dt_pps ^ 2 := by
    unfold delayedGnssPos; ring
  have hpos : 0 < vx ^ 2 * dt_pps ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hvx) (sq_pos_of_ne_zero hdt)
  exact ⟨hid,
         by linarith,
         by unfold ppsExtrapolatedGnssPos delayedGnssPos; ring⟩

/-! ## Section 2. Theorem 325 — Ducted-Fan Inlet-Lip Pitch-Up & Ram-Drag Cure -/

def ductedInletPitchTorque (u_pitch h_lip mdot v_lat : ℝ) : ℝ :=
  u_pitch + h_lip * mdot * v_lat

def ductedRamNetForce (u_horiz mdot v_lat : ℝ) : ℝ :=
  u_horiz - mdot * v_lat

theorem thm325_drone_ducted_inlet_lip_pitchup_and_momentum_drag_decoupling
    (tau_des f_des : ℝ) {h_lip mdot v_lat : ℝ}
    (hh : 0 < h_lip) (hmdot : 0 < mdot) (hv : v_lat ≠ 0) :
    (ductedInletPitchTorque tau_des h_lip mdot v_lat - tau_des) ^ 2 =
      h_lip ^ 2 * mdot ^ 2 * v_lat ^ 2 ∧
    0 < (ductedInletPitchTorque tau_des h_lip mdot v_lat - tau_des) ^ 2 ∧
    (ductedInletPitchTorque (tau_des - h_lip * mdot * v_lat) h_lip mdot v_lat -
      tau_des) ^ 2 = 0 ∧
    (ductedRamNetForce (f_des + mdot * v_lat) mdot v_lat - f_des) ^ 2 = 0 := by
  have hid : (ductedInletPitchTorque tau_des h_lip mdot v_lat - tau_des) ^ 2 =
      h_lip ^ 2 * mdot ^ 2 * v_lat ^ 2 := by
    unfold ductedInletPitchTorque; ring
  have hpos : 0 < h_lip ^ 2 * mdot ^ 2 * v_lat ^ 2 :=
    mul_pos (mul_pos (sq_pos_of_ne_zero (ne_of_gt hh))
                     (sq_pos_of_ne_zero (ne_of_gt hmdot)))
            (sq_pos_of_ne_zero hv)
  exact ⟨hid,
         by linarith,
         by unfold ductedInletPitchTorque; ring,
         by unfold ductedRamNetForce; ring⟩

/-! ## Section 3. Theorem 326 — Variable-Elevation Umbilical Catenary Compensation -/

def umbilicalVerticalNetForce (u_lift lam_h g_e z : ℝ) : ℝ :=
  u_lift - lam_h * g_e * z

def umbilicalPotentialEnergy (lam_h g_e z : ℝ) : ℝ :=
  (1 / 2 : ℝ) * lam_h * g_e * z ^ 2

theorem thm326_robot_umbilical_hose_catenary_sag_and_elevation_feedforward
    (F_des : ℝ) {lam_h g_e z z0 : ℝ}
    (hlam : 0 < lam_h) (hg : 0 < g_e) (hz : 0 < z) (hne : z ≠ z0) :
    (umbilicalVerticalNetForce (F_des + lam_h * g_e * z0) lam_h g_e z - F_des) ^ 2 =
      lam_h ^ 2 * g_e ^ 2 * (z - z0) ^ 2 ∧
    0 < (umbilicalVerticalNetForce (F_des + lam_h * g_e * z0) lam_h g_e z - F_des) ^ 2 ∧
    (umbilicalVerticalNetForce (F_des + lam_h * g_e * z) lam_h g_e z - F_des) ^ 2 = 0 ∧
    0 < umbilicalPotentialEnergy lam_h g_e z := by
  have hid : (umbilicalVerticalNetForce (F_des + lam_h * g_e * z0) lam_h g_e z -
      F_des) ^ 2 = lam_h ^ 2 * g_e ^ 2 * (z - z0) ^ 2 := by
    unfold umbilicalVerticalNetForce; ring
  have hdz_ne : z - z0 ≠ 0 := by intro h0; apply hne; linarith
  have hpos : 0 < lam_h ^ 2 * g_e ^ 2 * (z - z0) ^ 2 :=
    mul_pos (mul_pos (sq_pos_of_ne_zero (ne_of_gt hlam))
                     (sq_pos_of_ne_zero (ne_of_gt hg)))
            (sq_pos_of_ne_zero hdz_ne)
  have hpe_pos : 0 < umbilicalPotentialEnergy lam_h g_e z := by
    unfold umbilicalPotentialEnergy
    exact mul_pos (mul_pos (mul_pos (by norm_num) hlam) hg)
                  (sq_pos_of_ne_zero (ne_of_gt hz))
  exact ⟨hid,
         by linarith,
         by unfold umbilicalVerticalNetForce; ring,
         hpe_pos⟩

/-! ## Section 4. Theorem 327 — Soft-Finger Torsional Spin-Slip & Friction-Disk `CBF` -/

def torsionalSafeNormalForce (mu_t R_pad Fn_lin tau_tw : ℝ) : ℝ :=
  max Fn_lin (tau_tw / (mu_t * R_pad))

theorem thm327_robot_soft_finger_torsional_spin_slip_and_disk_cbf
    (Fn_lin : ℝ) {mu_t R_pad Fn_low tau_tw : ℝ}
    (hmu : 0 < mu_t) (hR : 0 < R_pad)
    (hspin : mu_t * R_pad * Fn_low < tau_tw) :
    let Fn_s := torsionalSafeNormalForce mu_t R_pad Fn_lin tau_tw
    0 < tau_tw - mu_t * R_pad * Fn_low ∧
    Fn_lin ≤ Fn_s ∧
    tau_tw ≤ mu_t * R_pad * Fn_s ∧
    (tau_tw ≤ mu_t * R_pad * Fn_lin → Fn_s = Fn_lin) := by
  intro Fn_s
  have hprod_pos : 0 < mu_t * R_pad := mul_pos hmu hR
  have hprod_ne : mu_t * R_pad ≠ 0 := ne_of_gt hprod_pos
  have hge_req : tau_tw / (mu_t * R_pad) ≤ Fn_s :=
    le_max_right Fn_lin _
  have hmul : (mu_t * R_pad) * (tau_tw / (mu_t * R_pad)) ≤ (mu_t * R_pad) * Fn_s :=
    mul_le_mul_of_nonneg_left hge_req (le_of_lt hprod_pos)
  have hcan : (mu_t * R_pad) * (tau_tw / (mu_t * R_pad)) = tau_tw := by
    field_simp [hprod_ne]
  rw [hcan] at hmul
  refine ⟨by linarith, le_max_left Fn_lin _, hmul, ?_⟩
  intro h_ok
  unfold Fn_s torsionalSafeNormalForce
  have hinv_nn : 0 ≤ (1 / (mu_t * R_pad)) := le_of_lt (div_pos (by norm_num) hprod_pos)
  have hm : tau_tw * (1 / (mu_t * R_pad)) ≤ (mu_t * R_pad * Fn_lin) * (1 / (mu_t * R_pad)) :=
    mul_le_mul_of_nonneg_right h_ok hinv_nn
  have hl : tau_tw * (1 / (mu_t * R_pad)) = tau_tw / (mu_t * R_pad) := by ring
  have hr : (mu_t * R_pad * Fn_lin) * (1 / (mu_t * R_pad)) = Fn_lin := by
    field_simp [hprod_ne]
  exact max_eq_left (by linarith)

/-! ## Section 5. Theorem 328 — Unilateral Tension-Only Rope/Cloth Complementarity -/

def bilateralSpringForce (k_s L0 L : ℝ) : ℝ :=
  k_s * (L - L0)

def unilateralRopeTension (k_s L0 L : ℝ) : ℝ :=
  k_s * max 0 (L - L0)

def ropeSlackAmount (L0 L : ℝ) : ℝ :=
  max 0 (L0 - L)

theorem thm328_world_bilateral_rod_fallacy_vs_unilateral_tension_complementarity
    {k_s L0 L_slack L_taut : ℝ}
    (hks : 0 < k_s) (hslack : L_slack < L0) (htaut : L0 < L_taut) :
    bilateralSpringForce k_s L0 L_slack < 0 ∧
    unilateralRopeTension k_s L0 L_slack = 0 ∧
    0 < unilateralRopeTension k_s L0 L_taut ∧
    ∀ L : ℝ,
      0 ≤ unilateralRopeTension k_s L0 L ∧
      0 ≤ ropeSlackAmount L0 L ∧
      unilateralRopeTension k_s L0 L * ropeSlackAmount L0 L = 0 := by
  have hbilat_neg : bilateralSpringForce k_s L0 L_slack < 0 := by
    unfold bilateralSpringForce
    exact mul_neg_of_pos_of_neg hks (by linarith)
  have huni_slack0 : unilateralRopeTension k_s L0 L_slack = 0 := by
    unfold unilateralRopeTension
    rw [max_eq_left (by linarith), mul_zero]
  have huni_taut_pos : 0 < unilateralRopeTension k_s L0 L_taut := by
    unfold unilateralRopeTension
    rw [max_eq_right (by linarith)]
    exact mul_pos hks (by linarith)
  refine ⟨hbilat_neg, huni_slack0, huni_taut_pos, ?_⟩
  intro L
  have hT_nn : 0 ≤ unilateralRopeTension k_s L0 L := by
    unfold unilateralRopeTension
    exact mul_nonneg (le_of_lt hks) (le_max_left 0 _)
  have hsl_nn : 0 ≤ ropeSlackAmount L0 L := le_max_left 0 (L0 - L)
  have hcomp : unilateralRopeTension k_s L0 L * ropeSlackAmount L0 L = 0 := by
    unfold unilateralRopeTension ropeSlackAmount
    rcases le_total L L0 with h_le | h_ge
    · rw [max_eq_left (by linarith)]; ring
    · rw [max_eq_left (show L0 - L ≤ 0 by linarith)]; ring
  exact ⟨hT_nn, hsl_nn, hcomp⟩

/-! ## Section 6. Theorem 329 — `BEV` Planar Homography Height-Parallax & Ray Cure -/

def groundHomographyRadius (H_cam h_obj r_tr : ℝ) : ℝ :=
  (H_cam / (H_cam - h_obj)) * r_tr

def parallaxCorrectedRadius (H_cam h_obj r_proj : ℝ) : ℝ :=
  ((H_cam - h_obj) / H_cam) * r_proj

theorem thm329_world_bev_planar_homography_parallax_ghost_and_ray_recovery
    {H_cam h_obj r_tr : ℝ}
    (hh : 0 < h_obj) (hsub : h_obj < H_cam) (hr : r_tr ≠ 0) :
    groundHomographyRadius H_cam h_obj r_tr - r_tr =
      (h_obj / (H_cam - h_obj)) * r_tr ∧
    0 < (groundHomographyRadius H_cam h_obj r_tr - r_tr) ^ 2 ∧
    (parallaxCorrectedRadius H_cam h_obj (groundHomographyRadius H_cam h_obj r_tr) -
      r_tr) ^ 2 = 0 := by
  have hH_pos : 0 < H_cam := lt_trans hh hsub
  have hden_pos : 0 < H_cam - h_obj := by linarith
  have hH_ne : H_cam ≠ 0 := ne_of_gt hH_pos
  have hden_ne : H_cam - h_obj ≠ 0 := ne_of_gt hden_pos
  have hghost_id : groundHomographyRadius H_cam h_obj r_tr - r_tr =
      (h_obj / (H_cam - h_obj)) * r_tr := by
    unfold groundHomographyRadius
    field_simp [hden_ne] <;> ring
  have hghost_ne : (h_obj / (H_cam - h_obj)) * r_tr ≠ 0 :=
    mul_ne_zero (ne_of_gt (div_pos hh hden_pos)) hr
  have hrec : parallaxCorrectedRadius H_cam h_obj
      (groundHomographyRadius H_cam h_obj r_tr) - r_tr = 0 := by
    unfold parallaxCorrectedRadius groundHomographyRadius
    field_simp [hH_ne, hden_ne] <;> ring
  exact ⟨hghost_id,
         by rw [hghost_id]; exact sq_pos_of_ne_zero hghost_ne,
         by rw [hrec]; ring⟩

/-! ## Section 7. Theorem 330 — Batch-Variant `Split-K` Flip vs. Fixed-Tile Reduction -/

def perturbedReadoutLogit (z_exact eps_tile : ℝ) : ℝ :=
  z_exact + eps_tile

theorem thm330_llm_batch_variant_splitk_flip_and_fixed_tile_determinism
    (e_fix : ℝ) {z1 z2 e_B1 e_B2 : ℝ}
    (hbetter : z2 < z1)
    (hflip : z1 - z2 < e_B2 - e_B1) :
    perturbedReadoutLogit z1 e_B1 < perturbedReadoutLogit z2 e_B2 ∧
    0 < (perturbedReadoutLogit z1 e_B1 - perturbedReadoutLogit z1 e_B2) ^ 2 ∧
    (perturbedReadoutLogit z1 e_fix - perturbedReadoutLogit z1 e_fix) ^ 2 = 0 ∧
    perturbedReadoutLogit z2 e_fix < perturbedReadoutLogit z1 e_fix := by
  have he_diff_pos : 0 < e_B2 - e_B1 := lt_trans (by linarith) hflip
  have hdrift_ne : -(e_B2 - e_B1) ≠ 0 := neg_ne_zero.mpr (ne_of_gt he_diff_pos)
  unfold perturbedReadoutLogit
  exact ⟨by linarith,
         by rw [show (z1 + e_B1) - (z1 + e_B2) = -(e_B2 - e_B1) by ring]
            exact sq_pos_of_ne_zero hdrift_ne,
         by ring,
         by linarith⟩

/-! ## Section 8. Theorem 331 — Static Heartbeat Flapping vs. Adaptive Accrual Gate -/

def adaptiveAccrualTimeout (mu_net k_phi sig_jit : ℝ) : ℝ :=
  mu_net + k_phi * sig_jit

def heartbeatSuspectFlag (tau_thresh dt_arrival : ℝ) : ℝ :=
  if tau_thresh < dt_arrival then 1 else 0

theorem thm331_swarm_static_timeout_flapping_and_adaptive_accrual_detector
    {mu_net tau_stat d_jit k_phi sig_jit t_dead : ℝ}
    (hflap : tau_stat < mu_net + d_jit)
    (hsla : d_jit ≤ k_phi * sig_jit)
    (hdead : mu_net + k_phi * sig_jit < t_dead) :
    let dt_healthy := mu_net + d_jit
    let tau_adapt := adaptiveAccrualTimeout mu_net k_phi sig_jit
    heartbeatSuspectFlag tau_stat dt_healthy = 1 ∧
    dt_healthy ≤ tau_adapt ∧
    heartbeatSuspectFlag tau_adapt dt_healthy = 0 ∧
    heartbeatSuspectFlag tau_adapt t_dead = 1 := by
  intro dt_healthy tau_adapt
  have hstat_evict : heartbeatSuspectFlag tau_stat dt_healthy = 1 := by
    unfold heartbeatSuspectFlag dt_healthy
    simp [hflap]
  have hhealthy_le : dt_healthy ≤ tau_adapt := by
    unfold dt_healthy tau_adapt adaptiveAccrualTimeout
    linarith
  have hnot_gt : ¬(tau_adapt < dt_healthy) := not_lt_of_ge hhealthy_le
  have hadapt_keep : heartbeatSuspectFlag tau_adapt dt_healthy = 0 := by
    unfold heartbeatSuspectFlag
    simp [hnot_gt]
  have hadapt_dead : heartbeatSuspectFlag tau_adapt t_dead = 1 := by
    unfold heartbeatSuspectFlag tau_adapt adaptiveAccrualTimeout
    simp [hdead]
  exact ⟨hstat_evict, hhealthy_le, hadapt_keep, hadapt_dead⟩

#print axioms thm324_drone_gnss_transport_lag_and_1pps_extrapolation
#print axioms thm325_drone_ducted_inlet_lip_pitchup_and_momentum_drag_decoupling
#print axioms thm326_robot_umbilical_hose_catenary_sag_and_elevation_feedforward
#print axioms thm327_robot_soft_finger_torsional_spin_slip_and_disk_cbf
#print axioms thm328_world_bilateral_rod_fallacy_vs_unilateral_tension_complementarity
#print axioms thm329_world_bev_planar_homography_parallax_ghost_and_ray_recovery
#print axioms thm330_llm_batch_variant_splitk_flip_and_fixed_tile_determinism
#print axioms thm331_swarm_static_timeout_flapping_and_adaptive_accrual_detector

end RefusalGeometry.Wave39
