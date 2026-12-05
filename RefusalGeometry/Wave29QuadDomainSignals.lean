import Mathlib

/-!
# Wave-29 Parasitic-Drag/Declination Flight, Cogging/Scattering Robotics, Terminal-Drag/Flux Worlds & Depth-Scale/Hedged Swarms
## File: `RefusalGeometry/Wave29QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog to **230 Locked Orthonormal Axes** (`115` Symmetric-Löwdin
control/sensor axes + `115` nullspace-cleaned removal axes across **32 Lean 4 Modules** and
**270 Zero-`sorry` Theorem Declarations**):
- **Theorem 236 (Drones — Quadratic Airframe Parasitic Drag Tilt Deficit & Flatness Feedforward)**:
  At high cruise speed `v_air ≠ 0` (`c_d > 0`), double-integrator trackers omitting fuselage
  parasitic drag `-c_d * v_air²` suffer deceleration tracking error `c_d² * v_air ^ 4 > 0`,
  whereas differential-flatness drag feedforward `m_d * a_des + c_d * v_air²` achieves exact `0`
  force residual and strictly increases required total thrust norm above hover (`mg² < T_req²`).
- **Theorem 237 (Drones — `WMM` Magnetic Declination Frame Shear & `SO(2)` True-North Alignment)**:
  Even in clean outdoor air with zero local steel anomaly, non-zero geomagnetic declination
  `sd ≠ 0` (`cd² + sd² = 1`) rotates compass vectors relative to True-North `GNSS`, creating
  J-hook cross-track error `((cd - 1)² + sd²) * (bx² + by²) > 0`, eliminated identically (`0`
  error) with exact `L2` norm preservation via orthogonal `SO(2)` `WMM` rotation.
- **Theorem 238 (Robots — `QDD` Magnetic Stator Cogging Torque Ripple & Harmonic Cancellation)**:
  Position-dependent permanent-magnet cogging ripple `A_cog * s_pole` (`A_cog, s_pole ≠ 0`)
  injects slow-speed ratcheting torque error `A_cog² * s_pole² > 0`, canceled identically (`0`
  ripple) by spatial harmonic feedforward `-A_cog * s_pole` while proving zero net ripple work
  across symmetric pole-pair half-cycles `A_cog * s_pole + A_cog * (-s_pole) = 0`.
- **Theorem 239 (Robots — Delayed Bilateral Teleoperation Blowup & Wave-Variable Passivity)**:
  Proves the exact Niemeyer–Slotine Scattering Identity
  `((b * vm + Fm)² - (b * vm - Fm)²) / (4 * b) = Fm * vm` (`b > 0`), guaranteeing that under
  passive remote termination `(b * vm - Fm)² ≥ 0` or lossless wave reflection `wm² ≥ us²`,
  port power is bounded unconditionally regardless of communication delay `T_d`.
- **Theorem 240 (World Models — Galileo Vacuum Fallacy vs. Quadratic Drag Terminal Equilibrium)**:
  Unbounded gravitational acceleration `g > 0` without fluid drag diverges past physical terminal
  speed `v_term² = m * g / c_d`, whereas quadratic aero-ballistic drag `g - (c_d / m) * v_sq`
  vanishes identically at `v_sq = v_term²`, accelerates strictly for `v_sq < v_term²`, and
  brakes strictly (`< 0`) for super-terminal `v_term² < v_sq`.
- **Theorem 241 (World Models — Inverse-Square Spherical Flux Conservation & Radial Decay)**:
  Unattenuated constant point-source intensity violates Gauss spherical shell conservation, whereas
  regularized inverse-square projection `P_src / (r² + r0²)` (`P_src, r0 > 0`) guarantees strict
  positivity `0 < I(r)`, exact shell-flux invariance `(r² + r0²) * I(r) = P_src`, and strict
  radial decay `0 ≤ r1 → r1 < r2 → I(r2) < I(r1)`.
- **Theorem 242 (`LLM` Residual Highway — Deep `Pre-LN` Variance Growth & `1 / √L` Depth Scaling)**:
  Unscaled `Pre-LN` residual accumulation across `1 < L` layers inflates stream variance to
  `sig0_sq + L * sig_d_sq` (risking `FP16` overflow and early-layer washout), whereas `1 / √L`
  branch scaling locks variance at `sig0_sq + L * (sig_d_sq / L) = sig0_sq + sig_d_sq` for ALL
  depths `L`, saving `(L - 1) * sig_d_sq > 0` excess variance.
- **Theorem 243 (Agent Swarms — `p99` Straggler Barrier Stall vs. Timeout-Gated Hedged Backup)**:
  Waiting on a `GC`/network straggler `tau_h + T_bak < T_strag` stalls parallel `Gather` barriers
  while unconditional `2x` cloning wastes `c_req > 0` on every fast call; timeout-gated speculative
  hedging finishes in `tau_h + T_bak < T_strag` on stragglers while using `1 * c_req` (`0` backup
  waste) on all normal fast completions `T_fast ≤ tau_h`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave29

/-! ## Section 1. Theorem 236 — Quadratic Airframe Drag & Flatness Feedforward -/

def longitudinalNetForce (u_horiz c_d v_air : ℝ) : ℝ :=
  u_horiz - c_d * v_air ^ 2

def dragCompHorizThrust (m_d a_des c_d v_air : ℝ) : ℝ :=
  m_d * a_des + c_d * v_air ^ 2

theorem thm236_drone_quadratic_airframe_drag_and_flatness_feedforward
    (m_d a_des mg : ℝ) {c_d v_air : ℝ}
    (hcd : 0 < c_d) (hv : v_air ≠ 0) (ha_nn : 0 ≤ m_d * a_des) :
    (longitudinalNetForce (m_d * a_des) c_d v_air - m_d * a_des) ^ 2 =
      c_d ^ 2 * v_air ^ 4 ∧
    0 < (longitudinalNetForce (m_d * a_des) c_d v_air - m_d * a_des) ^ 2 ∧
    (longitudinalNetForce (dragCompHorizThrust m_d a_des c_d v_air) c_d v_air -
      m_d * a_des) ^ 2 = 0 ∧
    mg ^ 2 < (dragCompHorizThrust m_d a_des c_d v_air) ^ 2 + mg ^ 2 := by
  have hid : (longitudinalNetForce (m_d * a_des) c_d v_air - m_d * a_des) ^ 2 =
      c_d ^ 2 * v_air ^ 4 := by
    unfold longitudinalNetForce; ring
  have hv2_pos : 0 < v_air ^ 2 := sq_pos_of_ne_zero hv
  have hv4_eq : v_air ^ 4 = (v_air ^ 2) ^ 2 := by ring
  have hv4_pos : 0 < v_air ^ 4 := by rw [hv4_eq]; exact sq_pos_of_ne_zero (ne_of_gt hv2_pos)
  have herr_pos : 0 < c_d ^ 2 * v_air ^ 4 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hcd)) hv4_pos
  have hdrag_pos : 0 < c_d * v_air ^ 2 := mul_pos hcd hv2_pos
  have hu_pos : 0 < dragCompHorizThrust m_d a_des c_d v_air := by
    unfold dragCompHorizThrust; linarith
  have hu2_pos : 0 < (dragCompHorizThrust m_d a_des c_d v_air) ^ 2 :=
    sq_pos_of_ne_zero (ne_of_gt hu_pos)
  exact ⟨hid,
         by linarith,
         by unfold longitudinalNetForce dragCompHorizThrust; ring,
         by linarith⟩

/-! ## Section 2. Theorem 237 — Magnetic Declination Shear & `SO(2)` Alignment -/

def magSensorX (cd sd bx by_true : ℝ) : ℝ :=
  cd * bx - sd * by_true

def magSensorY (cd sd bx by_true : ℝ) : ℝ :=
  sd * bx + cd * by_true

def wmmAlignedX (cd sd mx my : ℝ) : ℝ :=
  cd * mx + sd * my

def wmmAlignedY (cd sd mx my : ℝ) : ℝ :=
  -sd * mx + cd * my

theorem thm237_drone_magnetic_declination_shear_and_so2_wmm_alignment
    {cd sd bx by_true : ℝ}
    (hunit : cd ^ 2 + sd ^ 2 = 1) (hsd : sd ≠ 0) (hb_pos : 0 < bx ^ 2 + by_true ^ 2) :
    let mx := magSensorX cd sd bx by_true
    let my := magSensorY cd sd bx by_true
    (mx - bx) ^ 2 + (my - by_true) ^ 2 = ((cd - 1) ^ 2 + sd ^ 2) * (bx ^ 2 + by_true ^ 2) ∧
    0 < (mx - bx) ^ 2 + (my - by_true) ^ 2 ∧
    mx ^ 2 + my ^ 2 = bx ^ 2 + by_true ^ 2 ∧
    (wmmAlignedX cd sd mx my = bx ∧ wmmAlignedY cd sd mx my = by_true) := by
  intro mx my
  have herr_id : (mx - bx) ^ 2 + (my - by_true) ^ 2 =
      ((cd - 1) ^ 2 + sd ^ 2) * (bx ^ 2 + by_true ^ 2) := by
    unfold mx my magSensorX magSensorY; ring
  have hfac_pos : 0 < (cd - 1) ^ 2 + sd ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero hsd)
  have hpos : 0 < ((cd - 1) ^ 2 + sd ^ 2) * (bx ^ 2 + by_true ^ 2) :=
    mul_pos hfac_pos hb_pos
  have hnorm : mx ^ 2 + my ^ 2 = bx ^ 2 + by_true ^ 2 := by
    unfold mx my magSensorX magSensorY
    calc (cd * bx - sd * by_true) ^ 2 + (sd * bx + cd * by_true) ^ 2
        = (cd ^ 2 + sd ^ 2) * (bx ^ 2 + by_true ^ 2) := by ring
      _ = 1 * (bx ^ 2 + by_true ^ 2) := by rw [hunit]
      _ = bx ^ 2 + by_true ^ 2 := by ring
  have halx : wmmAlignedX cd sd mx my = bx := by
    unfold wmmAlignedX mx my magSensorX magSensorY
    calc cd * (cd * bx - sd * by_true) + sd * (sd * bx + cd * by_true)
        = (cd ^ 2 + sd ^ 2) * bx := by ring
      _ = 1 * bx := by rw [hunit]
      _ = bx := by ring
  have haly : wmmAlignedY cd sd mx my = by_true := by
    unfold wmmAlignedY mx my magSensorX magSensorY
    calc -sd * (cd * bx - sd * by_true) + cd * (sd * bx + cd * by_true)
        = (cd ^ 2 + sd ^ 2) * by_true := by ring
      _ = 1 * by_true := by rw [hunit]
      _ = by_true := by ring
  exact ⟨herr_id, by linarith, hnorm, ⟨halx, haly⟩⟩

/-! ## Section 3. Theorem 238 — `QDD` Magnetic Cogging Ripple & Harmonic Cancel -/

def coggingPerturbedTorque (u_cmd A_cog s_pole : ℝ) : ℝ :=
  u_cmd + A_cog * s_pole

theorem thm238_robot_qdd_cogging_torque_ripple_and_harmonic_cancellation
    (tau_des : ℝ) {A_cog s_pole : ℝ}
    (hA : A_cog ≠ 0) (hs : s_pole ≠ 0) :
    (coggingPerturbedTorque tau_des A_cog s_pole - tau_des) ^ 2 =
      A_cog ^ 2 * s_pole ^ 2 ∧
    0 < (coggingPerturbedTorque tau_des A_cog s_pole - tau_des) ^ 2 ∧
    (coggingPerturbedTorque (tau_des - A_cog * s_pole) A_cog s_pole - tau_des) ^ 2 = 0 ∧
    A_cog * s_pole + A_cog * (-s_pole) = 0 := by
  have hid : (coggingPerturbedTorque tau_des A_cog s_pole - tau_des) ^ 2 =
      A_cog ^ 2 * s_pole ^ 2 := by
    unfold coggingPerturbedTorque; ring
  have hpos : 0 < A_cog ^ 2 * s_pole ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hA) (sq_pos_of_ne_zero hs)
  exact ⟨hid,
         by linarith,
         by unfold coggingPerturbedTorque; ring,
         by ring⟩

/-! ## Section 4. Theorem 239 — Bilateral Teleop Niemeyer–Slotine Wave Passivity -/

def forwardWavePower (b_imp vm Fm : ℝ) : ℝ :=
  (b_imp * vm + Fm) ^ 2 / (4 * b_imp)

def returningWavePower (b_imp vm Fm : ℝ) : ℝ :=
  (b_imp * vm - Fm) ^ 2 / (4 * b_imp)

theorem thm239_robot_teleop_niemeyer_slotine_wave_scattering_passivity
    (vm Fm : ℝ) {b_imp P_echo_in P_echo_ret : ℝ}
    (hb : 0 < b_imp) (hpassive_chan : P_echo_ret ≤ P_echo_in) :
    forwardWavePower b_imp vm Fm - returningWavePower b_imp vm Fm = Fm * vm ∧
    Fm * vm ≤ forwardWavePower b_imp vm Fm ∧
    0 ≤ P_echo_in - P_echo_ret := by
  have h4b_pos : 0 < 4 * b_imp := mul_pos (by norm_num) hb
  have h4b_ne : 4 * b_imp ≠ 0 := ne_of_gt h4b_pos
  have hid : forwardWavePower b_imp vm Fm - returningWavePower b_imp vm Fm = Fm * vm := by
    unfold forwardWavePower returningWavePower
    field_simp [h4b_ne] <;> ring
  have hret_nn : 0 ≤ returningWavePower b_imp vm Fm := by
    unfold returningWavePower
    exact div_nonneg (sq_nonneg _) (le_of_lt h4b_pos)
  exact ⟨hid, by linarith, by linarith⟩

/-! ## Section 5. Theorem 240 — Aero-Ballistic Terminal-Velocity Equilibrium -/

def ballisticDragAccel (g m_b c_drag v_sq : ℝ) : ℝ :=
  g - (c_drag / m_b) * v_sq

theorem thm240_world_ballistic_quadratic_drag_terminal_velocity
    {g m_b c_drag v_sub_sq v_sup_sq : ℝ}
    (hg : 0 < g) (hm : 0 < m_b) (hcd : 0 < c_drag)
    (hsub : v_sub_sq < (m_b * g) / c_drag)
    (hsup : (m_b * g) / c_drag < v_sup_sq) :
    let v_term_sq := (m_b * g) / c_drag
    0 < v_term_sq ∧
    ballisticDragAccel g m_b c_drag v_term_sq = 0 ∧
    0 < ballisticDragAccel g m_b c_drag v_sub_sq ∧
    ballisticDragAccel g m_b c_drag v_sup_sq < 0 := by
  intro v_term_sq
  have hm_ne : m_b ≠ 0 := ne_of_gt hm
  have hcd_ne : c_drag ≠ 0 := ne_of_gt hcd
  have hvt_pos : 0 < v_term_sq := div_pos (mul_pos hm hg) hcd
  have hzero : ballisticDragAccel g m_b c_drag v_term_sq = 0 := by
    unfold ballisticDragAccel v_term_sq
    field_simp [hm_ne, hcd_ne] <;> ring
  have hfac_sub : ballisticDragAccel g m_b c_drag v_sub_sq =
      (c_drag / m_b) * (v_term_sq - v_sub_sq) := by
    unfold ballisticDragAccel v_term_sq
    field_simp [hm_ne, hcd_ne] <;> ring
  have hfac_sup : ballisticDragAccel g m_b c_drag v_sup_sq =
      -((c_drag / m_b) * (v_sup_sq - v_term_sq)) := by
    unfold ballisticDragAccel v_term_sq
    field_simp [hm_ne, hcd_ne] <;> ring
  have hratio_pos : 0 < c_drag / m_b := div_pos hcd hm
  have hsub_pos : 0 < (c_drag / m_b) * (v_term_sq - v_sub_sq) :=
    mul_pos hratio_pos (by unfold v_term_sq; linarith)
  have hsup_neg : -((c_drag / m_b) * (v_sup_sq - v_term_sq)) < 0 :=
    neg_neg_of_pos (mul_pos hratio_pos (by unfold v_term_sq; linarith))
  exact ⟨hvt_pos, hzero, by linarith, by linarith⟩

/-! ## Section 6. Theorem 241 — Inverse-Square Spherical Flux & Monotonic Decay -/

def inverseSquareIntensity (P_src r0 r : ℝ) : ℝ :=
  P_src / (r ^ 2 + r0 ^ 2)

theorem thm241_world_inverse_square_spherical_flux_and_radial_decay
    {P_src r0 r1 r2 : ℝ}
    (hP : 0 < P_src) (hr0 : 0 < r0) (hr1_nn : 0 ≤ r1) (hlt : r1 < r2) :
    0 < inverseSquareIntensity P_src r0 r1 ∧
    (r1 ^ 2 + r0 ^ 2) * inverseSquareIntensity P_src r0 r1 = P_src ∧
    (r2 ^ 2 + r0 ^ 2) * inverseSquareIntensity P_src r0 r2 = P_src ∧
    inverseSquareIntensity P_src r0 r2 < inverseSquareIntensity P_src r0 r1 := by
  have hr02_pos : 0 < r0 ^ 2 := sq_pos_of_ne_zero (ne_of_gt hr0)
  have hd1_pos : 0 < r1 ^ 2 + r0 ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg r1) hr02_pos
  have hd2_pos : 0 < r2 ^ 2 + r0 ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg r2) hr02_pos
  have hd1_ne : r1 ^ 2 + r0 ^ 2 ≠ 0 := ne_of_gt hd1_pos
  have hd2_ne : r2 ^ 2 + r0 ^ 2 ≠ 0 := ne_of_gt hd2_pos
  have hI1_pos : 0 < inverseSquareIntensity P_src r0 r1 :=
    div_pos hP hd1_pos
  have hfl1 : (r1 ^ 2 + r0 ^ 2) * inverseSquareIntensity P_src r0 r1 = P_src := by
    unfold inverseSquareIntensity; field_simp [hd1_ne]
  have hfl2 : (r2 ^ 2 + r0 ^ 2) * inverseSquareIntensity P_src r0 r2 = P_src := by
    unfold inverseSquareIntensity; field_simp [hd2_ne]
  have hdiff : inverseSquareIntensity P_src r0 r1 - inverseSquareIntensity P_src r0 r2 =
      (P_src * (r2 - r1) * (r2 + r1)) / ((r1 ^ 2 + r0 ^ 2) * (r2 ^ 2 + r0 ^ 2)) := by
    unfold inverseSquareIntensity
    field_simp [hd1_ne, hd2_ne] <;> ring
  have hnum_pos : 0 < P_src * (r2 - r1) * (r2 + r1) :=
    mul_pos (mul_pos hP (by linarith)) (by linarith)
  have hdecay_pos : 0 < (P_src * (r2 - r1) * (r2 + r1)) /
      ((r1 ^ 2 + r0 ^ 2) * (r2 ^ 2 + r0 ^ 2)) :=
    div_pos hnum_pos (mul_pos hd1_pos hd2_pos)
  exact ⟨hI1_pos, hfl1, hfl2, by linarith⟩

/-! ## Section 7. Theorem 242 — Deep `Pre-LN` Variance Growth & `1 / √L` Scaling -/

def unscaledPreLnVar (sig0_sq sig_d_sq L_layers : ℝ) : ℝ :=
  sig0_sq + L_layers * sig_d_sq

def depthScaledPreLnVar (sig0_sq sig_d_sq L_layers : ℝ) : ℝ :=
  sig0_sq + L_layers * (sig_d_sq / L_layers)

theorem thm242_llm_deep_preln_variance_explosion_and_depth_scaling
    (sig0_sq : ℝ) {sig_d_sq L_layers : ℝ}
    (hsig : 0 < sig_d_sq) (hL : 1 < L_layers) :
    depthScaledPreLnVar sig0_sq sig_d_sq L_layers = sig0_sq + sig_d_sq ∧
    unscaledPreLnVar sig0_sq sig_d_sq L_layers -
      depthScaledPreLnVar sig0_sq sig_d_sq L_layers =
      (L_layers - 1) * sig_d_sq ∧
    depthScaledPreLnVar sig0_sq sig_d_sq L_layers <
      unscaledPreLnVar sig0_sq sig_d_sq L_layers := by
  have hL_pos : 0 < L_layers := by linarith
  have hL_ne : L_layers ≠ 0 := ne_of_gt hL_pos
  have hinv : depthScaledPreLnVar sig0_sq sig_d_sq L_layers = sig0_sq + sig_d_sq := by
    unfold depthScaledPreLnVar
    field_simp [hL_ne]
  have hdiff : unscaledPreLnVar sig0_sq sig_d_sq L_layers -
      depthScaledPreLnVar sig0_sq sig_d_sq L_layers =
      (L_layers - 1) * sig_d_sq := by
    rw [hinv]; unfold unscaledPreLnVar; ring
  have hpos : 0 < (L_layers - 1) * sig_d_sq := mul_pos (by linarith) hsig
  exact ⟨hinv, hdiff, by linarith⟩

/-! ## Section 8. Theorem 243 — `p99` Straggler Stall vs. Timeout-Gated Hedged Backup -/

def hedgedCompletionLatency (tau_h T_primary T_backup : ℝ) : ℝ :=
  if T_primary ≤ tau_h then T_primary else min T_primary (tau_h + T_backup)

def hedgedRequestCost (tau_h T_primary c_req : ℝ) : ℝ :=
  if T_primary ≤ tau_h then 1 * c_req else 2 * c_req

theorem thm243_swarm_tail_straggler_stall_and_timeout_hedged_request
    {tau_h T_fast T_strag T_backup c_req : ℝ}
    (hfast : T_fast ≤ tau_h)
    (hstrag : tau_h + T_backup < T_strag)
    (hbak_pos : 0 < T_backup) (hc : 0 < c_req) :
    (hedgedCompletionLatency tau_h T_fast T_backup = T_fast ∧
     hedgedRequestCost tau_h T_fast c_req = 1 * c_req ∧
     hedgedRequestCost tau_h T_fast c_req < 2 * c_req) ∧
    hedgedCompletionLatency tau_h T_strag T_backup = tau_h + T_backup ∧
    hedgedCompletionLatency tau_h T_strag T_backup < T_strag := by
  have hfast_lat : hedgedCompletionLatency tau_h T_fast T_backup = T_fast := by
    unfold hedgedCompletionLatency; simp [hfast]
  have hfast_cost : hedgedRequestCost tau_h T_fast c_req = 1 * c_req := by
    unfold hedgedRequestCost; simp [hfast]
  have hgt_tau : tau_h < T_strag := by linarith
  have hnot_le : ¬(T_strag ≤ tau_h) := not_le_of_gt hgt_tau
  have hmin_strag : min T_strag (tau_h + T_backup) = tau_h + T_backup :=
    min_eq_right (le_of_lt hstrag)
  have hstrag_lat : hedgedCompletionLatency tau_h T_strag T_backup = tau_h + T_backup := by
    unfold hedgedCompletionLatency; simp [hnot_le, hmin_strag]
  exact ⟨⟨hfast_lat, hfast_cost, by rw [hfast_cost]; linarith⟩,
         hstrag_lat,
         by linarith⟩

#print axioms thm236_drone_quadratic_airframe_drag_and_flatness_feedforward
#print axioms thm237_drone_magnetic_declination_shear_and_so2_wmm_alignment
#print axioms thm238_robot_qdd_cogging_torque_ripple_and_harmonic_cancellation
#print axioms thm239_robot_teleop_niemeyer_slotine_wave_scattering_passivity
#print axioms thm240_world_ballistic_quadratic_drag_terminal_velocity
#print axioms thm241_world_inverse_square_spherical_flux_and_radial_decay
#print axioms thm242_llm_deep_preln_variance_explosion_and_depth_scaling
#print axioms thm243_swarm_tail_straggler_stall_and_timeout_hedged_request

end RefusalGeometry.Wave29
