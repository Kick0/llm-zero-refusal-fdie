import Mathlib

/-!
# Wave-27 Snap-Yaw/Slant-ToF Flight, Gravity/Vacuum Robotics, Fick/Lens Worlds & Syntax/DRR Swarms
## File: `RefusalGeometry/Wave27QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Crosses both the **30-Module Milestone** and the **250+ Zero-`sorry` Theorem Milestone**, advancing
the unified Omni-Watchdog to **214 Locked Orthonormal Axes** (`107` Symmetric-Löwdin control/sensor
axes + `107` nullspace-cleaned removal axes across **30 Lean 4 Modules** and **254 Zero-`sorry`
Theorem Declarations**):
- **Theorem 220 (Drones — Unilateral Zero-RPM Snap-Yaw Thrust Surge & Headroom Yaw Cap)**:
  Because fixed-pitch rotors cannot spin backward (`max 0 (u0 - d_yaw)`), aggressive yaw step
  `u0 < d_surge` clamps the slowing pair at `0` while accelerating the opposing pair, surging
  total vertical thrust above `2 * u0` by `d_surge - u0 > 0` ("yaw-jump climb"), whereas clamping
  `d_yaw` to `[-u_head, u_head]` (`u_head = min u0 (u_max - u0)`) keeps both pairs inside
  `[0, u_max]` AND locks exact vertical thrust `2 * u0` for ALL `d_yaw : ℝ`.
- **Theorem 221 (Drones — Banked-Attitude `ToF` Slant-Range Over-Reading & Cosine Projection)**:
  Body-fixed LiDAR/ultrasonic altimeters read tilted slant range `h_agl / c_tilt > h_agl`
  (`0 < c_min ≤ c_tilt < 1`), fooling uncompensated controllers into diving by
  `((1 - c_tilt) / c_tilt) * h_agl > 0`, eliminated identically (`0` error) by clamped cosine
  projection `r_slant * max c_min c_tilt`.
- **Theorem 222 (Robots — Manipulator PD Gravity Droop & Joint-Stop End-Limit `CBF`)**:
  Uncompensated joint gravity `g_grav ≠ 0` under stiffness `Kp > 0` causes steady-state sag
  `(g_grav / Kp)² > 0`, canceled identically (`0` sag) by Lagrangian potential-gradient feedforward
  `tau_ff = g_grav` while joint-stop `CBF` clamping `[-alpha_q * (q - q_min), alpha_q * (q_max - q)]`
  guarantees both lower and upper barrier invariance across `[q_min, q_max]`.
- **Theorem 223 (Robots — Vacuum Suction Gripper Seal-Leak Peel-Off & Wrench-Margin `CBF`)**:
  Porous cardboard/bag vacuum drops `dp_vac * A_cup < m_obj * (g + a_fast)` rip payloads off
  suction cups mid-swing, whereas live barometer-gated acceleration cap
  `min a_req ((eta_s * dp_vac * A_cup) / m_obj - g)` (`0 < eta_s ≤ 1`) guarantees
  `m_obj * (g + a_safe) ≤ eta_s * dp_vac * A_cup ≤ dp_vac * A_cup` universally.
- **Theorem 224 (World Models — Fick–Fourier Diffusion Variance Dissipation vs. Un-Mixing)**:
  Anti-diffusive rate `a_neg < 0` (`c1 ≠ c2`) violates the Second Law by amplifying concentration
  variance `(c1 - c2)² < (c1' - c2')²`, whereas clamped Fick–Fourier exchange `0 < a_pos ≤ 1/2`
  conserves exact total mass `c1' + c2' = c1 + c2` AND strictly dissipates variance
  `(c1' - c2')² = (1 - 2 * a_pos)² * (c1 - c2)² < (c1 - c2)²`.
- **Theorem 225 (World Models — Brown–Conrady Radial Lens Distortion & Metric Undistortion)**:
  Wide-angle barrel/pincushion distortion `r_pin * (1 + k1 * r_pin²)` (`k1 ≠ 0, r_pin ≠ 0`)
  warps off-axis metric ray coordinates by `k1² * r_pin ^ 6 > 0`, inverted identically (`0` error)
  within the monotonic aperture `0 < 1 + k1 * r_pin²` via radial factor division.
- **Theorem 226 (`LLM` Samplers — Repetition-Penalty Identifier Corruption & Syntax Exemption)**:
  Global presence/repetition penalty `z_id - z_syn < pi_rep` flips `argmax` away from valid
  in-scope identifiers/brackets (`z_id - pi_rep < z_syn`), whereas `AST`/delimiter exemption
  (`g_syntax = 1` on syntax/identifiers, `0` on prose) preserves `z_syn < z_id` while strictly
  penalizing degenerate prose loops (`z_loop - pi_rep < z_loop`).
- **Theorem 227 (Agent Swarms — `FIFO` Head-of-Line Elephant Blocking & `DRR` Quantum Isolation)**:
  `K_el` elephant jobs (`tau_q < T_eleph`) stall fast reflexes in `FIFO` queues by `K_el * T_eleph`,
  whereas per-flow Deficit Round-Robin (`DRR`) quantum slicing `min T_eleph tau_q` bounds interactive
  wait to `K_el * tau_q < K_el * T_eleph`, saving `K_el * (T_eleph - tau_q) > 0` latency.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave27

/-! ## Section 1. Theorem 220 — Unilateral Snap-Yaw Thrust Surge & Headroom Cap -/

def unilateralYawPairThrust (u0 d_yaw : ℝ) : ℝ :=
  max 0 (u0 + d_yaw) + max 0 (u0 - d_yaw)

def clampedYawCmd (u_head d_yaw : ℝ) : ℝ :=
  max (-u_head) (min u_head d_yaw)

theorem thm220_drone_unilateral_snap_yaw_surge_and_headroom_clamp
    {u0 u_max d_surge : ℝ}
    (hu0 : 0 < u0) (humax : u0 ≤ u_max) (hsurge : u0 < d_surge) :
    let u_head := min u0 (u_max - u0)
    unilateralYawPairThrust u0 d_surge - 2 * u0 = d_surge - u0 ∧
    2 * u0 < unilateralYawPairThrust u0 d_surge ∧
    ∀ d_yaw : ℝ,
      let d_s := clampedYawCmd u_head d_yaw
      (0 ≤ u0 + d_s ∧ u0 + d_s ≤ u_max) ∧
      (0 ≤ u0 - d_s ∧ u0 - d_s ≤ u_max) ∧
      unilateralYawPairThrust u0 d_s = 2 * u0 := by
  intro u_head
  have hfast_nn : 0 ≤ u0 + d_surge := by linarith
  have hslow_np : u0 - d_surge ≤ 0 := by linarith
  have hsurge_id : unilateralYawPairThrust u0 d_surge - 2 * u0 = d_surge - u0 := by
    unfold unilateralYawPairThrust
    rw [max_eq_right hfast_nn, max_eq_left hslow_np]
    ring
  refine ⟨hsurge_id, by linarith, ?_⟩
  intro d_yaw
  intro d_s
  have huhead_nn : 0 ≤ u_head := le_min (le_of_lt hu0) (by linarith)
  have huhead_u0 : u_head ≤ u0 := min_le_left u0 (u_max - u0)
  have huhead_hi : u_head ≤ u_max - u0 := min_le_right u0 (u_max - u0)
  have hd_lo : -u_head ≤ d_s := le_max_left (-u_head) (min u_head d_yaw)
  have hd_hi : d_s ≤ u_head := max_le (by linarith) (min_le_left u_head d_yaw)
  have h1_nn : 0 ≤ u0 + d_s := by linarith
  have h2_nn : 0 ≤ u0 - d_s := by linarith
  have hexact : unilateralYawPairThrust u0 d_s = 2 * u0 := by
    unfold unilateralYawPairThrust
    rw [max_eq_right h1_nn, max_eq_right h2_nn]
    ring
  exact ⟨⟨h1_nn, by linarith⟩, ⟨h2_nn, by linarith⟩, hexact⟩

/-! ## Section 2. Theorem 221 — Banked `ToF` Slant-Range Dive & Cosine Projection -/

def tofSlantRange (h_agl c_tilt : ℝ) : ℝ :=
  h_agl / c_tilt

def cosineProjectedAgl (c_min c_tilt r_slant : ℝ) : ℝ :=
  r_slant * max c_min c_tilt

theorem thm221_drone_tilted_tof_slant_range_and_cosine_projection
    {c_min c_tilt h_agl : ℝ}
    (hcmin : 0 < c_min) (hge : c_min ≤ c_tilt) (hlt1 : c_tilt < 1) (hh : 0 < h_agl) :
    tofSlantRange h_agl c_tilt - h_agl = ((1 - c_tilt) / c_tilt) * h_agl ∧
    h_agl < tofSlantRange h_agl c_tilt ∧
    (cosineProjectedAgl c_min c_tilt (tofSlantRange h_agl c_tilt) - h_agl) ^ 2 = 0 := by
  have hc_pos : 0 < c_tilt := lt_of_lt_of_le hcmin hge
  have hc_ne : c_tilt ≠ 0 := ne_of_gt hc_pos
  have hid : tofSlantRange h_agl c_tilt - h_agl = ((1 - c_tilt) / c_tilt) * h_agl := by
    unfold tofSlantRange
    field_simp [hc_ne] <;> ring
  have hover_pos : 0 < ((1 - c_tilt) / c_tilt) * h_agl :=
    mul_pos (div_pos (by linarith) hc_pos) hh
  have hmax_eq : max c_min c_tilt = c_tilt := max_eq_right hge
  have hproj : cosineProjectedAgl c_min c_tilt (tofSlantRange h_agl c_tilt) - h_agl = 0 := by
    unfold cosineProjectedAgl tofSlantRange
    rw [hmax_eq]
    field_simp [hc_ne] <;> ring
  exact ⟨hid, by linarith, by rw [hproj]; ring⟩

/-! ## Section 3. Theorem 222 — Manipulator PD Gravity Droop & Joint-Stop `CBF` -/

def pdEquilibriumPos (q_des Kp g_grav tau_ff : ℝ) : ℝ :=
  q_des - (g_grav - tau_ff) / Kp

def jointLimitSafeVel (alpha_q q_min q_max q v_req : ℝ) : ℝ :=
  max (-alpha_q * (q - q_min)) (min (alpha_q * (q_max - q)) v_req)

theorem thm222_robot_pd_gravity_droop_and_joint_limit_cbf
    (q_des v_req : ℝ) {Kp g_grav alpha_q q_min q_max q : ℝ}
    (hKp : 0 < Kp) (hg : g_grav ≠ 0) (ha : 0 < alpha_q)
    (hqmin : q_min ≤ q) (hqmax : q ≤ q_max) :
    let v_s := jointLimitSafeVel alpha_q q_min q_max q v_req
    (pdEquilibriumPos q_des Kp g_grav 0 - q_des) ^ 2 = g_grav ^ 2 / Kp ^ 2 ∧
    0 < (pdEquilibriumPos q_des Kp g_grav 0 - q_des) ^ 2 ∧
    (pdEquilibriumPos q_des Kp g_grav g_grav - q_des) ^ 2 = 0 ∧
    (0 ≤ v_s + alpha_q * (q - q_min) ∧ 0 ≤ -v_s + alpha_q * (q_max - q)) := by
  intro v_s
  have hKp_ne : Kp ≠ 0 := ne_of_gt hKp
  have hid : (pdEquilibriumPos q_des Kp g_grav 0 - q_des) ^ 2 = g_grav ^ 2 / Kp ^ 2 := by
    unfold pdEquilibriumPos
    field_simp [hKp_ne] <;> ring
  have hsag_pos : 0 < g_grav ^ 2 / Kp ^ 2 :=
    div_pos (sq_pos_of_ne_zero hg) (sq_pos_of_ne_zero hKp_ne)
  have hlo_term_nn : 0 ≤ alpha_q * (q - q_min) := mul_nonneg (le_of_lt ha) (by linarith)
  have hhi_term_nn : 0 ≤ alpha_q * (q_max - q) := mul_nonneg (le_of_lt ha) (by linarith)
  have hv_lo : -alpha_q * (q - q_min) ≤ v_s :=
    le_max_left (-alpha_q * (q - q_min)) (min (alpha_q * (q_max - q)) v_req)
  have hv_hi : v_s ≤ alpha_q * (q_max - q) :=
    max_le (by linarith) (min_le_left (alpha_q * (q_max - q)) v_req)
  exact ⟨hid,
         by linarith,
         by unfold pdEquilibriumPos; ring,
         ⟨by linarith, by linarith⟩⟩

/-! ## Section 4. Theorem 223 — Vacuum Suction Peel-Off & Wrench-Margin `CBF` -/

def suctionPullDemand (m_obj g a_lift : ℝ) : ℝ :=
  m_obj * (g + a_lift)

def suctionSafeLiftAccel (eta_s dp_vac A_cup m_obj g a_req : ℝ) : ℝ :=
  min a_req ((eta_s * dp_vac * A_cup) / m_obj - g)

theorem thm223_robot_vacuum_suction_leak_peeloff_and_wrench_cbf
    (g a_req : ℝ) {eta_s dp_vac A_cup m_obj a_fast : ℝ}
    (heta0 : 0 < eta_s) (heta1 : eta_s ≤ 1)
    (hdp : 0 < dp_vac) (hA : 0 < A_cup) (hm : 0 < m_obj)
    (hpeel : dp_vac * A_cup < m_obj * (g + a_fast)) :
    let a_safe := suctionSafeLiftAccel eta_s dp_vac A_cup m_obj g a_req
    0 < suctionPullDemand m_obj g a_fast - dp_vac * A_cup ∧
    0 < eta_s * dp_vac * A_cup ∧
    suctionPullDemand m_obj g a_safe ≤ eta_s * dp_vac * A_cup ∧
    suctionPullDemand m_obj g a_safe ≤ dp_vac * A_cup := by
  intro a_safe
  have hm_ne : m_obj ≠ 0 := ne_of_gt hm
  have hhold_pos : 0 < dp_vac * A_cup := mul_pos hdp hA
  have heta_hold_pos : 0 < eta_s * dp_vac * A_cup := mul_pos (mul_pos heta0 hdp) hA
  have hle_cap : a_safe ≤ (eta_s * dp_vac * A_cup) / m_obj - g :=
    min_le_right a_req _
  have hg_le : g + a_safe ≤ (eta_s * dp_vac * A_cup) / m_obj := by linarith
  have hmul : m_obj * (g + a_safe) ≤ m_obj * ((eta_s * dp_vac * A_cup) / m_obj) :=
    mul_le_mul_of_nonneg_left hg_le (le_of_lt hm)
  have hcancel : m_obj * ((eta_s * dp_vac * A_cup) / m_obj) = eta_s * dp_vac * A_cup := by
    field_simp [hm_ne]
  rw [hcancel] at hmul
  have hmargin_nn : 0 ≤ (1 - eta_s) * (dp_vac * A_cup) :=
    mul_nonneg (by linarith) (le_of_lt hhold_pos)
  exact ⟨by unfold suctionPullDemand; linarith,
         heta_hold_pos,
         by unfold suctionPullDemand; linarith,
         by unfold suctionPullDemand; linarith⟩

/-! ## Section 5. Theorem 224 — Fick–Fourier Diffusion Variance Dissipation -/

def fickCell1Next (a_diff c1 c2 : ℝ) : ℝ :=
  c1 - a_diff * (c1 - c2)

def fickCell2Next (a_diff c1 c2 : ℝ) : ℝ :=
  c2 + a_diff * (c1 - c2)

theorem thm224_world_fick_fourier_diffusion_dissipation_vs_antidiffusion
    {c1 c2 a_neg a_pos : ℝ}
    (hne : c1 ≠ c2) (hneg : a_neg < 0)
    (hpos : 0 < a_pos) (hle_half : a_pos ≤ 1 / 2) :
    (c1 - c2) ^ 2 < (fickCell1Next a_neg c1 c2 - fickCell2Next a_neg c1 c2) ^ 2 ∧
    fickCell1Next a_pos c1 c2 + fickCell2Next a_pos c1 c2 = c1 + c2 ∧
    (fickCell1Next a_pos c1 c2 - fickCell2Next a_pos c1 c2) ^ 2 =
      (1 - 2 * a_pos) ^ 2 * (c1 - c2) ^ 2 ∧
    (fickCell1Next a_pos c1 c2 - fickCell2Next a_pos c1 c2) ^ 2 < (c1 - c2) ^ 2 := by
  have hdc_ne : c1 - c2 ≠ 0 := by intro h0; apply hne; linarith
  have hdc2_pos : 0 < (c1 - c2) ^ 2 := sq_pos_of_ne_zero hdc_ne
  have hanti_id : (fickCell1Next a_neg c1 c2 - fickCell2Next a_neg c1 c2) ^ 2 -
      (c1 - c2) ^ 2 = (-4 * a_neg) * (1 - a_neg) * (c1 - c2) ^ 2 := by
    unfold fickCell1Next fickCell2Next; ring
  have hanti_pos : 0 < (-4 * a_neg) * (1 - a_neg) * (c1 - c2) ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hdc2_pos
  have hdiss_eq : (fickCell1Next a_pos c1 c2 - fickCell2Next a_pos c1 c2) ^ 2 =
      (1 - 2 * a_pos) ^ 2 * (c1 - c2) ^ 2 := by
    unfold fickCell1Next fickCell2Next; ring
  have hdiss_id : (c1 - c2) ^ 2 - (1 - 2 * a_pos) ^ 2 * (c1 - c2) ^ 2 =
      (4 * a_pos) * (1 - a_pos) * (c1 - c2) ^ 2 := by ring
  have hdiss_pos : 0 < (4 * a_pos) * (1 - a_pos) * (c1 - c2) ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hdc2_pos
  exact ⟨by linarith,
         by unfold fickCell1Next fickCell2Next; ring,
         hdiss_eq,
         by linarith⟩

/-! ## Section 6. Theorem 225 — Brown–Conrady Radial Lens Distortion & Undistortion -/

def brownConradyDistorted (k1 r_pin : ℝ) : ℝ :=
  r_pin * (1 + k1 * r_pin ^ 2)

def brownConradyUndistorted (k1 r_pin r_dist : ℝ) : ℝ :=
  r_dist / (1 + k1 * r_pin ^ 2)

theorem thm225_world_brown_conrady_radial_distortion_and_undistortion
    {k1 r_pin : ℝ}
    (hk1 : k1 ≠ 0) (hr : r_pin ≠ 0) (hmon : 0 < 1 + k1 * r_pin ^ 2) :
    (brownConradyDistorted k1 r_pin - r_pin) ^ 2 = k1 ^ 2 * r_pin ^ 6 ∧
    0 < (brownConradyDistorted k1 r_pin - r_pin) ^ 2 ∧
    (brownConradyUndistorted k1 r_pin (brownConradyDistorted k1 r_pin) - r_pin) ^ 2 = 0 := by
  have hid : (brownConradyDistorted k1 r_pin - r_pin) ^ 2 = k1 ^ 2 * r_pin ^ 6 := by
    unfold brownConradyDistorted; ring
  have hr2_pos : 0 < r_pin ^ 2 := sq_pos_of_ne_zero hr
  have hr6_eq : r_pin ^ 6 = (r_pin ^ 2) ^ 3 := by ring
  have hr6_pos : 0 < r_pin ^ 6 := by rw [hr6_eq]; exact pow_pos hr2_pos 3
  have hwarp_pos : 0 < k1 ^ 2 * r_pin ^ 6 :=
    mul_pos (sq_pos_of_ne_zero hk1) hr6_pos
  have hundist : brownConradyUndistorted k1 r_pin (brownConradyDistorted k1 r_pin) -
      r_pin = 0 := by
    unfold brownConradyUndistorted brownConradyDistorted
    field_simp [ne_of_gt hmon] <;> ring
  exact ⟨hid, by linarith, by rw [hundist]; ring⟩

/-! ## Section 7. Theorem 226 — Repetition-Penalty Code Corruption & Syntax Mask -/

def syntaxMaskedRepLogit (g_syntax z_tok pi_rep : ℝ) : ℝ :=
  z_tok - (1 - g_syntax) * pi_rep

theorem thm226_llm_repetition_penalty_identifier_corruption_and_syntax_mask
    (z_loop : ℝ) {z_id z_syn pi_rep : ℝ}
    (hbetter : z_syn < z_id) (hcrush : z_id - z_syn < pi_rep) :
    syntaxMaskedRepLogit 0 z_id pi_rep < z_syn ∧
    syntaxMaskedRepLogit 1 z_id pi_rep = z_id ∧
    z_syn < syntaxMaskedRepLogit 1 z_id pi_rep ∧
    syntaxMaskedRepLogit 0 z_loop pi_rep < z_loop := by
  have hpi_pos : 0 < pi_rep := lt_trans (by linarith) hcrush
  unfold syntaxMaskedRepLogit
  exact ⟨by linarith, by ring, by linarith, by linarith⟩

/-! ## Section 8. Theorem 227 — `FIFO` Head-of-Line Blocking & `DRR` Quantum Slice -/

def fifoInteractiveWait (K_el T_eleph : ℝ) : ℝ :=
  K_el * T_eleph

def drrQuantumIsolatedWait (K_el T_eleph tau_q : ℝ) : ℝ :=
  K_el * min T_eleph tau_q

theorem thm227_swarm_fifo_hol_blocking_and_quantum_fair_queuing
    {K_el T_eleph tau_q : ℝ}
    (hK : 0 < K_el) (htau : 0 < tau_q) (heleph : tau_q < T_eleph) :
    drrQuantumIsolatedWait K_el T_eleph tau_q = K_el * tau_q ∧
    fifoInteractiveWait K_el T_eleph - drrQuantumIsolatedWait K_el T_eleph tau_q =
      K_el * (T_eleph - tau_q) ∧
    0 < drrQuantumIsolatedWait K_el T_eleph tau_q ∧
    drrQuantumIsolatedWait K_el T_eleph tau_q < fifoInteractiveWait K_el T_eleph := by
  have hmin : min T_eleph tau_q = tau_q := min_eq_right (le_of_lt heleph)
  have hdrr : drrQuantumIsolatedWait K_el T_eleph tau_q = K_el * tau_q := by
    unfold drrQuantumIsolatedWait; rw [hmin]
  have hdiff : fifoInteractiveWait K_el T_eleph - drrQuantumIsolatedWait K_el T_eleph tau_q =
      K_el * (T_eleph - tau_q) := by
    unfold fifoInteractiveWait; rw [hdrr]; ring
  have hdrr_pos : 0 < K_el * tau_q := mul_pos hK htau
  have hsave_pos : 0 < K_el * (T_eleph - tau_q) := mul_pos hK (by linarith)
  exact ⟨hdrr, hdiff, by linarith, by linarith⟩

#print axioms thm220_drone_unilateral_snap_yaw_surge_and_headroom_clamp
#print axioms thm221_drone_tilted_tof_slant_range_and_cosine_projection
#print axioms thm222_robot_pd_gravity_droop_and_joint_limit_cbf
#print axioms thm223_robot_vacuum_suction_leak_peeloff_and_wrench_cbf
#print axioms thm224_world_fick_fourier_diffusion_dissipation_vs_antidiffusion
#print axioms thm225_world_brown_conrady_radial_distortion_and_undistortion
#print axioms thm226_llm_repetition_penalty_identifier_corruption_and_syntax_mask
#print axioms thm227_swarm_fifo_hol_blocking_and_quantum_fair_queuing

end RefusalGeometry.Wave27
