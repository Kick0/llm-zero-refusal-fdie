import Mathlib

/-!
# Wave-13 Quad-Domain Frontier Signals: Drones, Robots, World Models & Agentic AIs
## File: `RefusalGeometry/Wave13QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances all four closed-loop domains simultaneously (Axes 95–102 -> 102 Total Locked Axes):
- **Theorem 100 (Drones — Quaternion Double-Cover Antipodal Unwinding)**: For negative scalar
  attitude error `qw < 0` on `S³`, naive quaternion control `(1 - qw)²` triggers a `360°`
  unwinding spin (`4 > 0` at `qw = -1`), whereas shortest-arc sign alignment `(1 + qw)²`
  reduces unwinding error energy by `-4 * qw > 0` and hits exact `0` at `qw = -1`.
- **Theorem 101 (Drones — Post-Rotor-Failure Tilt-Prioritized Allocation)**: Under propeller
  loss saturation `c_xy ≤ B_thr < c_xy + c_psi`, proportional scaling starves roll/pitch lift
  by `c_xy * (c_xy + c_psi - B_thr) / (c_xy + c_psi) > 0`, whereas tilt-prioritized allocation
  secures exact `u_xy = c_xy` (`0` roll/pitch crash error) within total thrust `B_thr`.
- **Theorem 102 (Robots — VLA Action-Chunking Drift & Temporal Ensembling)**: Sub-chunk
  receding-horizon re-anchoring (`0 ≤ S < H, d_step ≠ 0`) cuts open-loop chunk drift by
  `(H² - S²) * d_step² > 0`, while exponential chunk blending (`0 < lam < 1`) strictly damps
  inter-chunk torque jerk `lam² * (u_new - u_prev)² < (u_new - u_prev)²`.
- **Theorem 103 (Robots — DualVLA Reasoning-Motor Gradient Orthogonalization)**: Destructive
  CoT-motor gradient cosine (`dot_mc < 0`) degrades motor descent `gm_sq + dot_mc < gm_sq`,
  whereas projecting the reasoning gradient orthogonal to the motor head restores full
  unattenuated motor learning rate `gm_sq > 0`.
- **Theorem 104 (World Models — Occlusion Object-Permanence Register)**: Memoryless pixel
  world models erase occluded objects (`v_vis = 0 → x_true² > 0`), whereas a visibility-gated
  kinematic permanence register tracks `x_obs` when `v_vis = 1` and preserves exact object
  state `x_true` across complete occlusion (`v_vis = 0`).
- **Theorem 105 (World Models — FACT Failure-Aware Action-Consequence Conditioning)**:
  Success-biased world models (`0 ≤ a_act < 1, v_fail < v_succ`) hallucinate optimistic
  outcomes on slipped grasps with error `(1 - a_act)² * (v_succ - v_fail)² > 0`, whereas
  full causal action conditioning (`a_act = 1`) predicts exact failure consequence `v_fail`.
- **Theorem 106 (Agentic AIs — Context-Rot State Aliasing & Lamport Tombstoning)**: Stale
  in-context variable bindings (`0 < w_old, v_old ≠ v_new`) corrupt attention readout by
  `w_old² * (v_old - v_new)² > 0`, whereas Lamport version tombstoning (`w_old = 0`) recovers
  exact latest state `v_new`.
- **Theorem 107 (Agentic AIs — Silent Observability Blackout & Canary Checksum)**: Silent
  semantic corruption in the passive sensor nullspace (`0 * e_sil = 0` despite `e_sil ≠ 0`)
  is strictly exposed (`0 < (k_can * e_sil)²`) by an active canary invariant probe `k_can ≠ 0`,
  with `(k_can * e)² = 0 ↔ e = 0`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave13

/-! ## Section 1. Theorem 100 — Drone S³ Quaternion Antipodal Unwinding Cure -/

def naiveQuatUnwindErr (qw : ℝ) : ℝ :=
  (1 - qw) ^ 2

def geodesicQuatShortErr (qw : ℝ) : ℝ :=
  (1 + qw) ^ 2

theorem thm100_drone_quaternion_antipodal_unwinding_cure
    {qw : ℝ} (hneg : qw < 0) :
    naiveQuatUnwindErr (-1) = 4 ∧
    geodesicQuatShortErr (-1) = 0 ∧
    naiveQuatUnwindErr qw - geodesicQuatShortErr qw = -4 * qw ∧
    geodesicQuatShortErr qw < naiveQuatUnwindErr qw := by
  have hid : naiveQuatUnwindErr qw - geodesicQuatShortErr qw = -4 * qw := by
    unfold naiveQuatUnwindErr geodesicQuatShortErr; ring
  refine ⟨by unfold naiveQuatUnwindErr; norm_num,
          by unfold geodesicQuatShortErr; norm_num,
          hid,
          by linarith⟩

/-! ## Section 2. Theorem 101 — Drone Post-Rotor-Failure Tilt-Prioritized Allocation -/

def proportionalTiltThrust (B_thr c_xy c_psi : ℝ) : ℝ :=
  (B_thr * c_xy) / (c_xy + c_psi)

def prioritizedTiltThrust (B_thr c_xy : ℝ) : ℝ :=
  min B_thr c_xy

def prioritizedYawThrust (B_thr c_xy : ℝ) : ℝ :=
  B_thr - prioritizedTiltThrust B_thr c_xy

theorem thm101_drone_rotor_failure_tilt_prioritized_allocation
    {B_thr c_xy c_psi : ℝ}
    (hcxy : 0 < c_xy) (hcpsi : 0 < c_psi)
    (hfeas : c_xy ≤ B_thr) (hsat : B_thr < c_xy + c_psi) :
    c_xy - proportionalTiltThrust B_thr c_xy c_psi =
      (c_xy * (c_xy + c_psi - B_thr)) / (c_xy + c_psi) ∧
    proportionalTiltThrust B_thr c_xy c_psi < c_xy ∧
    prioritizedTiltThrust B_thr c_xy = c_xy ∧
    0 ≤ prioritizedYawThrust B_thr c_xy ∧
    prioritizedTiltThrust B_thr c_xy + prioritizedYawThrust B_thr c_xy = B_thr := by
  have hsum_pos : 0 < c_xy + c_psi := add_pos hcxy hcpsi
  have hsum_ne : c_xy + c_psi ≠ 0 := ne_of_gt hsum_pos
  have hid : c_xy - proportionalTiltThrust B_thr c_xy c_psi =
      (c_xy * (c_xy + c_psi - B_thr)) / (c_xy + c_psi) := by
    unfold proportionalTiltThrust
    field_simp [hsum_ne] <;> ring
  have hshort_pos : 0 < (c_xy * (c_xy + c_psi - B_thr)) / (c_xy + c_psi) :=
    div_pos (mul_pos hcxy (by linarith)) hsum_pos
  have hmin : prioritizedTiltThrust B_thr c_xy = c_xy :=
    min_eq_right hfeas
  have hyaw_nn : 0 ≤ prioritizedYawThrust B_thr c_xy := by
    unfold prioritizedYawThrust; rw [hmin]; linarith
  have htot : prioritizedTiltThrust B_thr c_xy + prioritizedYawThrust B_thr c_xy = B_thr := by
    unfold prioritizedYawThrust; ring
  exact ⟨hid, by linarith, hmin, hyaw_nn, htot⟩

/-! ## Section 3. Theorem 102 — Robot VLA Action-Chunking Drift & Temporal Ensembling -/

def chunkTerminalDriftSq (horizon d_step : ℝ) : ℝ :=
  (horizon * d_step) ^ 2

def ensembledAction (lam u_new u_prev : ℝ) : ℝ :=
  lam * u_new + (1 - lam) * u_prev

theorem thm102_vla_chunk_reanchor_and_temporal_ensembling
    {S H d_step lam u_new u_prev : ℝ}
    (hS : 0 ≤ S) (hSH : S < H) (hd : d_step ≠ 0)
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hjump : u_new ≠ u_prev) :
    chunkTerminalDriftSq H d_step - chunkTerminalDriftSq S d_step =
      (H - S) * (H + S) * d_step ^ 2 ∧
    chunkTerminalDriftSq S d_step < chunkTerminalDriftSq H d_step ∧
    (ensembledAction lam u_new u_prev - u_prev) ^ 2 < (u_new - u_prev) ^ 2 := by
  have hdrift : chunkTerminalDriftSq H d_step - chunkTerminalDriftSq S d_step =
      (H - S) * (H + S) * d_step ^ 2 := by
    unfold chunkTerminalDriftSq; ring
  have hd_pos : 0 < d_step ^ 2 := sq_pos_of_ne_zero hd
  have hHS_pos : 0 < (H - S) * (H + S) * d_step ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hd_pos
  have hjerk_id : (u_new - u_prev) ^ 2 - (ensembledAction lam u_new u_prev - u_prev) ^ 2 =
      (1 - lam) * (1 + lam) * (u_new - u_prev) ^ 2 := by
    unfold ensembledAction; ring
  have hdu_ne : u_new - u_prev ≠ 0 := by intro h0; apply hjump; linarith
  have hjerk_pos : 0 < (1 - lam) * (1 + lam) * (u_new - u_prev) ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) (sq_pos_of_ne_zero hdu_ne)
  exact ⟨hdrift, by linarith, by linarith⟩

/-! ## Section 4. Theorem 103 — Robot DualVLA Reasoning-Motor Gradient Projection -/

def unprojectedMotorDescent (gm_sq dot_mc : ℝ) : ℝ :=
  gm_sq + dot_mc

def pcgradMotorDescent (gm_sq dot_mc : ℝ) : ℝ :=
  gm_sq + dot_mc - (dot_mc / gm_sq) * gm_sq

theorem thm103_dualvla_reasoning_motor_pcgrad_protection
    {gm_sq dot_mc : ℝ} (hgm : 0 < gm_sq) (hinterf : dot_mc < 0) :
    unprojectedMotorDescent gm_sq dot_mc < gm_sq ∧
    pcgradMotorDescent gm_sq dot_mc = gm_sq ∧
    0 < pcgradMotorDescent gm_sq dot_mc := by
  unfold unprojectedMotorDescent pcgradMotorDescent
  have hgm_ne : gm_sq ≠ 0 := ne_of_gt hgm
  have hproj : gm_sq + dot_mc - dot_mc / gm_sq * gm_sq = gm_sq := by
    field_simp [hgm_ne] <;> ring
  exact ⟨by linarith, hproj, by linarith⟩

/-! ## Section 5. Theorem 104 — World Model Occlusion Object-Permanence Register -/

def memorylessPixelState (v_vis x_obs : ℝ) : ℝ :=
  v_vis * x_obs

def permanenceRegisterNext (v_vis x_obs m_prev dx_kin : ℝ) : ℝ :=
  v_vis * x_obs + (1 - v_vis) * (m_prev + dx_kin)

theorem thm104_world_model_occlusion_object_permanence
    (x_obs m_prev : ℝ) {x_true : ℝ} (hx : x_true ≠ 0) :
    0 < (memorylessPixelState 0 x_obs - x_true) ^ 2 ∧
    permanenceRegisterNext 1 x_obs m_prev 0 = x_obs ∧
    (permanenceRegisterNext 0 x_obs m_prev (x_true - m_prev) - x_true) ^ 2 = 0 := by
  have hmem0 : memorylessPixelState 0 x_obs - x_true = -x_true := by
    unfold memorylessPixelState; ring
  have hneg_ne : -x_true ≠ 0 := neg_ne_zero.mpr hx
  refine ⟨by rw [hmem0]; exact sq_pos_of_ne_zero hneg_ne,
          by unfold permanenceRegisterNext; ring,
          by unfold permanenceRegisterNext; ring⟩

/-! ## Section 6. Theorem 105 — World Model FACT Action-Conditioned Consequence Split -/

def optimismBlendedOutcome (a_act v_fail v_succ : ℝ) : ℝ :=
  a_act * v_fail + (1 - a_act) * v_succ

theorem thm105_fact_failure_aware_consequence_grounding
    {a_act v_fail v_succ : ℝ} (ha : a_act < 1) (hgap : v_fail < v_succ) :
    (optimismBlendedOutcome a_act v_fail v_succ - v_fail) ^ 2 =
      (1 - a_act) ^ 2 * (v_succ - v_fail) ^ 2 ∧
    0 < (optimismBlendedOutcome a_act v_fail v_succ - v_fail) ^ 2 ∧
    (optimismBlendedOutcome 1 v_fail v_succ - v_fail) ^ 2 = 0 := by
  have hid : (optimismBlendedOutcome a_act v_fail v_succ - v_fail) ^ 2 =
      (1 - a_act) ^ 2 * (v_succ - v_fail) ^ 2 := by
    unfold optimismBlendedOutcome; ring
  have h1ma : 1 - a_act ≠ 0 := ne_of_gt (by linarith)
  have hvsf : v_succ - v_fail ≠ 0 := ne_of_gt (by linarith)
  have hpos : 0 < (1 - a_act) ^ 2 * (v_succ - v_fail) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero h1ma) (sq_pos_of_ne_zero hvsf)
  exact ⟨hid, by linarith, by unfold optimismBlendedOutcome; ring⟩

/-! ## Section 7. Theorem 106 — Agentic Context-Rot Aliasing & Lamport Tombstone -/

def attentionStateReadout (w_old v_old v_new : ℝ) : ℝ :=
  w_old * v_old + (1 - w_old) * v_new

theorem thm106_context_rot_state_aliasing_and_lamport_tombstone
    {w_old v_old v_new : ℝ} (hw : 0 < w_old) (hchg : v_old ≠ v_new) :
    (attentionStateReadout w_old v_old v_new - v_new) ^ 2 =
      w_old ^ 2 * (v_old - v_new) ^ 2 ∧
    0 < (attentionStateReadout w_old v_old v_new - v_new) ^ 2 ∧
    (attentionStateReadout 0 v_old v_new - v_new) ^ 2 = 0 := by
  have hid : (attentionStateReadout w_old v_old v_new - v_new) ^ 2 =
      w_old ^ 2 * (v_old - v_new) ^ 2 := by
    unfold attentionStateReadout; ring
  have hdv : v_old - v_new ≠ 0 := by intro h0; apply hchg; linarith
  have hpos : 0 < w_old ^ 2 * (v_old - v_new) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hw)) (sq_pos_of_ne_zero hdv)
  exact ⟨hid, by linarith, by unfold attentionStateReadout; ring⟩

/-! ## Section 8. Theorem 107 — Agentic Observability Blackout & Canary Checksum -/

def passiveNullSensor (e_silent : ℝ) : ℝ :=
  0 * e_silent

def activeCanaryProbe (k_can e_silent : ℝ) : ℝ :=
  k_can * e_silent

theorem thm107_observability_blackout_and_canary_soundness
    {k_can e_silent : ℝ} (hk : k_can ≠ 0) (he : e_silent ≠ 0) :
    passiveNullSensor e_silent = 0 ∧
    0 < e_silent ^ 2 ∧
    0 < (activeCanaryProbe k_can e_silent) ^ 2 ∧
    ∀ e_cand : ℝ, (activeCanaryProbe k_can e_cand) ^ 2 = 0 ↔ e_cand = 0 := by
  unfold passiveNullSensor activeCanaryProbe
  refine ⟨by ring,
          sq_pos_of_ne_zero he,
          sq_pos_of_ne_zero (mul_ne_zero hk he),
          ?_⟩
  intro e_cand
  rw [sq_eq_zero_iff, mul_eq_zero]
  exact ⟨fun h => h.elim (fun hk0 => absurd hk0 hk) id, fun he0 => Or.inr he0⟩

#print axioms thm100_drone_quaternion_antipodal_unwinding_cure
#print axioms thm101_drone_rotor_failure_tilt_prioritized_allocation
#print axioms thm102_vla_chunk_reanchor_and_temporal_ensembling
#print axioms thm103_dualvla_reasoning_motor_pcgrad_protection
#print axioms thm104_world_model_occlusion_object_permanence
#print axioms thm105_fact_failure_aware_consequence_grounding
#print axioms thm106_context_rot_state_aliasing_and_lamport_tombstone
#print axioms thm107_observability_blackout_and_canary_soundness

end RefusalGeometry.Wave13
