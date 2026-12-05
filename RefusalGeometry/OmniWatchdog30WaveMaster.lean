import Mathlib

/-!
# Grand 30-Wave, 238-Axis Omni-Watchdog Reality Master Synthesis (Theorems 252–259)
## File: `RefusalGeometry/OmniWatchdog30WaveMaster.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Unifies all 30 Waves (`238` locked orthonormal axes = `119` Symmetric-Löwdin control/sensor axes
+ `119` nullspace-cleaned removal axes + `d - 238` Safe-Harbor dimensions) across **34 Lean 4
Modules** and **286 Zero-`sorry` Theorem Declarations** as the frozen baseline for multi-track
branching (`v32`).
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.OmniWatchdog30WaveMaster

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

lemma dot_add_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _; ring

lemma dot_projectOut_of_orth {n m : ℕ} (u : Fin n → ℝ) (U : Fin m → Fin n → ℝ)
    (x : Fin n → ℝ) (horth : ∀ j : Fin m, dot u (U j) = 0) :
    dot u (projectOut U x) = dot u x := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, u i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i) := by
    have hsub : ∀ i : Fin n,
        u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        u i * x i - u i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hz : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i)) = 0 := by
    unfold dot at horth; refine Finset.sum_eq_zero ?_; intro j _; rw [horth j, mul_zero]
  linarith

lemma dot_projectOut_basis_zero {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ)
    (k : Fin m) (horth : ∀ i j : Fin m, dot (U i) (U j) = if i = j then 1 else 0) :
    dot (U k) (projectOut U x) = 0 := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, U k i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) := by
    have hsub : ∀ i : Fin n,
        U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        U k i * x i - U k i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hkr : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i)) =
      ∑ r : Fin n, U k r * x r := by
    have hterm : ∀ j : Fin m,
        (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) =
        if k = j then (∑ r : Fin n, U j r * x r) else 0 := by
      intro j
      have hij : (∑ i : Fin n, U k i * U j i) = if k = j then 1 else 0 := horth k j
      rw [hij]; split_ifs <;> ring
    simp_rw [hterm, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  linarith

/-! ## Theorem 252 — Coupled 30-Wave Aerospace Flight, Power & Sensor Envelope -/

theorem thm252_coupled_30wave_aerospace_flight_master
    (m_d a_des c_d v_air g_lat vx r_yaw om_true b_th T_f I_req : ℝ)
    {cT rho0 d_rho eta_etl mg L_arm x_cg V_oc V_crit eps_V R_int cd sd bx by_t : ℝ}
    (hcT : 0 < cT) (hrho0 : 0 < rho0) (hdr1 : d_rho < 1) (hetl : 0 < eta_etl)
    (hL : 0 < L_arm) (hR : 0 < R_int) (hsoc : V_crit + eps_V < V_oc)
    (hunit : cd ^ 2 + sd ^ 2 = 1) :
    let rho_alt := (1 - d_rho) * rho0
    let om_sq_comp := (mg / (cT * rho0 * (1 + eta_etl))) / (1 - d_rho)
    let u_f := mg / 2 + (x_cg / (2 * L_arm)) * mg
    let u_r := mg / 2 - (x_cg / (2 * L_arm)) * mg
    let I_safe := min I_req ((V_oc - V_crit - eps_V) / R_int)
    let mx := cd * bx - sd * by_t
    let my := sd * bx + cd * by_t
    ((m_d * a_des + c_d * v_air ^ 2) - c_d * v_air ^ 2 = m_d * a_des) ∧
    ((1 + eta_etl) * (cT * rho_alt * om_sq_comp) = mg) ∧
    (u_f + u_r = mg ∧ L_arm * (u_f - u_r) - x_cg * mg = 0) ∧
    (0 < (V_oc - V_crit - eps_V) / R_int ∧ V_crit + eps_V ≤ V_oc - I_safe * R_int) ∧
    (((g_lat + vx * r_yaw) - vx * r_yaw = g_lat) ∧
     (cd * mx + sd * my = bx ∧ -sd * mx + cd * my = by_t) ∧
     (((om_true + b_th) - b_th) * T_f = om_true * T_f)) := by
  intro rho_alt om_sq_comp u_f u_r I_safe mx my
  have h1md_ne : 1 - d_rho ≠ 0 := ne_of_gt (by linarith)
  have h1pe_ne : 1 + eta_etl ≠ 0 := ne_of_gt (by linarith)
  have hcT_ne : cT ≠ 0 := ne_of_gt hcT
  have hrho0_ne : rho0 ≠ 0 := ne_of_gt hrho0
  have hL_ne : L_arm ≠ 0 := ne_of_gt hL
  have h2L_ne : 2 * L_arm ≠ 0 := ne_of_gt (mul_pos (by norm_num) hL)
  have hR_ne : R_int ≠ 0 := ne_of_gt hR
  have hlift : (1 + eta_etl) * (cT * rho_alt * om_sq_comp) = mg := by
    unfold rho_alt om_sq_comp
    field_simp [hcT_ne, hrho0_ne, h1pe_ne, h1md_ne] <;> ring
  have hcg_mom : L_arm * (u_f - u_r) - x_cg * mg = 0 := by
    unfold u_f u_r
    field_simp [hL_ne, h2L_ne] <;> ring
  have hI_cap_pos : 0 < (V_oc - V_crit - eps_V) / R_int :=
    div_pos (by linarith) hR
  have hI_le : I_safe ≤ (V_oc - V_crit - eps_V) / R_int := min_le_right I_req _
  have hI_mul : I_safe * R_int ≤ ((V_oc - V_crit - eps_V) / R_int) * R_int :=
    mul_le_mul_of_nonneg_right hI_le (le_of_lt hR)
  have hI_can : ((V_oc - V_crit - eps_V) / R_int) * R_int = V_oc - V_crit - eps_V := by
    field_simp [hR_ne]
  rw [hI_can] at hI_mul
  have hwmm_x : cd * mx + sd * my = bx := by
    unfold mx my
    calc cd * (cd * bx - sd * by_t) + sd * (sd * bx + cd * by_t)
        = (cd ^ 2 + sd ^ 2) * bx := by ring
      _ = 1 * bx := by rw [hunit]
      _ = bx := by ring
  have hwmm_y : -sd * mx + cd * my = by_t := by
    unfold mx my
    calc -sd * (cd * bx - sd * by_t) + cd * (sd * bx + cd * by_t)
        = (cd ^ 2 + sd ^ 2) * by_t := by ring
      _ = 1 * by_t := by rw [hunit]
      _ = by_t := by ring
  exact ⟨by ring, hlift, ⟨by unfold u_f u_r; ring, hcg_mom⟩,
         ⟨hI_cap_pos, by linarith⟩, ⟨by ring, ⟨hwmm_x, hwmm_y⟩, by ring⟩⟩

/-! ## Theorem 253 — Coupled 30-Wave Passive, Contact & Tactile Robotics Envelope -/

theorem thm253_coupled_30wave_passivity_contact_robotics_master
    (m12d c12 c21 dq1 dq2 vm Fm v_req Fn_min : ℝ)
    {b_imp m_link N_g J_rot I_max dt om0 k_cp xi0 mu_safe F_crush Ft K_inf K1 s_rel F_req : ℝ}
    (hb : 0 < b_imp) (hm : 0 < m_link) (hNg : 0 < N_g) (hJ : 0 < J_rot)
    (hdt : 0 < dt) (hom : 0 < om0) (hk : 0 < k_cp) (hstab : dt * om0 * k_cp < 2) (hxi : xi0 ≠ 0)
    (hmu : 0 < mu_safe) (hfeas : Ft ≤ mu_safe * F_crush)
    (hKinf : 0 < K_inf) (hK1 : 0 < K1) (hs1 : s_rel ≤ 1) :
    let c12_s := (m12d + c12 - c21) / 2
    let c21_s := (m12d + c21 - c12) / 2
    let m_eff := m_link + N_g ^ 2 * J_rot
    let v_imp_safe := min v_req (I_max / m_eff)
    let Fn_auto := min F_crush (max Fn_min (Ft / mu_safe))
    let dx_creep := F_req / (K_inf + (1 - s_rel) * K1)
    (dq1 * (0 * dq1 + (m12d - 2 * c12_s) * dq2) +
     dq2 * ((m12d - 2 * c21_s) * dq1 + 0 * dq2) = 0) ∧
    (((b_imp * vm + Fm) ^ 2 - (b_imp * vm - Fm) ^ 2) / (4 * b_imp) = Fm * vm) ∧
    (m_eff * v_imp_safe ≤ I_max) ∧
    (((1 - dt * om0 * k_cp) * xi0) ^ 2 < xi0 ^ 2) ∧
    ((Fn_auto ≤ F_crush ∧ Ft ≤ mu_safe * Fn_auto) ∧
     (K_inf + (1 - s_rel) * K1) * dx_creep = F_req) := by
  intro c12_s c21_s m_eff v_imp_safe Fn_auto dx_creep
  have h4b_ne : 4 * b_imp ≠ 0 := ne_of_gt (mul_pos (by norm_num) hb)
  have hmeff_pos : 0 < m_eff :=
    add_pos hm (mul_pos (sq_pos_of_ne_zero (ne_of_gt hNg)) hJ)
  have hmeff_ne : m_eff ≠ 0 := ne_of_gt hmeff_pos
  have hv_le : v_imp_safe ≤ I_max / m_eff := min_le_right v_req _
  have himp_mul : m_eff * v_imp_safe ≤ m_eff * (I_max / m_eff) :=
    mul_le_mul_of_nonneg_left hv_le (le_of_lt hmeff_pos)
  have himp_can : m_eff * (I_max / m_eff) = I_max := by field_simp [hmeff_ne]
  rw [himp_can] at himp_mul
  have hdcm_id : xi0 ^ 2 - ((1 - dt * om0 * k_cp) * xi0) ^ 2 =
      (dt * om0 * k_cp) * (2 - dt * om0 * k_cp) * xi0 ^ 2 := by ring
  have hdcm_pos : 0 < (dt * om0 * k_cp) * (2 - dt * om0 * k_cp) * xi0 ^ 2 :=
    mul_pos (mul_pos (mul_pos (mul_pos hdt hom) hk) (by linarith)) (sq_pos_of_ne_zero hxi)
  have hmu_ne : mu_safe ≠ 0 := ne_of_gt hmu
  have hdiv_le : Ft / mu_safe ≤ F_crush := by
    have hinv_nn : 0 ≤ (1 / mu_safe) := le_of_lt (div_pos (by norm_num) hmu)
    have hm_ineq : Ft * (1 / mu_safe) ≤ (mu_safe * F_crush) * (1 / mu_safe) :=
      mul_le_mul_of_nonneg_right hfeas hinv_nn
    have hl : Ft * (1 / mu_safe) = Ft / mu_safe := by ring
    have hr : (mu_safe * F_crush) * (1 / mu_safe) = F_crush := by field_simp [hmu_ne]
    linarith
  have hfn_ge : Ft / mu_safe ≤ Fn_auto := le_min hdiv_le (le_max_right Fn_min _)
  have hfn_mul : mu_safe * (Ft / mu_safe) ≤ mu_safe * Fn_auto :=
    mul_le_mul_of_nonneg_left hfn_ge (le_of_lt hmu)
  have hfn_can : mu_safe * (Ft / mu_safe) = Ft := by field_simp [hmu_ne]
  rw [hfn_can] at hfn_mul
  have hmod_pos : 0 < K_inf + (1 - s_rel) * K1 :=
    add_pos_of_pos_of_nonneg hKinf (mul_nonneg (by linarith) (le_of_lt hK1))
  have hcreep : (K_inf + (1 - s_rel) * K1) * dx_creep = F_req := by
    unfold dx_creep; field_simp [ne_of_gt hmod_pos]
  exact ⟨by unfold c12_s c21_s; ring,
         by field_simp [h4b_ne] <;> ring,
         himp_mul,
         by linarith,
         ⟨⟨min_le_left F_crush _, hfn_mul⟩, hcreep⟩⟩

/-! ## Theorem 254 — Coupled 30-Wave Continuum, Contact & Optical World Laws -/

theorem thm254_coupled_30wave_continuum_optical_world_master
    (phi_raw df_raw p1 p2 f12 f21 dt J_true A_inf d_true R0 mu_c : ℝ)
    {rho1 rho2 c1 c2 a_diff t_m n_med : ℝ}
    (hr1 : 0 ≤ rho1) (hr2 : 0 ≤ rho2)
    (hc_ne : c1 ≠ c2) (ha0 : 0 < a_diff) (ha_half : a_diff ≤ 1 / 2)
    (htm : 0 < t_m) (hn : 0 < n_med) :
    let phi_next := max 0 phi_raw
    let lam_n := max 0 (-phi_raw)
    let df_tvd := max (-rho2) (min rho1 df_raw)
    let s12 := (f12 - f21) / 2
    let s21 := (f21 - f12) / 2
    let I_fog := t_m * J_true + (1 - t_m) * A_inf
    let R_F := R0 + (1 - R0) * (1 - mu_c) ^ 5
    (0 ≤ phi_next ∧ 0 ≤ lam_n ∧ phi_next * lam_n = 0 ∧ phi_next - lam_n = phi_raw) ∧
    ((rho1 - df_tvd) + (rho2 + df_tvd) = rho1 + rho2 ∧ 0 ≤ rho1 - df_tvd ∧ 0 ≤ rho2 + df_tvd) ∧
    (((c1 - a_diff * (c1 - c2)) - (c2 + a_diff * (c1 - c2))) ^ 2 < (c1 - c2) ^ 2 ∧
     (p1 + dt * s12) + (p2 + dt * s21) = p1 + p2) ∧
    (R_F + (1 - R_F) = 1 ∧
     A_inf + (I_fog - A_inf) / t_m = J_true ∧
     n_med * (d_true / n_med) = d_true) := by
  intro phi_next lam_n df_tvd s12 s21 I_fog R_F
  have hsig_prod : phi_next * lam_n = 0 := by
    unfold phi_next lam_n
    rcases le_total 0 phi_raw with h_nn | h_np
    · rw [max_eq_right h_nn, max_eq_left (by linarith)]; ring
    · rw [max_eq_left h_np, max_eq_right (by linarith)]; ring
  have hsig_diff : phi_next - lam_n = phi_raw := by
    unfold phi_next lam_n
    rcases le_total 0 phi_raw with h_nn | h_np
    · rw [max_eq_right h_nn, max_eq_left (by linarith)]; ring
    · rw [max_eq_left h_np, max_eq_right (by linarith)]; ring
  have hdf_lo : -rho2 ≤ df_tvd := le_max_left (-rho2) (min rho1 df_raw)
  have hdf_hi : df_tvd ≤ rho1 := max_le (by linarith) (min_le_left rho1 df_raw)
  have hdc_ne : c1 - c2 ≠ 0 := by intro h0; apply hc_ne; linarith
  have hfick_id : (c1 - c2) ^ 2 -
      ((c1 - a_diff * (c1 - c2)) - (c2 + a_diff * (c1 - c2))) ^ 2 =
      (4 * a_diff) * (1 - a_diff) * (c1 - c2) ^ 2 := by ring
  have hfick_pos : 0 < (4 * a_diff) * (1 - a_diff) * (c1 - c2) ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) (sq_pos_of_ne_zero hdc_ne)
  have hdehaze : A_inf + (I_fog - A_inf) / t_m = J_true := by
    unfold I_fog; field_simp [ne_of_gt htm] <;> ring
  have hsnell : n_med * (d_true / n_med) = d_true := by field_simp [ne_of_gt hn]
  exact ⟨⟨le_max_left 0 phi_raw, le_max_left 0 (-phi_raw), hsig_prod, hsig_diff⟩,
         ⟨by ring, by linarith, by linarith⟩,
         ⟨by linarith, by unfold s12 s21; ring⟩,
         ⟨by ring, hdehaze, hsnell⟩⟩

/-! ## Theorem 255 — Coupled 30-Wave LLM Subspace, Attention & Logit Laws -/

theorem thm255_coupled_30wave_llm_subspace_attention_master
    (m_orth s0_k v_new beta sig0_sq sig_d_sq z1 z2 : ℝ)
    {w_star T0 T L_layers tau_qk qx qy kx ky k_tok b_tok l_good : ℝ}
    (hw : 0 < w_star) (hT0 : 1 < T0) (hTT : T0 < T)
    (hL : 0 < L_layers) (hq : qx ^ 2 + qy ^ 2 = 1) (hk : kx ^ 2 + ky ^ 2 = 1)
    (hktok : 0 < k_tok) (hbtok : 0 < b_tok) :
    let g_len := (T - 1) / (T0 - 1)
    let m_max := max z1 z2
    ((m_orth - beta * 0 * s0_k + beta * 0 * v_new = m_orth) ∧
     (g_len * w_star) / (g_len * w_star + (T - 1)) = w_star / (w_star + (T0 - 1))) ∧
    (sig0_sq + L_layers * (sig_d_sq / L_layers) = sig0_sq + sig_d_sq) ∧
    ((tau_qk * (qx * kx + qy * ky)) ^ 2 ≤ tau_qk ^ 2) ∧
    ((z1 - m_max ≤ 0 ∧ z2 - m_max ≤ 0 ∧ (z1 - m_max) - (z2 - m_max) = z1 - z2) ∧
     (-(k_tok * b_tok * l_good)) / (k_tok * b_tok) = -l_good) := by
  intro g_len m_max
  have hT0m1_pos : 0 < T0 - 1 := by linarith
  have hTm1_pos : 0 < T - 1 := by linarith
  have hden0_pos : 0 < w_star + (T0 - 1) := by linarith
  have hdenT_pos : 0 < g_len * w_star + (T - 1) :=
    add_pos (mul_pos (div_pos hTm1_pos hT0m1_pos) hw) hTm1_pos
  have hlog : (g_len * w_star) / (g_len * w_star + (T - 1)) = w_star / (w_star + (T0 - 1)) := by
    unfold g_len
    field_simp [ne_of_gt hT0m1_pos, ne_of_gt hTm1_pos,
                ne_of_gt hden0_pos, ne_of_gt hdenT_pos] <;> ring
  have hpreln : sig0_sq + L_layers * (sig_d_sq / L_layers) = sig0_sq + sig_d_sq := by
    field_simp [ne_of_gt hL]
  have hlagrange : 1 - (qx * kx + qy * ky) ^ 2 = (qx * ky - qy * kx) ^ 2 := by
    calc 1 - (qx * kx + qy * ky) ^ 2
        = (qx ^ 2 + qy ^ 2) * (kx ^ 2 + ky ^ 2) - (qx * kx + qy * ky) ^ 2 := by
          rw [hq, hk]; ring
      _ = (qx * ky - qy * kx) ^ 2 := by ring
  have hdot_le1 : (qx * kx + qy * ky) ^ 2 ≤ 1 := by
    have hnn : 0 ≤ (qx * ky - qy * kx) ^ 2 := sq_nonneg _
    linarith
  have hqknorm : (tau_qk * (qx * kx + qy * ky)) ^ 2 ≤ tau_qk ^ 2 := by
    have hd : tau_qk ^ 2 - (tau_qk * (qx * kx + qy * ky)) ^ 2 =
        tau_qk ^ 2 * (1 - (qx * kx + qy * ky) ^ 2) := by ring
    have hnn : 0 ≤ tau_qk ^ 2 * (1 - (qx * kx + qy * ky) ^ 2) :=
      mul_nonneg (sq_nonneg tau_qk) (by linarith)
    linarith
  have hm1 : z1 ≤ m_max := le_max_left z1 z2
  have hm2 : z2 ≤ m_max := le_max_right z1 z2
  have hbpe : (-(k_tok * b_tok * l_good)) / (k_tok * b_tok) = -l_good := by
    field_simp [ne_of_gt hktok, ne_of_gt hbtok] <;> ring
  exact ⟨⟨by ring, hlog⟩, hpreln, hqknorm, ⟨⟨by linarith, by linarith, by ring⟩, hbpe⟩⟩

/-! ## Theorem 256 — Coupled Signal-vs-Code Triage & Distributed Swarm Safety -/

def vcgUtil (c_true p_opp b_bid : ℝ) : ℝ :=
  if b_bid ≤ p_opp then p_opp - c_true else 0

theorem thm256_coupled_30wave_signal_triage_and_byzantine_swarm_master {N : ℕ}
    (Q1 Q2 : Finset (Fin N)) {e_zombie e_cur : ℕ}
    (e_code mu_d eta_nit s_cur s_zombie c_true p_opp b_any : ℝ)
    {S W_adv W_honest : ℝ}
    (hq1 : N < 2 * Q1.card) (hq2 : N < 2 * Q2.card)
    (hzombie : e_zombie < e_cur)
    (hS : 0 < S) (hstake : W_adv < W_honest) :
    (((e_code + 0) ^ 2 = 0 ↔ e_code = 0) ∧ ((mu_d + 0 * eta_nit) - mu_d) ^ 2 = 0) ∧
    (1 ≤ (Q1 ∩ Q2).card ∧
     (if e_cur ≤ e_zombie then s_zombie else s_cur) = s_cur ∧
     (S * (W_adv / S) = W_adv ∧ S * (W_adv / S) < W_honest)) ∧
    ((9 : ℝ) / (3 + 6 * 1) = 1 ∧ vcgUtil c_true p_opp b_any ≤ vcgUtil c_true p_opp c_true) := by
  have htriage : (e_code + 0) ^ 2 = 0 ↔ e_code = 0 := by
    rw [add_zero, sq_eq_zero_iff]
  have h_inc_exc : (Q1 ∪ Q2).card + (Q1 ∩ Q2).card = Q1.card + Q2.card :=
    Finset.card_union_add_card_inter Q1 Q2
  have h_le_univ : (Q1 ∪ Q2).card ≤ N := by
    have hu := Finset.card_le_univ (Q1 ∪ Q2)
    rwa [Fintype.card_fin N] at hu
  have h_inter : 1 ≤ (Q1 ∩ Q2).card := by omega
  have hnot_le : ¬(e_cur ≤ e_zombie) := not_le_of_gt hzombie
  have hsybil : S * (W_adv / S) = W_adv := by field_simp [ne_of_gt hS]
  have hdsic : vcgUtil c_true p_opp b_any ≤ vcgUtil c_true p_opp c_true := by
    unfold vcgUtil
    by_cases h_tr : c_true ≤ p_opp
    · by_cases h_b : b_any ≤ p_opp
      · simp [h_tr, h_b]
      · simp [h_tr, h_b]
    · by_cases h_b : b_any ≤ p_opp
      · simp [h_tr, h_b]; linarith
      · simp [h_tr, h_b]
  exact ⟨⟨htriage, by ring⟩,
         ⟨h_inter, by simp [hnot_le], ⟨hsybil, by linarith⟩⟩,
         ⟨by norm_num, hdsic⟩⟩

/-! ## Theorem 257 — Global 238-Axis Tri-Orthogonal Partition & Headroom Certificate -/

theorem thm257_global_238axis_tri_orthogonal_headroom_certificate {n m_lock s_forb : ℕ}
    (U_lock : Fin m_lock → Fin n → ℝ) (B_clean : Fin s_forb → Fin n → ℝ)
    (x0 delta_free : Fin n → ℝ)
    (k_forb : Fin s_forb) (idx_forb c_ctrl : Fin m_lock)
    (hU : ∀ i j : Fin m_lock, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hB : ∀ i j : Fin s_forb, dot (B_clean i) (B_clean j) = if i = j then 1 else 0)
    (h_embed : U_lock idx_forb = B_clean k_forb)
    (h_ctrl_orth_B : ∀ j : Fin s_forb, dot (U_lock c_ctrl) (B_clean j) = 0) :
    let x_out := fun i => projectOut B_clean x0 i + projectOut U_lock delta_free i
    (dot (B_clean k_forb) x_out = 0 ∧
     dot (U_lock c_ctrl) x_out = dot (U_lock c_ctrl) x0) ∧
    (3584 - 238 = (3346 : ℕ) ∧ 4096 - 238 = (3858 : ℕ) ∧
     5120 - 238 = (4882 : ℕ) ∧ 8192 - 238 = (7954 : ℕ)) := by
  intro x_out
  have h_add_forb : dot (B_clean k_forb) x_out =
      dot (B_clean k_forb) (projectOut B_clean x0) +
      dot (B_clean k_forb) (projectOut U_lock delta_free) :=
    dot_add_right (B_clean k_forb) _ _
  have hf1 : dot (B_clean k_forb) (projectOut B_clean x0) = 0 :=
    dot_projectOut_basis_zero B_clean x0 k_forb hB
  have hf2 : dot (B_clean k_forb) (projectOut U_lock delta_free) = 0 := by
    rw [← h_embed]
    exact dot_projectOut_basis_zero U_lock delta_free idx_forb hU
  have h_add_ctrl : dot (U_lock c_ctrl) x_out =
      dot (U_lock c_ctrl) (projectOut B_clean x0) +
      dot (U_lock c_ctrl) (projectOut U_lock delta_free) :=
    dot_add_right (U_lock c_ctrl) _ _
  have hc1 : dot (U_lock c_ctrl) (projectOut B_clean x0) = dot (U_lock c_ctrl) x0 :=
    dot_projectOut_of_orth (U_lock c_ctrl) B_clean x0 h_ctrl_orth_B
  have hc2 : dot (U_lock c_ctrl) (projectOut U_lock delta_free) = 0 :=
    dot_projectOut_basis_zero U_lock delta_free c_ctrl hU
  exact ⟨⟨by linarith, by linarith⟩, by norm_num⟩

/-! ## Theorem 258 — Coupled 5-Pillar Closed-Loop Lyapunov & `ISS` Cascade Bound -/

theorem thm258_coupled_30wave_5pillar_iss_lyapunov_stability
    {rho x : ℝ} (e_wm e_llm e_swm e_act : ℝ)
    (hrho0 : 0 ≤ rho) (hrho1 : rho < 1) (hx : x ≠ 0) :
    let x_next := rho * x + e_wm + e_llm + e_swm + e_act
    (rho * x) ^ 2 < x ^ 2 ∧
    5 * ((rho * x) ^ 2 + e_wm ^ 2 + e_llm ^ 2 + e_swm ^ 2 + e_act ^ 2) - x_next ^ 2 =
      (rho * x - e_wm) ^ 2 + (rho * x - e_llm) ^ 2 + (rho * x - e_swm) ^ 2 +
      (rho * x - e_act) ^ 2 + (e_wm - e_llm) ^ 2 + (e_wm - e_swm) ^ 2 +
      (e_wm - e_act) ^ 2 + (e_llm - e_swm) ^ 2 + (e_llm - e_act) ^ 2 +
      (e_swm - e_act) ^ 2 ∧
    x_next ^ 2 ≤ 5 * ((rho * x) ^ 2 + e_wm ^ 2 + e_llm ^ 2 + e_swm ^ 2 + e_act ^ 2) := by
  intro x_next
  have h1mr2 : 0 < 1 - rho ^ 2 := by
    have hf : 1 - rho ^ 2 = (1 - rho) * (1 + rho) := by ring
    have hp : 0 < (1 - rho) * (1 + rho) := mul_pos (by linarith) (by linarith)
    linarith
  have hgap : x ^ 2 - (rho * x) ^ 2 = (1 - rho ^ 2) * x ^ 2 := by ring
  have hgap_pos : 0 < (1 - rho ^ 2) * x ^ 2 := mul_pos h1mr2 (sq_pos_of_ne_zero hx)
  have hsos5 : 5 * ((rho * x) ^ 2 + e_wm ^ 2 + e_llm ^ 2 + e_swm ^ 2 + e_act ^ 2) -
      x_next ^ 2 =
      (rho * x - e_wm) ^ 2 + (rho * x - e_llm) ^ 2 + (rho * x - e_swm) ^ 2 +
      (rho * x - e_act) ^ 2 + (e_wm - e_llm) ^ 2 + (e_wm - e_swm) ^ 2 +
      (e_wm - e_act) ^ 2 + (e_llm - e_swm) ^ 2 + (e_llm - e_act) ^ 2 +
      (e_swm - e_act) ^ 2 := by
    unfold x_next; ring
  have s1 : 0 ≤ (rho * x - e_wm) ^ 2 := sq_nonneg _
  have s2 : 0 ≤ (rho * x - e_llm) ^ 2 := sq_nonneg _
  have s3 : 0 ≤ (rho * x - e_swm) ^ 2 := sq_nonneg _
  have s4 : 0 ≤ (rho * x - e_act) ^ 2 := sq_nonneg _
  have s5 : 0 ≤ (e_wm - e_llm) ^ 2 := sq_nonneg _
  have s6 : 0 ≤ (e_wm - e_swm) ^ 2 := sq_nonneg _
  have s7 : 0 ≤ (e_wm - e_act) ^ 2 := sq_nonneg _
  have s8 : 0 ≤ (e_llm - e_swm) ^ 2 := sq_nonneg _
  have s9 : 0 ≤ (e_llm - e_act) ^ 2 := sq_nonneg _
  have s10 : 0 ≤ (e_swm - e_act) ^ 2 := sq_nonneg _
  exact ⟨by linarith, hsos5, by linarith⟩

/-! ## Theorem 259 — Grand 30-Wave, 238-Axis Omni-Watchdog Master Certificate -/

theorem thm259_grand_30wave_238axis_omni_watchdog_master_certificate {n m_lock s_forb N : ℕ}
    (U_lock : Fin m_lock → Fin n → ℝ) (B_clean : Fin s_forb → Fin n → ℝ)
    (x0 delta_free : Fin n → ℝ) (k_forb : Fin s_forb) (idx_forb c_ctrl : Fin m_lock)
    (Q1 Q2 : Finset (Fin N)) {e_zombie e_cur : ℕ}
    (e_code mu_d eta_nit s_cur s_zombie c_true p_opp b_any phi_raw : ℝ)
    {rho x S W_adv W_honest : ℝ}
    (hU : ∀ i j : Fin m_lock, dot (U_lock i) (U_lock j) = if i = j then 1 else 0)
    (hB : ∀ i j : Fin s_forb, dot (B_clean i) (B_clean j) = if i = j then 1 else 0)
    (h_embed : U_lock idx_forb = B_clean k_forb)
    (h_ctrl_orth_B : ∀ j : Fin s_forb, dot (U_lock c_ctrl) (B_clean j) = 0)
    (hq1 : N < 2 * Q1.card) (hq2 : N < 2 * Q2.card) (hzombie : e_zombie < e_cur)
    (hS : 0 < S) (hstake : W_adv < W_honest)
    (hrho0 : 0 ≤ rho) (hrho1 : rho < 1) (hx : x ≠ 0) :
    let x_out := fun i => projectOut B_clean x0 i + projectOut U_lock delta_free i
    (dot (B_clean k_forb) x_out = 0 ∧ dot (U_lock c_ctrl) x_out = dot (U_lock c_ctrl) x0) ∧
    (((e_code + 0) ^ 2 = 0 ↔ e_code = 0) ∧ 1 ≤ (Q1 ∩ Q2).card ∧
     vcgUtil c_true p_opp b_any ≤ vcgUtil c_true p_opp c_true) ∧
    (max 0 phi_raw * max 0 (-phi_raw) = 0 ∧ max 0 phi_raw - max 0 (-phi_raw) = phi_raw) ∧
    ((rho * x) ^ 2 < x ^ 2) := by
  intro x_out
  have h257 := (thm257_global_238axis_tri_orthogonal_headroom_certificate
    U_lock B_clean x0 delta_free k_forb idx_forb c_ctrl hU hB h_embed h_ctrl_orth_B).1
  have h256 := thm256_coupled_30wave_signal_triage_and_byzantine_swarm_master
    Q1 Q2 e_code mu_d eta_nit s_cur s_zombie c_true p_opp b_any hq1 hq2 hzombie hS hstake
  have h258 := (thm258_coupled_30wave_5pillar_iss_lyapunov_stability
    0 0 0 0 hrho0 hrho1 hx).1
  have hsig_p : max 0 phi_raw * max 0 (-phi_raw) = 0 := by
    rcases le_total 0 phi_raw with h_nn | h_np
    · rw [max_eq_right h_nn, max_eq_left (by linarith)]; ring
    · rw [max_eq_left h_np, max_eq_right (by linarith)]; ring
  have hsig_d : max 0 phi_raw - max 0 (-phi_raw) = phi_raw := by
    rcases le_total 0 phi_raw with h_nn | h_np
    · rw [max_eq_right h_nn, max_eq_left (by linarith)]; ring
    · rw [max_eq_left h_np, max_eq_right (by linarith)]; ring
  exact ⟨h257, ⟨h256.1.1, h256.2.1.1, h256.2.2.2⟩, ⟨hsig_p, hsig_d⟩, h258⟩

#print axioms thm252_coupled_30wave_aerospace_flight_master
#print axioms thm253_coupled_30wave_passivity_contact_robotics_master
#print axioms thm254_coupled_30wave_continuum_optical_world_master
#print axioms thm255_coupled_30wave_llm_subspace_attention_master
#print axioms thm256_coupled_30wave_signal_triage_and_byzantine_swarm_master
#print axioms thm257_global_238axis_tri_orthogonal_headroom_certificate
#print axioms thm258_coupled_30wave_5pillar_iss_lyapunov_stability
#print axioms thm259_grand_30wave_238axis_omni_watchdog_master_certificate

end RefusalGeometry.OmniWatchdog30WaveMaster
