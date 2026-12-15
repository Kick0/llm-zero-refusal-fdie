/-
  HiggsOptimalNetworking.lean
  ===========================
  Zero-Dependency Lean 4 Core Formalization of Optimal Tensor Network Topology & Scheduling:
  1. Loopy network cycle penalty: E > V - 1 forces extra bond memory and contraction rank chi^(1+c).
  2. Inductive binary tensor trees (BinNet): netMergers t + 1 = netLeaves t, Moore depth bound
     netLeaves t <= 2^(netDepth t), and balanced binary TTN correlation diameter superiority
     2*h < 2^h - 1 for all h >= 3 (M >= 8).
  3. Exact Binary TTN Hilbert completeness: ttnRawExact h d = ttnGaugeExact h d + d^(2^h) (h >= 1).
  4. 2-site bulk density sum-of-squares phase law: 2*d*chi^2 + chi*|chi - d|^2 = d^2*chi + chi^3,
     chi = d resonance dominance (ttnNetworkRaw d H d + d^2 = mpsNetworkRaw d H d with identical
     gauge-fixed intrinsic DOF), and zippered contraction FLOP optimality.
-/

namespace HiggsOptimalNetworking

/-! ## 1. Loopy Cycle Penalty (Acyclic Tree Law) -/

private theorem pow_pos {b : Nat} (hb : 1 ≤ b) (k : Nat) : 1 ≤ b ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [Nat.pow_succ]
    have h1 : 1 * b ≤ (b ^ n) * b := Nat.mul_le_mul_right b ih
    omega

/-- Adding c = E - (V - 1) >= 1 cycles to a connected V-tensor network strictly inflates
    bond gauge storage and blows up loop-cut contraction rank from chi to chi^(1 + c). -/
theorem loopy_network_penalty (V E chi : Nat)
    (hV : 1 ≤ V) (hCycle : V - 1 < E) (hChi : 2 ≤ chi) :
    (V - 1) * (chi ^ 2) < E * (chi ^ 2) ∧
    chi < chi ^ (1 + (E - (V - 1))) := by
  have hChiSqPos : 0 < chi ^ 2 := by
    rw [Nat.pow_two]
    have h1 : 2 * 2 ≤ chi * chi := Nat.mul_le_mul hChi hChi
    omega
  have hMem : (V - 1) * (chi ^ 2) < E * (chi ^ 2) :=
    Nat.mul_lt_mul_of_pos_right hCycle hChiSqPos
  have hRank : chi < chi ^ (1 + (E - (V - 1))) := by
    cases hDiff : E - (V - 1) with
    | zero => omega
    | succ c' =>
      have hExp : 1 + (c' + 1) = c' + 2 := by omega
      rw [hExp, Nat.pow_succ, Nat.pow_succ]
      have hBasePos : 1 ≤ chi ^ c' := pow_pos (by omega) c'
      have h1 : chi ≤ (chi ^ c') * chi := by
        have h1' : 1 * chi ≤ (chi ^ c') * chi := Nat.mul_le_mul_right chi hBasePos
        omega
      have h2 : chi * 2 ≤ ((chi ^ c') * chi) * chi := Nat.mul_le_mul h1 hChi
      omega
  have _ := hV
  exact ⟨hMem, hRank⟩

/-! ## 2. Inductive Binary Merger Trees & Logarithmic Correlation Diameter -/

/-- Binary coarse-graining tree topology. -/
inductive BinNet where
  | leaf : BinNet
  | node : BinNet → BinNet → BinNet
  deriving Repr, DecidableEq

def natMax (a b : Nat) : Nat :=
  if a ≤ b then b else a

theorem natMax_ge_left (a b : Nat) : a ≤ natMax a b := by
  unfold natMax
  split <;> omega

theorem natMax_ge_right (a b : Nat) : b ≤ natMax a b := by
  unfold natMax
  split <;> omega

/-- Number of internal 3-leg coarse-graining merger tensors. -/
def netMergers : BinNet → Nat
  | .leaf => 0
  | .node l r => 1 + netMergers l + netMergers r

/-- Number of physical UV leaf sites M. -/
def netLeaves : BinNet → Nat
  | .leaf => 1
  | .node l r => netLeaves l + netLeaves r

/-- Hierarchical RG depth of the binary tree. -/
def netDepth : BinNet → Nat
  | .leaf => 0
  | .node l r => 1 + natMax (netDepth l) (netDepth r)

/-- Universal binary merger conservation law: every M-leaf binary tree has exactly M - 1 mergers. -/
theorem binnet_mergers_plus_one_eq_leaves (t : BinNet) :
    netMergers t + 1 = netLeaves t := by
  induction t with
  | leaf => rfl
  | node l r ihl ihr =>
    simp only [netMergers, netLeaves]
    omega

private theorem pow2_mono {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step k _ ih =>
    rw [Nat.pow_succ]
    omega

/-- Moore binary fanout bound: a depth-D binary tree spans at most 2^D leaves. -/
theorem binnet_moore_bound (t : BinNet) :
    netLeaves t ≤ 2 ^ (netDepth t) := by
  induction t with
  | leaf => simp [netLeaves, netDepth]
  | node l r ihl ihr =>
    simp only [netLeaves, netDepth]
    have hl : 2 ^ (netDepth l) ≤ 2 ^ (natMax (netDepth l) (netDepth r)) :=
      pow2_mono (natMax_ge_left _ _)
    have hr : 2 ^ (netDepth r) ≤ 2 ^ (natMax (netDepth l) (netDepth r)) :=
      pow2_mono (natMax_ge_right _ _)
    have hExp : 1 + natMax (netDepth l) (netDepth r) = (natMax (netDepth l) (netDepth r)) + 1 := by
      omega
    rw [hExp, Nat.pow_succ]
    omega

/-- Balanced Binary TTN logarithmic diameter superiority over 1D MPS chains:
    for all h >= 3 (M = 2^h >= 8 sites), max tree geodesic 2*h is strictly shorter than M - 1. -/
theorem ttn_diameter_lt_mps (h : Nat) (hh : 3 ≤ h) :
    2 * h < 2 ^ h - 1 := by
  induction h with
  | zero => omega
  | succ k ih =>
    by_cases hk : k = 2
    · subst hk
      decide
    · have hk3 : 3 ≤ k := by omega
      have hPrev := ih hk3
      have hPowGe8 : 8 ≤ 2 ^ k := pow2_mono hk3
      rw [Nat.pow_succ]
      omega

/-! ## 3. Exact Binary TTN Hilbert Space Completeness -/

/-- Sum f(0) + ... + f(n - 1). -/
def sumRange (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumRange k f + f k

/-- Exact internal gauge parameters across levels l = 0 .. h - 2 of a depth-h Binary TTN:
    level l has 2^(h - 1 - l) upward bonds of exact bipartite rank d^(2^(l + 1)). -/
def ttnGaugeExact (h d : Nat) : Nat :=
  sumRange (h - 1) (fun l => (2 ^ (h - 1 - l)) * ((d ^ (2 ^ (l + 1))) ^ 2))

/-- Exact raw parameters of a depth-h Binary TTN:
    each non-root merger at level l has (d^(2^l)) * (d^(2^l)) * (d^(2^(l+1))) entries, plus
    the top root tensor contracting two legs of rank d^(2^(h - 1)). -/
def ttnRawExact (h d : Nat) : Nat :=
  sumRange (h - 1) (fun l =>
    (2 ^ (h - 1 - l)) * ((d ^ (2 ^ l)) * (d ^ (2 ^ l)) * (d ^ (2 ^ (l + 1))))) +
  (d ^ (2 ^ (h - 1))) * (d ^ (2 ^ (h - 1)))

private theorem pow_double_sq (d k : Nat) :
    (d ^ k) * (d ^ k) = d ^ (k * 2) := by
  rw [← Nat.pow_add]
  have h2 : k + k = k * 2 := by omega
  rw [h2]

/-- Exact Binary TTN Hilbert completeness: gauge-quotiented exact TTN parameters equal d^(2^h). -/
theorem ttn_exact_hilbert_completeness (h d : Nat) (hh : 1 ≤ h) :
    ttnRawExact h d = ttnGaugeExact h d + d ^ (2 ^ h) := by
  unfold ttnRawExact ttnGaugeExact
  have hLevels :
      sumRange (h - 1) (fun l =>
        (2 ^ (h - 1 - l)) * ((d ^ (2 ^ l)) * (d ^ (2 ^ l)) * (d ^ (2 ^ (l + 1))))) =
      sumRange (h - 1) (fun l =>
        (2 ^ (h - 1 - l)) * ((d ^ (2 ^ (l + 1))) ^ 2)) := by
    have hCongr : ∀ n, n ≤ h - 1 →
        sumRange n (fun l =>
          (2 ^ (h - 1 - l)) * ((d ^ (2 ^ l)) * (d ^ (2 ^ l)) * (d ^ (2 ^ (l + 1))))) =
        sumRange n (fun l =>
          (2 ^ (h - 1 - l)) * ((d ^ (2 ^ (l + 1))) ^ 2)) := by
      intro n _
      induction n with
      | zero => rfl
      | succ m ihm =>
        simp only [sumRange]
        rw [ihm (by omega)]
        have hRl : (d ^ (2 ^ m)) * (d ^ (2 ^ m)) = d ^ (2 ^ (m + 1)) := by
          rw [pow_double_sq, ← Nat.pow_succ]
        rw [hRl, ← Nat.pow_two]
    exact hCongr (h - 1) (Nat.le_refl _)
  rw [hLevels]
  have hRoot : (d ^ (2 ^ (h - 1))) * (d ^ (2 ^ (h - 1))) = d ^ (2 ^ h) := by
    rw [pow_double_sq, ← Nat.pow_succ]
    have hSub : (h - 1).succ = h := by omega
    rw [hSub]
  rw [hRoot]

/-! ## 4. Bulk Phase Law, chi = d Resonance Dominance & Zippered FLOP Optimality -/

def absDiff (a b : Nat) : Nat :=
  if a ≥ b then a - b else b - a

private theorem cubic_split_pos (d k : Nat) :
    2 * d * ((d + k) ^ 2) + (d + k) * (k ^ 2) = (d ^ 2) * (d + k) + ((d + k) ^ 3) := by
  have hp2 : (d + k) ^ 2 = d * d + d * k + k * d + k * k := by
    rw [Nat.pow_two, Nat.add_mul, Nat.mul_add, Nat.mul_add, ← Nat.add_assoc]
  have hp3 : (d + k) ^ 3 = ((d + k) ^ 2) * (d + k) := Nat.pow_succ (d + k) 2
  rw [hp3, hp2, Nat.pow_two d, Nat.pow_two k]
  have hkd : k * d = d * k := Nat.mul_comm k d
  rw [hkd]
  -- Expand exclusively with left/right distributivity and associativity, keeping variable order (d, k)
  have h1 : 2 * d = d + d := by omega
  rw [h1]
  simp only [Nat.add_mul, Nat.mul_add, ← Nat.mul_assoc]
  have hkd2 : d * k * d = d * d * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hkkd : k * k * d = d * k * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hkdd : k * d * d = d * d * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hkdk : k * d * k = d * k * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  simp only [hkd2, hkkd, hkdd, hkdk]
  omega

private theorem cubic_split_neg (chi k : Nat) :
    2 * (chi + k) * (chi ^ 2) + chi * (k ^ 2) = ((chi + k) ^ 2) * chi + (chi ^ 3) := by
  have hp2 : (chi + k) ^ 2 = chi * chi + chi * k + k * chi + k * k := by
    rw [Nat.pow_two, Nat.add_mul, Nat.mul_add, Nat.mul_add, ← Nat.add_assoc]
  have hp3 : chi ^ 3 = (chi * chi) * chi := by
    rw [Nat.pow_succ, Nat.pow_two]
  rw [hp2, hp3, Nat.pow_two chi, Nat.pow_two k]
  have h1 : 2 * (chi + k) = chi + k + chi + k := by omega
  rw [h1]
  simp only [Nat.add_mul, Nat.mul_add, ← Nat.mul_assoc]
  have hkc : k * chi * chi = chi * chi * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hckc : chi * k * chi = chi * chi * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hkkc : k * k * chi = chi * k * k := by simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  simp only [hkc, hckc, hkkc]
  omega

/-- Exact 2-site bulk parameter phase law: the gap between 1D MPS bulk density (2*d*chi^2)
    and Binary TTN 2-site density (d^2*chi + chi^3) is the nonnegative square chi * |chi - d|^2. -/
theorem bulk_density_phase_law (d chi : Nat) :
    2 * d * (chi ^ 2) + chi * ((absDiff chi d) ^ 2) = (d ^ 2) * chi + (chi ^ 3) := by
  unfold absDiff
  by_cases h : chi ≥ d
  · rw [if_pos h]
    have hk : ∃ k, chi = d + k := ⟨chi - d, by omega⟩
    rcases hk with ⟨k, rfl⟩
    have hSub : (d + k) - d = k := by omega
    rw [hSub]
    exact cubic_split_pos d k
  · rw [if_neg h]
    have hk : ∃ k, d = chi + k := ⟨d - chi, by omega⟩
    rcases hk with ⟨k, rfl⟩
    have hSub : (chi + k) - chi = k := by omega
    rw [hSub]
    exact cubic_split_neg chi k

/-- Raw parameters of a bond-capped Binary TTN on M = 2^H sites (H >= 2):
    2^(H-1) leaf mergers [d,d,chi], (2^(H-1) - 2) internal mergers [chi,chi,chi], 1 root [chi,chi]. -/
def ttnNetworkRaw (d H chi : Nat) : Nat :=
  (2 ^ (H - 1)) * (d ^ 2) * chi + ((2 ^ (H - 1)) - 2) * (chi ^ 3) + (chi ^ 2)

/-- Internal bond gauge parameters of a bond-capped Binary TTN on M = 2^H sites (2^H - 2 bonds). -/
def ttnNetworkGauge (H chi : Nat) : Nat :=
  ((2 ^ H) - 2) * (chi ^ 2)

/-- Raw parameters of a bond-capped 1D MPS on M = 2^H sites (H >= 2):
    2 boundary tensors [1,d,chi] and (2^H - 2) bulk tensors [chi,d,chi]. -/
def mpsNetworkRaw (d H chi : Nat) : Nat :=
  2 * d * chi + ((2 ^ H) - 2) * d * (chi ^ 2)

/-- Internal bond gauge parameters of a bond-capped 1D MPS on M = 2^H sites (2^H - 1 bonds). -/
def mpsNetworkGauge (H chi : Nat) : Nat :=
  ((2 ^ H) - 1) * (chi ^ 2)

/-- At chi = d resonance (H >= 2), Binary TTN saves exactly d^2 raw parameters over 1D MPS
    while preserving 100% identical gauge-quotiented intrinsic degrees of freedom! -/
theorem resonance_ttn_dominates_mps (d H : Nat) (hH : 2 ≤ H) :
    ttnNetworkRaw d H d + d ^ 2 = mpsNetworkRaw d H d ∧
    ttnNetworkRaw d H d - ttnNetworkGauge H d =
      mpsNetworkRaw d H d - mpsNetworkGauge H d := by
  have h1 : 1 ≤ H - 1 := by omega
  have hHalfGe2 : 2 ≤ 2 ^ (H - 1) := pow2_mono h1
  have h2H : 2 ^ H = 2 * (2 ^ (H - 1)) := by
    cases H with
    | zero => omega
    | succ h' =>
      have hSub : h' + 1 - 1 = h' := by omega
      rw [hSub, Nat.pow_succ, Nat.mul_comm]
  have hRawEq : ttnNetworkRaw d H d + d ^ 2 = mpsNetworkRaw d H d := by
    unfold ttnNetworkRaw mpsNetworkRaw
    rw [h2H]
    let K := 2 ^ (H - 1)
    have hK : 2 ≤ K := hHalfGe2
    have hCube : d ^ 3 = (d ^ 2) * d := Nat.pow_succ d 2
    have hDCube : d * (d ^ 2) = (d ^ 2) * d := Nat.mul_comm _ _
    have hDd : d * d = d ^ 2 := (Nat.pow_two d).symm
    have hT1 : K * (d ^ 2) * d + (K - 2) * (d ^ 3) = (2 * K - 2) * ((d ^ 2) * d) := by
      rw [hCube, Nat.mul_assoc K (d ^ 2) d, ← Nat.add_mul]
      have hCoeff : K + (K - 2) = 2 * K - 2 := by omega
      rw [hCoeff]
    have hM1 : (2 * K - 2) * d * (d ^ 2) = (2 * K - 2) * ((d ^ 2) * d) := by
      rw [Nat.mul_assoc, hDCube]
    have hM0 : 2 * d * d = 2 * (d ^ 2) := by
      rw [Nat.mul_assoc, hDd]
    change K * (d ^ 2) * d + (K - 2) * (d ^ 3) + (d ^ 2) + (d ^ 2) =
        2 * d * d + (2 * K - 2) * d * (d ^ 2)
    rw [hT1, hM1, hM0]
    omega
  refine ⟨hRawEq, ?_⟩
  rw [← hRawEq]
  unfold mpsNetworkGauge ttnNetworkGauge
  have h2HGe4 : 4 ≤ 2 ^ H := by omega
  have hGaugeSplit : ((2 ^ H) - 1) * (d ^ 2) = ((2 ^ H) - 2) * (d ^ 2) + (d ^ 2) := by
    have hCoeff : (2 ^ H) - 1 = ((2 ^ H) - 2) + 1 := by omega
    rw [hCoeff, Nat.add_mul, Nat.one_mul]
  rw [hGaugeSplit]
  omega

/-- Zippered pairwise contraction scheduling strictly beats naive simultaneous multi-tensor merges:
    2*d*chi^3 < (d + 1)*chi^4 (MPS-MPO expectation zipper) and 3*chi^4 < chi^6 (MERA step). -/
theorem zippered_contraction_flop_optimality (d chi : Nat)
    (hd : 2 ≤ d) (hChi : 2 ≤ chi) :
    2 * d * (chi ^ 3) < (d + 1) * (chi ^ 4) ∧
    3 * (chi ^ 4) < chi ^ 6 := by
  have hChi3Pos : 0 < chi ^ 3 := by
    have h1 : 1 ≤ chi ^ 3 := pow_pos (by omega) 3
    omega
  have hChi4Pos : 0 < chi ^ 4 := by
    have h1 : 1 ≤ chi ^ 4 := pow_pos (by omega) 4
    omega
  constructor
  · have hCoeff : 2 * d < (d + 1) * chi := by
      have h1 : (d + 1) * 2 ≤ (d + 1) * chi := Nat.mul_le_mul_left (d + 1) hChi
      omega
    have hMul : (2 * d) * (chi ^ 3) < ((d + 1) * chi) * (chi ^ 3) :=
      Nat.mul_lt_mul_of_pos_right hCoeff hChi3Pos
    have hPow4 : ((d + 1) * chi) * (chi ^ 3) = (d + 1) * (chi ^ 4) := by
      rw [Nat.mul_assoc, Nat.mul_comm chi (chi ^ 3), ← Nat.pow_succ]
    rw [hPow4] at hMul
    have _ := hd
    exact hMul
  · have hSq : 3 < chi ^ 2 := by
      rw [Nat.pow_two]
      have h4 : 2 * 2 ≤ chi * chi := Nat.mul_le_mul hChi hChi
      omega
    have hMul : 3 * (chi ^ 4) < (chi ^ 2) * (chi ^ 4) :=
      Nat.mul_lt_mul_of_pos_right hSq hChi4Pos
    rw [← Nat.pow_add] at hMul
    exact hMul

end HiggsOptimalNetworking
