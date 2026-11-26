/-
ArcOrder.Arcs -- order of the rings p at a position N.

Picture: every p is a ring turning one step per unit of N; at position N its marker sits at
`N % p`. The arc of p at N is `N / p` (how many full turns it has made). The statements below
hold for every positive p; the prime case is the one the PrimeAtlas visualisation draws.

  1. Inside one arc the markers are strictly ordered: for p < p' in arc k,
     `N % p = N % p' + k * (p' - p)`.
  2. The Bertrand band N/2 < p <= N is one arc (k = 1) and fully ordered: `N % p = N - p`,
     strictly decreasing. No band reaching N/2 or below has this property (`N / 2` and
     `N / 2 + 1` already break it).
  3. A window [N, N + L) holds at most one multiple of p when L <= p, and at least one when
     p <= L: a ring repeats inside a window only when it is shorter than the window.
  4. Every hit (n, p) with p | n is (k * p, p) for its arc k = n / p, and inside each arc the
     hits are strictly increasing in p: the hits of a window are a union of ordered sequences.
-/
import Mathlib

namespace ArcOrder

/-! ## 1. Order inside one arc -/

/-- Inside arc `k`, the marker of `p` exceeds the marker of `p'` by exactly `k * (p' - p)`. -/
theorem arc_marker_shift (N p p' k : ℕ) (hpp : p ≤ p')
    (hk : N / p = k) (hk' : N / p' = k) :
    N % p = N % p' + k * (p' - p) := by
  have h1 := Nat.mod_add_div N p
  have h2 := Nat.mod_add_div N p'
  rw [hk] at h1
  rw [hk'] at h2
  have h3 : p' * k = p * k + (p' - p) * k := by
    rw [← Nat.add_mul, Nat.add_sub_cancel' hpp]
  rw [Nat.mul_comm k (p' - p)]
  omega

/-- Inside a non-empty arc (`k ≥ 1`) the markers are strictly decreasing in `p`. -/
theorem arc_marker_strictAnti (N p p' k : ℕ) (hk0 : 0 < k) (hpp : p < p')
    (hk : N / p = k) (hk' : N / p' = k) :
    N % p' < N % p := by
  have h := arc_marker_shift N p p' k hpp.le hk hk'
  have : 0 < k * (p' - p) := Nat.mul_pos hk0 (Nat.sub_pos_of_lt hpp)
  omega

/-! ## 2. The Bertrand band -/

/-- In the Bertrand band `N < 2 p`, `p ≤ N` every ring has made exactly one turn. -/
theorem bertrand_arc_one (N p : ℕ) (h2 : N < 2 * p) (hle : p ≤ N) : N / p = 1 := by
  have hp : 0 < p := by omega
  have h1 : 1 ≤ N / p := (Nat.le_div_iff_mul_le hp).2 (by omega)
  have h2 : N / p < 2 := (Nat.div_lt_iff_lt_mul hp).2 (by omega)
  omega

/-- In the Bertrand band the marker is `N - p`. -/
theorem bertrand_marker (N p : ℕ) (h2 : N < 2 * p) (hle : p ≤ N) : N % p = N - p := by
  have h1 := Nat.mod_add_div N p
  rw [bertrand_arc_one N p h2 hle] at h1
  omega

/-- The Bertrand band is fully ordered: markers strictly decrease with `p`. -/
theorem bertrand_strictAnti (N : ℕ) :
    StrictAntiOn (fun p => N % p) {p | N < 2 * p ∧ p ≤ N} := by
  intro p hp p' hp' hlt
  simp only [Set.mem_ofPred_eq] at hp hp'
  show N % p' < N % p
  rw [bertrand_marker N p hp.1 hp.2, bertrand_marker N p' hp'.1 hp'.2]
  omega

/-- Order breaks at `N / 2`: for `N ≥ 4`, the marker at `N / 2` is below the marker at
`N / 2 + 1`, so no band starting at or below `N / 2` is fully ordered. -/
theorem bertrand_band_maximal (N : ℕ) (hN : 4 ≤ N) :
    N % (N / 2) < N % (N / 2 + 1) := by
  obtain ⟨h, rfl | rfl⟩ := Nat.even_or_odd' N
  · have hh : 2 ≤ h := by omega
    have e : 2 * h / 2 = h := by omega
    rw [e]
    have a : 2 * h % h = 0 := Nat.mul_mod_left 2 h
    have b : 2 * h % (h + 1) = h - 1 := by
      rw [show 2 * h = (h - 1) + (h + 1) * 1 by omega, Nat.add_mul_mod_self_left]
      exact Nat.mod_eq_of_lt (by omega)
    omega
  · have hh : 2 ≤ h := by omega
    have e : (2 * h + 1) / 2 = h := by omega
    rw [e]
    have a : (2 * h + 1) % h = 1 := by
      rw [show 2 * h + 1 = 1 + h * 2 by ring, Nat.add_mul_mod_self_left]
      exact Nat.mod_eq_of_lt (by omega)
    have b : (2 * h + 1) % (h + 1) = h := by
      rw [show 2 * h + 1 = h + (h + 1) * 1 by ring, Nat.add_mul_mod_self_left]
      exact Nat.mod_eq_of_lt (by omega)
    omega

/-! ## 3. Hits in a window -/

/-- A window no longer than `p` holds at most one multiple of `p`. -/
theorem hit_unique (N L p a b : ℕ) (hL : L ≤ p)
    (ha : N ≤ a ∧ a < N + L) (hb : N ≤ b ∧ b < N + L)
    (hpa : p ∣ a) (hpb : p ∣ b) : a = b := by
  obtain ⟨x, rfl⟩ := hpa
  obtain ⟨y, rfl⟩ := hpb
  rcases lt_trichotomy x y with hxy | hxy | hxy
  · have : p * (x + 1) ≤ p * y := Nat.mul_le_mul_left p hxy
    rw [Nat.mul_add, Nat.mul_one] at this
    omega
  · rw [hxy]
  · have : p * (y + 1) ≤ p * x := Nat.mul_le_mul_left p hxy
    rw [Nat.mul_add, Nat.mul_one] at this
    omega

/-- A window at least as long as `p` holds a multiple of `p`. -/
theorem hit_exists (N L p : ℕ) (hp : 0 < p) (hL : p ≤ L) :
    ∃ n, N ≤ n ∧ n < N + L ∧ p ∣ n := by
  refine ⟨p * ((N + p - 1) / p), ?_, ?_, dvd_mul_right p _⟩
  · have h := Nat.div_add_mod (N + p - 1) p
    have hm := Nat.mod_lt (N + p - 1) hp
    omega
  · have h := Nat.div_mul_le_self (N + p - 1) p
    rw [Nat.mul_comm]
    omega

/-! ## 4. Hits as a union of ordered sequences -/

/-- Every hit `p ∣ n` is `(k * p, p)` for its arc `k = n / p`. -/
theorem hit_in_arc (n p : ℕ) (h : p ∣ n) : n = (n / p) * p :=
  (Nat.div_mul_cancel h).symm

/-- Inside arc `k ≥ 1` the hits `k * p` are strictly increasing in `p`. -/
theorem arc_hits_strictMono (k : ℕ) (hk : 0 < k) : StrictMono (fun p : ℕ => k * p) :=
  fun a b h => by show k * a < k * b; nlinarith

end ArcOrder
