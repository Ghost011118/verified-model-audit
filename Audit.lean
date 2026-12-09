import Lean

namespace FiniteAudit

structure Row where
  incumbent : Bool
  candidate : Bool
  reviewed : Option Bool

def loss (prediction truth : Bool) : Int :=
  if prediction = truth then 0 else 1

def delta (row : Row) (truth : Bool) : Int :=
  loss row.candidate truth - loss row.incumbent truth

def unresolved (row : Row) : Int :=
  if row.reviewed.isNone && (row.incumbent != row.candidate) then 1 else 0

def center (row : Row) : Int :=
  match row.reviewed with
  | none => 0
  | some truth => delta row truth

def rowLower (row : Row) : Int := center row - unresolved row
def rowUpper (row : Row) : Int := center row + unresolved row

def Valid (row : Row) (truth : Bool) : Prop :=
  row.reviewed = none ∨ row.reviewed = some truth

def choose (row : Row) (maximize : Bool) : Bool :=
  row.reviewed.getD (if maximize then row.incumbent else row.candidate)

theorem point_bounds {row : Row} {truth : Bool} (h : Valid row truth) :
    rowLower row ≤ delta row truth ∧ delta row truth ≤ rowUpper row := by
  cases row with
  | mk incumbent candidate reviewed =>
    cases incumbent <;> cases candidate <;> cases reviewed <;> cases truth <;>
      simp_all [Valid, rowLower, rowUpper, center, unresolved, delta, loss]

theorem point_attains (row : Row) (maximize : Bool) :
    Valid row (choose row maximize) ∧
      delta row (choose row maximize) = (if maximize then rowUpper row else rowLower row) := by
  cases row with
  | mk incumbent candidate reviewed =>
    cases incumbent <;> cases candidate <;> cases reviewed <;> cases maximize <;>
      simp [Valid, choose, rowLower, rowUpper, center, unresolved, delta, loss]

inductive Fits : List Row → List Bool → Prop where
  | nil : Fits [] []
  | cons {row : Row} {rows : List Row} {truth : Bool} {truths : List Bool}
      (head : Valid row truth) (tail : Fits rows truths) :
      Fits (row :: rows) (truth :: truths)

def total : List Row → List Bool → Int
  | row :: rows, truth :: truths => delta row truth + total rows truths
  | _, _ => 0

def lower (rows : List Row) : Int := (rows.map rowLower).sum
def upper (rows : List Row) : Int := (rows.map rowUpper).sum
def residual (rows : List Row) : Int := (rows.map unresolved).sum

theorem interval_sound {rows : List Row} {truths : List Bool} (h : Fits rows truths) :
    lower rows ≤ total rows truths ∧ total rows truths ≤ upper rows := by
  induction h with
  | nil => simp [lower, upper, total]
  | @cons row rows truth truths head _ ih =>
    obtain ⟨hl, hu⟩ := point_bounds head
    obtain ⟨tl, tu⟩ := ih
    change rowLower row + lower rows ≤ delta row truth + total rows truths ∧
      delta row truth + total rows truths ≤ rowUpper row + upper rows
    exact ⟨Int.add_le_add hl tl, Int.add_le_add hu tu⟩

theorem interval_attained (rows : List Row) (maximize : Bool) :
    ∃ truths, Fits rows truths ∧ total rows truths = (if maximize then upper rows else lower rows) := by
  induction rows with
  | nil => exact ⟨[], Fits.nil, by cases maximize <;> rfl⟩
  | cons row rows ih =>
    obtain ⟨truths, ht, he⟩ := ih
    obtain ⟨hRow, hValue⟩ := point_attains row maximize
    refine ⟨choose row maximize :: truths, Fits.cons hRow ht, ?_⟩
    change delta row (choose row maximize) + total rows truths = _
    rw [hValue, he]
    cases maximize <;> rfl

theorem width_exact (rows : List Row) :
    upper rows - lower rows = 2 * residual rows := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    change rowUpper row + upper rows - (rowLower row + lower rows) =
      2 * (unresolved row + residual rows)
    unfold rowUpper rowLower
    omega

theorem width_iff_cover {rows : List Row} (initial cap audited : Int)
    (h : residual rows = initial - audited) :
    upper rows - lower rows ≤ 2 * cap ↔ initial - cap ≤ audited := by
  rw [width_exact, h]
  omega

structure Bucket where
  price : Int
  capacity : Int
  used : Int

def penalty (scale : Int) (b : Bucket) : Int :=
  max 0 (b.price - scale)

def usedTotal (buckets : List Bucket) : Int := (buckets.map Bucket.used).sum
def charge (buckets : List Bucket) : Int :=
  (buckets.map (fun b => b.price * b.used)).sum
def penalties (scale : Int) (buckets : List Bucket) : Int :=
  (buckets.map (fun b => penalty scale b * b.capacity)).sum

theorem bucket_bound (scale : Int) (b : Bucket)
    (zero : 0 ≤ b.used) (cap : b.used ≤ b.capacity) :
    b.price * b.used ≤ scale * b.used + penalty scale b * b.capacity := by
  have nonneg : 0 ≤ penalty scale b := by
    unfold penalty
    omega
  have priceBound : b.price ≤ scale + penalty scale b := by
    unfold penalty
    omega
  have h₁ := Int.mul_le_mul_of_nonneg_right priceBound zero
  have h₂ := Int.mul_le_mul_of_nonneg_left cap nonneg
  rw [Int.add_mul] at h₁
  omega

theorem charge_bound (scale : Int) (buckets : List Bucket)
    (valid : ∀ b ∈ buckets, 0 ≤ b.used ∧ b.used ≤ b.capacity) :
    charge buckets ≤ scale * usedTotal buckets + penalties scale buckets := by
  induction buckets with
  | nil => simp [charge, usedTotal, penalties]
  | cons first rest ih =>
    obtain ⟨hz, hc⟩ := valid first (by simp)
    have head := bucket_bound scale first hz hc
    have tail := ih (by
      intro b mem
      exact valid b (List.mem_cons_of_mem first mem))
    change first.price * first.used + charge rest ≤
      scale * (first.used + usedTotal rest) +
        (penalty scale first * first.capacity + penalties scale rest)
    rw [Int.mul_add]
    omega

-- The coverage inequalities with nonnegative multipliers give demand ≤ charge.
theorem budget_lower_bound (scale demand : Int) (buckets : List Bucket)
    (valid : ∀ b ∈ buckets, 0 ≤ b.used ∧ b.used ≤ b.capacity)
    (covered : demand ≤ charge buckets) :
    demand - penalties scale buckets ≤ scale * usedTotal buckets := by
  have bound := charge_bound scale buckets valid
  omega

#print axioms interval_sound
#print axioms interval_attained
#print axioms width_iff_cover
#print axioms budget_lower_bound

end FiniteAudit
