/-
  Machine-checked Lean 4 proofs of Sinter's Ranked Recall Compaction & ToolCallGuard invariants.
  Zero `sorry`s. Corresponds directly to `src/compact.rs`, `src/schema_guard.rs`,
  and the browser WASM worker in `site/wasm/src/lib.rs`.
-/

namespace SinterCompaction

/-- Message roles in an OpenAI / Anthropic coding-agent conversation. -/
inductive Role where
  | system
  | user
  | assistant
  | tool
  deriving DecidableEq, Repr

/-- A single turn in a conversation. -/
structure Message where
  role : Role
  content : String
  deriving DecidableEq, Repr

/-- Result of Sinter's Ranked Recall Compaction. -/
structure CompactedPrompt where
  pinnedConstraints : List String
  recalled : List Message
  recent : List Message
  deriving DecidableEq, Repr

/-- Compaction always embeds every extracted constraint verbatim in `pinnedConstraints`. -/
def compactWithPins
    (constraints : List String)
    (recalled : List Message)
    (recent : List Message) : CompactedPrompt :=
  { pinnedConstraints := constraints, recalled := recalled, recent := recent }

/-- Theorem 1: Every extracted negative/invariant constraint survives compaction verbatim,
    regardless of which older messages are folded or recalled. -/
theorem pinned_constraints_survive_compaction
    (constraints : List String)
    (recalled recent : List Message)
    (c : String)
    (hc : c ∈ constraints) :
    c ∈ (compactWithPins constraints recalled recent).pinnedConstraints := by
  simpa [compactWithPins] using hc

/-- Safe split-index adjustment matching `choose_safe_split_index` in `src/compact.rs`:
    walks backward from `rawSplit` while the message at `idx` has role `Role.tool`,
    guaranteeing the recent tail never starts with an orphaned tool result. -/
def safeSplitIndex (msgs : List Message) : Nat → Nat
  | 0 => 0
  | n + 1 =>
    match msgs[n + 1]? with
    | some m =>
      if m.role == Role.tool then safeSplitIndex msgs n else n + 1
    | none => n + 1

/-- Theorem 2a: `safeSplitIndex` never increases past `rawSplit`. -/
theorem safeSplitIndex_le (msgs : List Message) (rawSplit : Nat) :
    safeSplitIndex msgs rawSplit ≤ rawSplit := by
  induction rawSplit with
  | zero => simp [safeSplitIndex]
  | succ n ih =>
    simp only [safeSplitIndex]
    cases h : msgs[n + 1]? with
    | none => exact Nat.le_refl _
    | some m =>
      by_cases ht : m.role == Role.tool
      · simp [ht]
        exact Nat.le_trans ih (Nat.le_succ n)
      · simp [ht]

/-- Theorem 2b: If the split lands strictly after index 0 and within `msgs`,
    the first kept recent message is NEVER an orphaned `Role.tool` message. -/
theorem safeSplitIndex_never_starts_on_tool
    (msgs : List Message)
    (rawSplit : Nat)
    (hpos : safeSplitIndex msgs rawSplit > 0)
    (m : Message)
    (hm : msgs[safeSplitIndex msgs rawSplit]? = some m) :
    m.role ≠ Role.tool := by
  induction rawSplit with
  | zero =>
    simp [safeSplitIndex] at hpos
  | succ n ih =>
    simp only [safeSplitIndex] at hpos hm
    cases h : msgs[n + 1]? with
    | none =>
      simp [h] at hm
    | some m' =>
      by_cases ht : m'.role == Role.tool
      · simp [h, ht] at hpos hm
        exact ih hpos hm
      · simp [h, ht] at hm
        subst hm
        intro hEq
        apply ht
        simp [hEq]

/-- Tool mutability classification matching `ToolCallGuard` in `src/schema_guard.rs`. -/
inductive ToolKind where
  | readOnly
  | mutating
  deriving DecidableEq, Repr

/-- Guard verdict emitted before executing or finishing a tool call. -/
inductive GuardDecision where
  | allowed
  | blocked (matchedTarget : String)
  deriving DecidableEq, Repr

/-- Returns the first denied target matching `argTarget` under exact/substring policy. -/
def firstDeniedMatch (deniedTargets : List String) (matchFn : String → Bool) : Option String :=
  deniedTargets.find? matchFn

/-- `ToolCallGuard` evaluation rule:
    - Read-only tools are always allowed (inspection stays possible).
    - Mutating tools are blocked whenever any denied target matches the tool's argument. -/
def evaluateToolGuard
    (kind : ToolKind)
    (deniedTargets : List String)
    (matchFn : String → Bool) : GuardDecision :=
  match kind with
  | ToolKind.readOnly => GuardDecision.allowed
  | ToolKind.mutating =>
    match firstDeniedMatch deniedTargets matchFn with
    | some target => GuardDecision.blocked target
    | none => GuardDecision.allowed

/-- Theorem 3a: Read-only tools are never blocked by `ToolCallGuard`. -/
theorem readonly_tool_always_allowed
    (deniedTargets : List String)
    (matchFn : String → Bool) :
    evaluateToolGuard ToolKind.readOnly deniedTargets matchFn = GuardDecision.allowed := by
  rfl

/-- Theorem 3b (Soundness): If any target `t ∈ deniedTargets` matches a mutating tool call's
    arguments, `evaluateToolGuard` ALWAYS returns `GuardDecision.blocked` (never `allowed`). -/
theorem mutating_tool_guard_sound
    (deniedTargets : List String)
    (matchFn : String → Bool)
    (t : String)
    (ht : t ∈ deniedTargets)
    (hmatch : matchFn t = true) :
    ∃ blockedTarget,
      evaluateToolGuard ToolKind.mutating deniedTargets matchFn =
        GuardDecision.blocked blockedTarget ∧
      matchFn blockedTarget = true := by
  have hex : ∃ x ∈ deniedTargets, matchFn x = true := ⟨t, ht, hmatch⟩
  have hsome : (deniedTargets.find? matchFn).isSome := List.find?_isSome.mpr hex
  cases hfind : deniedTargets.find? matchFn with
  | none =>
    simp [hfind] at hsome
  | some target =>
    refine ⟨target, ?_, ?_⟩
    · simp [evaluateToolGuard, firstDeniedMatch, hfind]
    · exact List.find?_some hfind

end SinterCompaction
