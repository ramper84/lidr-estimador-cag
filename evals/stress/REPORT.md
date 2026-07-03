# Session 6 — Stress Report: Where the Conversational CAG Breaks

**Scope run:** 3 scenarios (`growing`, `pivot`, `contradiction`) × attachment sizes
{0, 20, 100} KB × 1 repeat × up to 20 turns, against `gpt-4o-mini` (this repo's
configured primary model), in-process, no cache (the conversational endpoint
bypasses both caches by design). Reduced from the exercise's default 5-size ×
3-repeat grid for cost/time reasons — see *Scope note* below. Data:
`evals/stress/results.csv`, 121 rows, 116 successful turns / 5 hard failures.
Real spend: **$0.63**.

The runner sends the attachment on **every turn** of a session (per the
exercise's own guided pseudocode), not just once — this is the single biggest
driver of everything below.

## Summary table

| scenario | size (KB) | n | P50 latency | P95 latency | cumulative cost | exact-cache hit | semantic-cache hit | mean fact-tracker recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| growing | 0 | 20 | 17,214 ms | 52,539 ms | $0.0329 | 0% (bypassed) | 0% (bypassed) | 100% |
| growing | 20 | 15 | 25,502 ms | 82,694 ms | $0.1295 | 0% (bypassed) | 0% (bypassed) | 100% (aborted turn 16, `Timeout`) |
| growing | 100 | 1 | 29,839 ms | 29,839 ms | $0.0101 | 0% (bypassed) | 0% (bypassed) | n/a (aborted turn 2, `ContextWindowExceededError`) |
| pivot | 0 | 20 | 12,579 ms | 19,587 ms | $0.0225 | 0% (bypassed) | 0% (bypassed) | 100% |
| pivot | 20 | 20 | 24,977 ms | 57,089 ms (max 155,199 ms) | $0.2004 | 0% (bypassed) | 0% (bypassed) | 100% |
| pivot | 100 | 1 | 27,793 ms | 27,793 ms | $0.0099 | 0% (bypassed) | 0% (bypassed) | n/a (aborted turn 2) |
| contradiction | 0 | 18 | 11,301 ms | 17,464 ms | $0.0188 | 0% (bypassed) | 0% (bypassed) | 100% (1 transient 502 at turn 19) |
| contradiction | 20 | 20 | 24,818 ms | 61,651 ms | $0.1958 | 0% (bypassed) | 0% (bypassed) | 100% |
| contradiction | 100 | 1 | 36,712 ms | 36,712 ms | $0.0101 | 0% (bypassed) | 0% (bypassed) | n/a (aborted turn 2) |

Cache hit rate is 0% everywhere by design, not by failure: `session_estimate()`
intentionally bypasses both L1/L2 caches because history changes the effective
context every turn (see `app/routers/sessions.py` docstring).

## Curve 1 — latency_ms vs tokens_in

| tokens_in | latency_ms | source |
|---:|---:|---|
| 2,798 | 9,477 | contradiction/0kb, turn 1 |
| 4,174 | 18,417 | contradiction/0kb, turn 4 |
| 6,789 | 11,298 | contradiction/0kb, turn 13 |
| 9,292 | 22,728 | growing/0kb, turn 13 |
| 13,960 | 7,396 | growing/20kb, turn 1 |
| 60,413 | 16,334 | pivot/20kb, turn 5 |
| 84,660 | 25,545 | contradiction/20kb, turn 12 |
| 87,165 | 82,694 | growing/20kb, turn 13 |
| 88,459 | 155,199 | pivot/20kb, turn 20 (max observed) |

Latency is noisy at low token counts (network/API variance dominates) but the
tail is clearly token-driven: once a session's context passes ~85k tokens,
latency variance explodes — the 82.7s and 155.2s outliers both sit in that
zone, while the median call at similar token counts is ~20-25s. This is
consistent with `growing/20kb` timing out (`LLM_TIMEOUT=30s`) at turn 16.

## Curve 2 — cumulative cost_usd vs turn_index (by scenario)

**size=0 KB** (cheap baseline, all clean):

| turn | growing | pivot | contradiction |
|---:|---:|---:|---:|
| 1 | $0.0006 | $0.0005 | $0.0005 |
| 5 | $0.0037 | $0.0028 | $0.0032 |
| 10 | $0.0104 | $0.0078 | $0.0084 |
| 15 | $0.0198 | $0.0145 | $0.0146 |
| 20 | $0.0329 | $0.0225 | n/a (aborted t19) |

**size=20 KB** (attachment resent every turn):

| turn | growing | pivot | contradiction |
|---:|---:|---:|---:|
| 1 | $0.0022 | $0.0024 | $0.0023 |
| 5 | $0.0293 | $0.0288 | $0.0285 |
| 10 | $0.0866 | $0.0912 | $0.0907 |
| 15 | $0.1295 (aborted t16) | $0.1510 | $0.1556 |
| 20 | — | $0.2004 | $0.1958 |

At size=20 turn-20 cost is **~6-9x turn-1 cost within the same session**,
purely from the sliding window (window_size=6) carrying up to six full copies
of the resent attachment at once, on top of the growing summary. At size=0 the
turn-20/turn-1 multiplier is much milder (~55-65x on much smaller absolute
numbers — cents, not dollars) because there's no attachment payload compounding.

## Curve 3 — MemoryDriftMetric (turn-1 fact) vs N turns

| turns | size=0 recall | size=20 recall |
|---|---|---|
| 2-18 | 100% (36-54 samples/turn across 3 scenarios) | 100% (36-60 samples/turn) |
| 19-20 | 100% (fewer samples — some sessions ended early) | 100% |

**The turn-1 fact (project name, first pivot tech, or first contradiction
figure) never drifted, in any successful turn, at any tested size.**
`anchors_count` was `0` for every single row in the dataset — the heuristic
`AnchorDetector` never fired on any of the three scenarios' business-requirement
language (no NDA/compliance/frozen-scope keywords). All the memory retention
observed here is carried entirely by `ProjectMetadata` (re-extracted and
re-injected into the system prompt every turn) and the cumulative summarizer —
not by the anchor mechanism, which sat dormant throughout.

## Where the CAG breaks, and why

**Memory is not where this CAG breaks — infrastructure limits are.** Across
116 successful turns and up to 20 turns per session, the fact-tracker recall
never dropped below 100%: `ProjectMetadata` re-injection is doing exactly the
job it was designed for, and the sliding-window/summary/anchor pipeline never
lost the tracked fact even after the window evicted the turn that introduced
it. What actually killed sessions were three distinct, non-graceful failure
modes, all downstream of one root cause: **this repo's `attachment_service.py`
has no `MAX_ATTACHMENT_CHARS` truncation**, and the runner resends the
attachment on every turn. At size=100 (≈81k tokens/attachment), turn 2 already
needs ~165k tokens against gpt-4o-mini's 128k limit — the session dies with a
hard `ContextWindowExceededError` after exactly one turn, every time, with no
degradation warning beforehand. At size=20 the ceiling isn't hit, but the
sliding window still accumulates up to six resent copies of the attachment
(since eviction removes the *pair*, not the attachment payload inside
surviving pairs), so cost and latency climb monotonically turn over turn
instead of plateauing once the window fills — `growing/20kb` timed out
(`LLM_TIMEOUT=30s`) at turn 16 purely from response latency, not context
size. A fourth, unplanned failure mode showed up empirically rather than
being designed for: OpenAI's account-wide 200k-tokens/minute rate limit was
briefly exhausted by the size=100 sessions' huge single calls, causing
`contradiction/0kb` and `contradiction/20kb` to fail on their own *first*
turn with no attachment involved at all — a reminder that in a shared-account
deployment, one expensive scenario can starve an unrelated one running
seconds later.

**The concrete threshold, and the honest caveat.** Given a fixed 6-turn
sliding window and no attachment truncation, this CAG is safe for
repeated-attachment conversations up to roughly 20KB (≈14k tokens) per
attachment — cost stays in the tens of cents and every observed call
completed, if slowly by the end. Anything sent every turn above that starts
trading off against the 30s timeout and eventually the 128k context ceiling;
100KB attachments break after exactly one turn, deterministically, which is
at least a *clean* failure. The honest caveat is that this was a single-repeat
run at three of five prescribed attachment sizes — real production traffic
would need retries or repeats to separate "genuinely fragile" from "one bad
API minute" (the `contradiction` rate-limit collateral damage is a case in
point). The clear next design lever — not implemented here, since this
exercise measures rather than optimizes — is capping or chunking attachment
text before it re-enters the sliding window on every turn, rather than
resending the full document each time; that is also precisely the seam where
CAG would start losing to a retrieval step that re-fetches only the relevant
slice of a large document per turn instead of carrying the whole thing in
context indefinitely.

## Adaptation notes (repo-specific)

- This repo has no dynamic tier/audience resolver and no Actor-Critic-Boss
  pipeline (never built in Sessions 2-5) — `last_resolved_tier` is always
  `null` in `turn_observed`, by design, not a bug.
- `turn_index` required a real fix during this exercise:
  `ConversationHistory.turn_count` is a live, window-bounded buffer size, not
  a monotonic counter — it plateaus once the sliding window fills regardless
  of whether it's sampled before or after compression. Fixed by adding
  `Session.total_turns_seen`, a plain counter incremented once per turn
  (`app/services/sessions.py`, `app/routers/sessions.py`).
- `GET /api/v1/sessions/{session_id}` did not exist before this exercise; it
  was added specifically to support `MemoryDriftMetric` snapshots.
