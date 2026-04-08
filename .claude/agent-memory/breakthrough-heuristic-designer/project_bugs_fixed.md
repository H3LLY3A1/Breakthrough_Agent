---
name: Bugs Fixed in heuristics.py
description: Three confirmed bugs in algorithm/heuristics.py found and fixed on 2026-04-04
type: project
---

Three bugs were identified and fixed in `algorithm/heuristics.py`.

**Bug 1 — distance_to_goal_heuristic: string literal instead of constant**
- Location: line 306 (original), comparison `player == 'P1'`
- P1 constant is `'B'`, not the string `'P1'`. This made `goal_r` always `rows-1` for both players, so P2's distance-to-goal was computed incorrectly (measuring distance from wrong end).
- Fix: changed to `player == P1`.

**Bug 2 — is_free_runner: ignores opponent piece directionality**
- Location: original `is_free_runner` function.
- Opponents can only move *forward* (toward their own goal row). An opponent piece that is already *behind* the runner (in the runner's direction of travel) cannot reverse to intercept. The original code considered ALL opponent pieces as potential interceptors.
- For P1 runner moving down: only P2 pieces at `or_ >= r` (same row or ahead) can intercept.
- For P2 runner moving up: only P1 pieces at `or_ <= r` can intercept.
- Fix: added directional filter (`if player == P1 and or_ < r: continue`, `if player != P1 and or_ > r: continue`) before the Chebyshev distance check.
- Impact: significant — the old code treated pieces behind a runner as threats, causing `is_free_runner` to return False for pieces that were actually safe. This artificially suppressed `runner_score`.

**Bug 3 — h_adaptive: priority inversion between free runners**
- Location: `h_adaptive` loop that interleaved player/opponent free-runner checks.
- Original code checked player piece free-runner then opponent piece free-runner in the same loop iteration over cells. If a player piece was encountered first in scan order, the function returned `h_endgame` even if an opponent free runner existed that should trigger `h_defensive`.
- Fix: rewrote to do two separate flag passes (`player_has_runner`, `opp_has_runner`), then apply priority: opponent free runner -> h_defensive (highest threat), player free runner -> h_endgame, else phase-based fallback.

**Why:** priority of opponent free runner over player's own endgame is critical — an opponent free runner wins the game on the next available move if unblocked.
**How to apply:** when reviewing adaptive/phase-switching heuristics, always verify that opponent win threats have strictly higher priority than player advantage.
