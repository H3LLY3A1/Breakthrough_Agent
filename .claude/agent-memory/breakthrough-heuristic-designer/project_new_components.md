---
name: New Heuristic Components Added
description: capture_asymmetry, lane_control, h_tempo, h_positional added 2026-04-04
type: project
---

Four new items added to `algorithm/heuristics.py` on 2026-04-04.

**capture_asymmetry(board, player) -> float**
- Measures quality of available captures: for each diagonal capture available to player, computes (opponent_advancement - own_advancement). Positive when we can trade a back-rank piece for a more advanced opponent piece.
- Gap filled: threat_safety counted capture *count* but not capture *quality*. Removing the opponent's most advanced piece is far more valuable than removing a back-row piece.
- Registered as a primitive component (not in HEURISTICS dict directly, used by h_tempo and h_positional).

**lane_control(board, player) -> float**
- For each column, checks if the most advanced friendly piece in that column has a clear path to the goal row (no opponent piece directly in that column between the piece and goal). Rewards each piece in a clear lane proportional to its advancement * 2.0.
- Gap filled: h_corridor applied a flat 0.5x penalty but didn't positively reward lane dominance. lane_control directly scores unobstructed column ownership.
- Used by h_tempo and h_positional.

**h_tempo(board, player) -> float**
- Race-focused heuristic for mid-to-late game. Weights: runner_score*6 (both sides), advancement*3/-2.5, lane_control*2/-1.5, capture_asymmetry*1.5, material*0.5.
- Use case: when the game is an open race and positional play is secondary.
- Added to HEURISTICS dict as 'tempo'.

**h_positional(board, player) -> float**
- Opening/early-midgame heuristic. Weights: centrality*2.5, structure*2, lane_control*2/-1, capture_asymmetry*1.5, material*1.5, advancement*2/-1, threat_safety*0.5.
- Gap filled: h_balanced mixes early-game and late-game signals. h_positional commits to opening concepts (central control, pawn chains, lane prep) without diluting with runner_score which is near-zero early.
- Added to HEURISTICS dict as 'positional'.

**How to apply:** consider using h_positional in opening phases and h_tempo in midgame phases as alternatives to h_adaptive for more predictable behavior.
