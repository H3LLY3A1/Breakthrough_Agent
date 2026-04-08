---
name: Known Redundancy Pairs in Heuristics
description: Documented overlap pairs between primitive components and compound heuristics
type: project
---

**mobility vs forward_coverage**
- Both measure move availability. `mobility` = raw legal move count via get_moves. `forward_coverage` = per-piece scoring of forward square options (+2 for straight, +1 for each diagonal).
- Overlap: high mobility correlates strongly with high forward_coverage. They are not identical (forward_coverage weights straight moves more, mobility is a flat count) but the correlation is high.
- Recommendation: if performance is a concern, consider dropping `mobility` from compound heuristics that already include `forward_coverage`. Only `h_mobility` currently depends on `mobility` as its primary signal.

**advancement vs runner_score**
- `runner_score` is a specialized advancement bonus: it takes the single best advanced piece and multiplies by 5x if it's a free runner. `advancement` sums all pieces quadratically.
- Overlap: runner_score's `adv` term (before multiplier) is correlated with advancement for the best piece. The 5x free-runner multiplier is unique.
- Recommendation: do not set both weights very high simultaneously — e.g. h_endgame uses advancement*3 + runner_score*10, which may cause double-counting of the leading piece's position. After the is_free_runner bug fix (2026-04-04), runner_score is now more discriminating, so the overlap is less severe.

**centrality vs forward_coverage**
- Central pieces naturally have more forward diagonal squares available, so centrality and forward_coverage are positively correlated in the opening.
- Overlap is moderate — not strong enough to require consolidation but be cautious about weighting both heavily in the same heuristic.

**h_corridor vs lane_control (new)**
- h_corridor rewards all pieces by proximity to goal with a 0.5x penalty for same-column blockers. lane_control rewards pieces in truly unobstructed lanes.
- They are complementary rather than redundant: corridor looks at each individual piece's column; lane_control looks at whether the *lead* piece in a column has a clear path. Keeping both is fine, but using both in the same compound heuristic at high weights risks double-counting column openness.
