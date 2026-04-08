"""
Principal Variation Search (PVS / NegaScout) engine.

Improvements over plain negamax:
  - PVS: first move is searched with full [alpha, beta] window; all subsequent
    moves use a null window [-alpha-1, -alpha].  If a later move surprisingly
    beats alpha we re-search with the full window.  ~15-30 % faster than pure
    negamax because most moves are refuted cheaply.
  - Late Move Reductions (LMR): quiet (non-capture, non-win) moves that are
    tried late in the ordered list are searched at reduced depth.  If the
    reduced search fails high we re-search at full depth.  Allows the engine
    to effectively search 1-2 extra plies in the same time budget.
  - Quiescence search: after reaching depth 0 the engine keeps searching
    captures (and win moves) until the position is "quiet".  Prevents the
    horizon effect where a capture that destroys a free runner is missed.
  - Transposition table: same key / flag scheme as minmax.py.
  - Killer move + history heuristic: from negamax.py.
  - Null move pruning: from negamax.py.
  - Aspiration windows: iterative deepening starts each new depth with a
    narrow window around the previous score; only falls back to the full
    window on failure.  Saves time because most iterations stay within the
    window.
"""

from time import time
from typing import Callable, Dict, List, Optional, Tuple

from config import (INF, P1, P2,
                    NULL_REDUCTION, NULL_ENDGAME_PIECES,
                    TT_EXACT, TT_LOWER, TT_UPPER)
from core.board import board_hash
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from algorithm.heuristics import evaluate
from algorithm.ordering import order_moves

Move = Tuple[int, int, int, int]

# ---------------------------------------------------------------------------
# Module-level state (reset between games via reset_stats)
# ---------------------------------------------------------------------------

visited: int = 0
tt: Dict = {}
killers: Dict[int, List[Optional[Move]]] = {}
history: Dict[Tuple, int] = {}

# LMR thresholds
_LMR_MIN_DEPTH = 3       # only reduce when remaining depth >= this
_LMR_MIN_INDEX = 3       # only reduce moves with 0-based index >= this
_LMR_REDUCTION = 1       # reduce by this many plies

# Aspiration windows
_ASPIRATION_DELTA = 50   # initial half-window around previous iteration score

# Quiescence search
_QMAX_DEPTH = 4          # maximum ply of quiescence search


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def reset_stats() -> None:
    global visited, tt, killers, history
    visited = 0
    tt = {}
    killers = {}
    history = {}


def _move_key(player: str, move: Move) -> Tuple:
    return (player,) + move


def _record_killer(move: Move, depth: int) -> None:
    pair = killers.setdefault(depth, [None, None])
    if move != pair[0]:
        pair[1] = pair[0]
        pair[0] = move


def _record_history(player: str, move: Move, depth: int) -> None:
    key = _move_key(player, move)
    history[key] = history.get(key, 0) + depth * depth


def _is_capture(board: List[List[str]], move: Move, player: str) -> bool:
    _, _, r1, c1 = move
    return board[r1][c1] == other(player)


def _is_win_move(board: List[List[str]], move: Move, player: str) -> bool:
    _, _, r1, _ = move
    rows = len(board)
    return (player == P1 and r1 == rows - 1) or (player != P1 and r1 == 0)


def _is_endgame(board: List[List[str]]) -> bool:
    total = sum(cell == P1 or cell == P2 for row in board for cell in row)
    return total <= NULL_ENDGAME_PIECES


def _order_moves(board: List[List[str]], player: str,
                 moves: List[Move], depth: int,
                 pv_move: Optional[Move] = None) -> List[Move]:
    """Order moves: PV move > killers > history > tactical score."""
    pair = killers.setdefault(depth, [None, None])
    tactical = order_moves(board, player, moves)
    tactical_rank = {m: (len(tactical) - i) for i, m in enumerate(tactical)}

    def score(move: Move) -> int:
        if move == pv_move:
            return 200_000_000
        if move == pair[0]:
            return 90_000_000
        if move == pair[1]:
            return 89_000_000
        h = history.get(_move_key(player, move), 0)
        return h * 1_000 + tactical_rank.get(move, 0)

    return sorted(moves, key=score, reverse=True)


# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------

def _quiescence(board: List[List[str]], alpha: float, beta: float,
                player: str, hfn: Callable, qdepth: int) -> float:
    """Search captures and win-moves only until the position is quiet."""
    global visited
    visited += 1

    winner = check_winner(board)
    if winner is not None:
        return evaluate(board, player, hfn)

    # Stand-pat: assume we can do at least as well as the static eval.
    stand_pat = hfn(board, player)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    if qdepth >= _QMAX_DEPTH:
        return alpha

    all_moves = get_moves(board, player)
    tactical = [m for m in all_moves
                if _is_capture(board, m, player) or _is_win_move(board, m, player)]

    if not tactical:
        return alpha

    for move in order_moves(board, player, tactical):
        child = apply_move(board, move, player)
        val = -_quiescence(child, -beta, -alpha, other(player), hfn, qdepth + 1)
        if val >= beta:
            return beta
        if val > alpha:
            alpha = val

    return alpha


# ---------------------------------------------------------------------------
# PVS core
# ---------------------------------------------------------------------------

def _pvs(board: List[List[str]], depth: int,
         alpha: float, beta: float,
         player: str, hfn: Callable,
         use_ab: bool,
         use_null_move: bool,
         allow_null: bool,
         pv_move: Optional[Move]) -> Tuple[float, Optional[Move]]:
    global visited
    visited += 1

    orig_alpha = alpha
    key = board_hash(board)

    # --- Transposition table lookup ---
    tt_move: Optional[Move] = pv_move
    if key in tt:
        tt_depth, tt_val, tt_flag, tt_stored_move = tt[key]
        if tt_stored_move:
            tt_move = tt_stored_move   # prefer TT move as PV hint
        if tt_depth >= depth:
            if tt_flag == TT_EXACT:
                return tt_val, tt_stored_move
            elif tt_flag == TT_LOWER:
                alpha = max(alpha, tt_val)
            elif tt_flag == TT_UPPER:
                beta = min(beta, tt_val)
            if alpha >= beta:
                return tt_val, tt_stored_move

    # --- Terminal / leaf ---
    winner = check_winner(board)
    if winner is not None:
        return evaluate(board, player, hfn), None

    if depth == 0:
        return _quiescence(board, alpha, beta, player, hfn, 0), None

    # --- Null move pruning ---
    if (use_ab and use_null_move and allow_null
            and depth >= 3 and not _is_endgame(board)):
        null_depth = depth - 1 - NULL_REDUCTION
        if null_depth >= 0:
            null_val, _ = _pvs(
                board, null_depth, -beta, -beta + 1,
                other(player), hfn, use_ab, use_null_move,
                allow_null=False, pv_move=None,
            )
            if -null_val >= beta:
                return beta, None

    # --- Move generation & ordering ---
    moves = get_moves(board, player)
    if not moves:
        return -INF, None

    ordered = _order_moves(board, player, moves, depth, tt_move)
    best_val = -INF
    best_move = ordered[0]

    for i, move in enumerate(ordered):
        child = apply_move(board, move, player)
        is_cap = _is_capture(board, move, player)
        is_win = _is_win_move(board, move, player)

        if i == 0:
            # Full-window search for the first (principal) move.
            val, _ = _pvs(child, depth - 1, -beta, -alpha,
                          other(player), hfn, use_ab, use_null_move,
                          allow_null=True, pv_move=None)
            val = -val
        else:
            # Late Move Reduction: reduce quiet late moves.
            reduction = 0
            if (use_ab
                    and depth >= _LMR_MIN_DEPTH
                    and i >= _LMR_MIN_INDEX
                    and not is_cap and not is_win):
                reduction = _LMR_REDUCTION

            # Null-window search.
            val, _ = _pvs(child, depth - 1 - reduction, -alpha - 1, -alpha,
                          other(player), hfn, use_ab, use_null_move,
                          allow_null=True, pv_move=None)
            val = -val

            # LMR: if reduced search beat alpha, re-search at full depth (null window).
            if use_ab and reduction > 0 and val > alpha:
                val, _ = _pvs(child, depth - 1, -alpha - 1, -alpha,
                               other(player), hfn, use_ab, use_null_move,
                               allow_null=True, pv_move=None)
                val = -val

            # PVS: if null-window search failed high inside [alpha, beta],
            # re-search with full window to get the exact score.
            if use_ab and alpha < val < beta:
                val, _ = _pvs(child, depth - 1, -beta, -alpha,
                               other(player), hfn, use_ab, use_null_move,
                               allow_null=True, pv_move=None)
                val = -val

        if val > best_val:
            best_val = val
            best_move = move

        if use_ab:
            alpha = max(alpha, best_val)
            if alpha >= beta:
                # Beta cut-off: record killer/history for quiet moves only.
                if not is_cap:
                    _record_killer(move, depth)
                    _record_history(player, move, depth)
                break

    # --- Store in transposition table ---
    if best_val <= orig_alpha:
        flag = TT_UPPER
    elif best_val >= beta:
        flag = TT_LOWER
    else:
        flag = TT_EXACT
    tt[key] = (depth, best_val, flag, best_move)

    return best_val, best_move


# ---------------------------------------------------------------------------
# Iterative deepening with aspiration windows
# ---------------------------------------------------------------------------

def iterative_deepening(board: List[List[str]], max_depth: int,
                        player: str, hfn: Callable,
                        use_ab: bool = True,
                        use_null_move: bool = True,
                        time_limit: Optional[float] = None) -> Optional[Move]:
    best_move: Optional[Move] = None
    prev_score: float = 0.0
    t0 = time()

    for d in range(1, max_depth + 1):
        if time_limit and (time() - t0) > time_limit * 0.85:
            break

        if use_ab and d >= 3:
            # Aspiration window: narrow search around previous score.
            lo = prev_score - _ASPIRATION_DELTA
            hi = prev_score + _ASPIRATION_DELTA
            score, move = _pvs(board, d, lo, hi, player, hfn,
                               use_ab, use_null_move,
                               allow_null=True, pv_move=best_move)
            # On failure (either direction), fall back to full window.
            if score <= lo or score >= hi:
                score, move = _pvs(board, d, -INF, INF, player, hfn,
                                   use_ab, use_null_move,
                                   allow_null=True, pv_move=best_move)
        else:
            score, move = _pvs(board, d, -INF, INF, player, hfn,
                               use_ab, use_null_move,
                               allow_null=True, pv_move=best_move)

        if move is not None:
            best_move = move
        prev_score = score

    return best_move


def choose_move(board: List[List[str]], depth: int,
                player: str, hfn: Callable,
                use_ab: bool = True,
                use_null_move: bool = True,
                time_limit: Optional[float] = None) -> Optional[Move]:
    return iterative_deepening(board, depth, player, hfn,
                               use_ab, use_null_move, time_limit)
