
from time import time
from typing import Callable, Dict, List, Optional, Tuple

from config import INF, P1, P2, NULL_REDUCTION, NULL_ENDGAME_PIECES
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from algorithm.heuristics import evaluate
from algorithm.ordering import order_moves


Move = Tuple[int, int, int, int]

visited: int = 0

killers: Dict[int, List[Optional[Move]]] = {}

history: Dict[Tuple[str, int, int, int, int], int] = {}



def reset_stats() -> None:
    global visited, killers, history
    visited = 0
    killers = {}
    history = {}


def _move_key(player: str, move: Move) -> Tuple[str, int, int, int, int]:
    return (player,) + move


def _record_killer(move: Move, depth: int) -> None:
    pair = killers.setdefault(depth, [None, None])
    if move != pair[0]:
        pair[1] = pair[0]
        pair[0] = move


def _record_history(player: str, move: Move, depth: int) -> None:
    key = _move_key(player, move)
    history[key] = history.get(key, 0) + depth * depth


def _order_with_killers(board: List[List[str]], player: str,
                        moves: List[Move], depth: int) -> List[Move]:
    pair = killers.setdefault(depth, [None, None])
    tactical = order_moves(board, player, moves)
    tactical_rank = {m: (len(tactical) - i) for i, m in enumerate(tactical)}

    def score(move: Move) -> int:
        if move == pair[0]:
            return 90_000_000
        if move == pair[1]:
            return 89_000_000
        h = history.get(_move_key(player, move), 0)
        return h * 1_000 + tactical_rank.get(move, 0)

    return sorted(moves, key=score, reverse=True)


def _is_endgame(board: List[List[str]]) -> bool:
    total = sum(cell == P1 or cell == P2 for row in board for cell in row)
    return total <= NULL_ENDGAME_PIECES


def negamax(board: List[List[str]], depth: int,
            alpha: float, beta: float,
            player: str, hfn: Callable,
            use_ab: bool = True,
            use_null_move: bool = True,
            allow_null: bool = True) -> Tuple[float, Optional[Move]]:
    global visited
    visited += 1

    winner = check_winner(board)
    if winner is not None or depth == 0:
        return evaluate(board, player, hfn), None

    if use_ab and use_null_move and allow_null and depth >= 3 and not _is_endgame(board):
        null_depth = depth - 1 - NULL_REDUCTION
        if null_depth >= 0:
            null_val, _ = negamax(
                board, null_depth,
                -beta, -beta + 1,
                other(player), hfn,
                use_ab=use_ab,
                use_null_move=use_null_move,
                allow_null=False,
            )
            null_val = -null_val
            if null_val >= beta:
                return beta, None

    moves = get_moves(board, player)
    if not moves:
        return -INF, None

    ordered_moves = _order_with_killers(board, player, moves, depth)
    best_val = -INF
    best_move: Optional[Move] = ordered_moves[0]

    for move in ordered_moves:
        child = apply_move(board, move, player)
        val, _ = negamax(
            child, depth - 1,
            -beta, -alpha,
            other(player), hfn,
            use_ab=use_ab,
            use_null_move=use_null_move,
            allow_null=True,
        )
        val = -val

        if val > best_val:
            best_val = val
            best_move = move

        if use_ab:
            alpha = max(alpha, best_val)
            if alpha >= beta:
                _record_killer(move, depth)
                _record_history(player, move, depth)
                break

    return best_val, best_move


def iterative_deepening(board: List[List[str]], max_depth: int,
                        player: str, hfn: Callable,
                        use_ab: bool = True,
                        use_null_move: bool = True,
                        time_limit: Optional[float] = None) -> Optional[Move]:
    best_move: Optional[Move] = None
    t0 = time()

    for d in range(1, max_depth + 1):
        if time_limit and (time() - t0) > time_limit * 0.85:
            break

        _, move = negamax(
            board, d, -INF, INF,
            player, hfn,
            use_ab=use_ab,
            use_null_move=use_null_move,
        )
        if move is not None:
            best_move = move

    return best_move


def choose_move(board: List[List[str]], depth: int,
                player: str, hfn: Callable,
                use_ab: bool = True,
                use_null_move: bool = True,
                time_limit: Optional[float] = None) -> Optional[Move]:
    return iterative_deepening(board, depth, player, hfn, use_ab, use_null_move, time_limit)