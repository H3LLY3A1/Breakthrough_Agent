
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


def move_key(player: str, move: Move) -> Tuple[str, int, int, int, int]: # We create a key for the history table based on the player and the move, we use a tuple of (player, r0, c0, r1, c1) as the key
    return (player,) + move


def record_killer(move: Move, depth: int) -> None: # We record the killer move for the given depth that created beta-cutoff, we keep track of the two most recent killer moves for each depth
    pair = killers.setdefault(depth, [None, None])
    if move != pair[0]:
        pair[1] = pair[0]
        pair[0] = move


def record_history(player: str, move: Move, depth: int) -> None: # moves that cause cutoffs in given depth are recorded in the history table with a score based on the depth, we want to prioritize moves that cause cutoffs at higher depths
    key = move_key(player, move)
    history[key] = history.get(key, 0) + depth * depth # depth * depth is a common way to give more weight to moves that cause cutoffs at higher depths, we want to prioritize moves that cause cutoffs earlier in the search


def order_with_killers(board: List[List[str]], player: str,
                        moves: List[Move], depth: int) -> List[Move]:
    pair = killers.setdefault(depth, [None, None])
    tactical = order_moves(board, player, moves)
    tactical_rank = {m: (len(tactical) - i) for i, m in enumerate(tactical)}

    def score(move: Move) -> int:
        if move == pair[0]:
            return 90_000_000
        if move == pair[1]:
            return 89_000_000
        h = history.get(move_key(player, move), 0)
        return h * 1_000 + tactical_rank.get(move, 0)

    return sorted(moves, key=score, reverse=True)


def is_endgame(board: List[List[str]]) -> bool: # for heuristics  and null move pruning, we want to know if we are in the endgame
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

    if use_ab and use_null_move and allow_null and depth >= 3 and not is_endgame(board): 
        # na pewno musi byc w miare glebokie drzewo (na pewno wiecej niz 2 ply, bo inaczej to nie ma sensu), a z drugiej strony nie chcemy robic null move pruning w endgame, bo tam jest malo ruchow i moze to byc szkodliwe, a z drugiej strony w midgame moze to byc bardzo pomocne, bo jest duzo ruchow i mozemy szybko odciac duze czesci drzewa
    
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
            if null_val >= beta: # if the value returned by the null move search is greater than or equal to beta, we can assume that the position is good enough for the opponent and we can cut off this branch
                return beta, None

    moves = get_moves(board, player)
    if not moves:
        return -INF, None

    ordered_moves = order_with_killers(board, player, moves, depth)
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
        val = -val # Negate the value because we are switching players

        if val > best_val:
            best_val = val
            best_move = move

        if use_ab:
            alpha = max(alpha, best_val)
            if alpha >= beta:
                record_killer(move, depth)
                record_history(player, move, depth)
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