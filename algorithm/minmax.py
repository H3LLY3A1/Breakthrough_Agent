
from typing import List, Callable, Tuple, Optional, Dict
from core.rules import check_winner, other
from core.moves import get_moves, apply_move
from config import WIN, LOSE, INF, TT_EXACT, TT_LOWER, TT_UPPER
from algorithm.heuristics import evaluate
from core.board import board_hash
from algorithm.ordering import order_moves
from time import time


visited: int = 0 # For part: Na standardowym wyjściu błędów powinna zostać zwrócona liczba odwiedzonych węzłów drzewa decyzyjnego
tt: Dict = {} # Slownik do przechowywania juz przeanalizowanych pozycji, klucz: (board_hash, depth, maximizing), wartosc: (score, best_move, flag)
Move = Tuple[int, int, int, int]

def minmax(board: List[List[str]], depth: int, maximizing: bool, max_player: str, heuristicf: Callable) -> Tuple[float, Optional[Move]]:

    global visited
    visited += 1


    winner = check_winner(board) # First we check for winners
    if winner is not None: 
        return (WIN if winner == max_player else LOSE), None
    
    if depth == 0: # If we reached the maximum depth, we evaluate the board using the heuristic function
        return evaluate(board, max_player, heuristicf), None
    
    current = max_player if maximizing else other(max_player)
    moves = get_moves(board, current) # We get all possible moves for the current player 

    if not moves:
        return(LOSE if maximizing else WIN), None

    best_move = moves[0]

    if maximizing:
        best_val = -INF # For maxplayer
        for m in moves:
            val, _ = minmax(apply_move(board, m, current), depth - 1,
                             False, max_player, heuristicf)
            if val > best_val:
                best_val, best_move = val, m
    else:
        best_val = INF # For minplayer
        for m in moves:
            val, _ = minmax(apply_move(board, m, current), depth - 1,
                             True, max_player, heuristicf)
            if val < best_val:
                best_val, best_move = val, m

    return best_val, best_move


def alfabeta(board: List[List[str]], depth: int, alpha: float, beta: float, maximizing: bool, max_player: str, heuristicf: Callable, use_tt: bool = True) -> Tuple[float, Optional[Move]]:
    global visited
    visited += 1

    orig_alpha = alpha
    key        = None

    if use_tt:
        key = board_hash(board) # hash of the board to use as a key in the transposition table
        if key in tt:
            tt_depth, tt_val, tt_flag, tt_move = tt[key]
            if tt_depth >= depth:
                if tt_flag == TT_EXACT:
                    return tt_val, tt_move
                elif tt_flag == TT_LOWER:
                    alpha = max(alpha, tt_val)
                elif tt_flag == TT_UPPER:
                    beta  = min(beta, tt_val)
                if alpha >= beta:
                    return tt_val, tt_move

    winner = check_winner(board)
    if winner is not None:
        return (WIN if winner == max_player else LOSE), None

    if depth == 0:
        return evaluate(board, max_player, heuristicf), None

    current   = max_player if maximizing else other(max_player)
    moves = get_moves(board, current)
    if not moves:
        return (LOSE if maximizing else WIN), None
    moves = order_moves(board, current, moves)

    best_move = moves[0]
    best_val  = -INF if maximizing else INF

    if maximizing:
        for m in moves:
            val, _ = alfabeta(apply_move(board, m, current),
                               depth - 1, alpha, beta,
                               False, max_player, heuristicf, use_tt)
            if val > best_val:
                best_val, best_move = val, m
            alpha = max(alpha, best_val)
            if alpha >= beta:
                break   
    else:
        for m in moves:
            val, _ = alfabeta(apply_move(board, m, current),
                               depth - 1, alpha, beta,
                               True, max_player, heuristicf, use_tt)
            if val < best_val:
                best_val, best_move = val, m
            beta = min(beta, best_val)
            if alpha >= beta:
                break  

    if use_tt and key is not None:
        if best_val <= orig_alpha:
            flag = TT_UPPER
        elif best_val >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        tt[key] = (depth, best_val, flag, best_move)

    return best_val, best_move


def reset_stats() -> None: # For part: Na standardowym wyjściu błędów powinna zostać zwrócona liczba odwiedzonych węzłów drzewa decyzyjnego.
    global visited, tt
    visited = 0
    tt = {}



def iterative_deepening(board: List[List[str]], max_depth: int,
                        player: str, hfn: Callable,
                        use_ab: bool = True,
                        time_limit: Optional[float] = None
                        ) -> Optional[Move]:
    """Pogłębianie iteracyjne: przeszukuje d=1, 2, …, max_depth.

    Zalety:
      • Zawsze mamy wynik dla d=1 nawet jeśli czas się skończy.
      • Tablica transpozycji z poprzedniej iteracji poprawia
        porządkowanie ruchów w następnej → efektywniejsze cięcia.

    Jeśli time_limit jest ustawiony (sekundy), zatrzymuje się
    gdy minęło >85% limitu (15% buforu na dokończenie ruchu).
    """
    best_move: Optional[Move] = None
    t0 = time()

    for d in range(1, max_depth + 1):
        if time_limit and (time() - t0) > time_limit * 0.85:
            break

        if use_ab:
            _, move = alfabeta(board, d, -INF, INF,
                                True, player, hfn, use_tt=True)
        else:
            _, move = minmax(board, d, True, player, hfn)

        if move is not None:
            best_move = move

    return best_move

def choose_move(board: List[List[str]], depth: int,
                player: str, hfn: Callable,
                use_ab: bool = True,
                time_limit: Optional[float] = None) -> Optional[Move]:
    return iterative_deepening(board, depth, player, hfn, use_ab, time_limit)