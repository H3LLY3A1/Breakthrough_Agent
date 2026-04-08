import time
from typing import List, Optional, Tuple
from config import P1
from core.board import copy_board
from core.rules import check_winner, other
from core.moves import apply_move
from algorithm import minmax as minmax_engine
from algorithm import negamax as negamax_engine
from algorithm import pvs as pvs_engine
from algorithm.heuristics import HEURISTICS

Move = Tuple[int, int, int, int]
TurnLog = Tuple[int, str, Move, float, List[List[str]]]



def play_game(board:      List[List[str]],
              depth:      int,
              h1_name:    str,
              h2_name:    str,
              use_ab:     bool = True,
              use_null_move: bool = True,
              engine:     str = 'minmax',
              verbose:    bool = False,
              time_limit: Optional[float] = None
              ) -> Tuple[List[List[str]], int, Optional[str], float, List[TurnLog], int]:
    if engine == 'pvs':
        search_engine = pvs_engine
    elif engine == 'negamax':
        search_engine = negamax_engine
    else:
        search_engine = minmax_engine
    search_engine.reset_stats()

    h1 = HEURISTICS[h1_name]
    h2 = HEURISTICS[h2_name]

    current = P1
    turns   = 0
    winner  = None
    t_start = time.time()
    logs: List[TurnLog] = []

    while True:
        winner = check_winner(board)
        if winner:
            break

        hfn    = h1 if current == P1 else h2
        t_move = time.time()
        if engine in ('negamax', 'pvs'):
            move = search_engine.choose_move(
                board, depth, current, hfn,
                use_ab=use_ab,
                use_null_move=use_null_move,
                time_limit=time_limit,
            )
        else:
            move = search_engine.choose_move(board, depth, current, hfn, use_ab, time_limit)
        dt     = time.time() - t_move

        if move is None:
            winner = other(current)
            break

        board   = apply_move(board, move, current)
        turns  += 1
        logs.append((turns, current, move, dt, copy_board(board)))
        current = other(current)

    rounds  = turns // 2
    elapsed = time.time() - t_start
    return board, rounds, winner or check_winner(board), elapsed, logs, search_engine.visited


def play_match(board:   List[List[str]],
               depth:   int,
               h1_name: str,
               h2_name: str,
               use_ab:  bool = True,
               use_null_move: bool = True,
               engine:  str = 'minmax',
               verbose: bool = False) -> Tuple[List[List[str]], int, Optional[str], float, List[TurnLog], int]:
    return play_game(
        board, depth, h1_name, h2_name,
        use_ab=use_ab,
        use_null_move=use_null_move,
        engine=engine,
        verbose=verbose,
    )
