import sys
from typing import List, Tuple

from core.board import read_board
from core.rules import check_winner, other
from core.moves import get_moves
from algorithm import minmax as minmax_engine
from algorithm import negamax as negamax_engine
from algorithm import pvs as pvs_engine
from algorithm.heuristics import HEURISTICS


Move = Tuple[int, int, int, int]


# def choose_move_for_agent(board: List[List[str]], depth: int,
#                           player: str, hfn_name: str,
#                           use_ab: bool = True,
#                           time_limit: Optional[float] = None
#                           ) -> Optional[Move]:
    
#     hfn = HEURISTICS[hfn_name]
#     return choose_move(board, depth, player, hfn, use_ab, time_limit)


def extended_agent(depth: int, player: str,
                   hfn_name: str, use_ab: bool = True,
                   engine: str = 'minmax',
                   use_null_move: bool = True) -> None:
    if engine == 'pvs':
        search_engine = pvs_engine
    elif engine == 'negamax':
        search_engine = negamax_engine
    else:
        search_engine = minmax_engine
    search_engine.reset_stats()
    hfn = HEURISTICS[hfn_name]

    while True:
        lines: List[str] = []
        try:
            for line in sys.stdin:
                line = line.rstrip('\n')
                if not line:
                    break
                lines.append(line)
        except EOFError:
            break

        if not lines:
            break

        board  = read_board(lines)
        winner = check_winner(board)

        if winner:
            print(f"DONE {winner}")
            sys.stdout.flush()
            continue

        if not get_moves(board, player):
            print(f"DONE {other(player)}")
            sys.stdout.flush()
            continue

        if engine in ('negamax', 'pvs'):
            move = search_engine.choose_move(
                board, depth, player, hfn,
                use_ab=use_ab,
                use_null_move=use_null_move,
            )
        else:
            move = search_engine.choose_move(board, depth, player, hfn, use_ab)
        if move:
            r0, c0, r1, c1 = move
            print(f"{r0} {c0} {r1} {c1}")
        else:
            print(f"DONE {other(player)}")

        sys.stdout.flush()
