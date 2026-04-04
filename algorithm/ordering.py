from typing import List, Tuple

from config import P1
from core.rules import goal_row, other, direction


Move = Tuple[int, int, int, int]


def move_priority(board: List[List[str]], player: str, move: Move) -> int:
    r0, c0, r1, c1 = move
    rows   = len(board)
    cols   = len(board[0])
    score  = 0

    if r1 == goal_row(player, rows):
        score += 123_456

    if board[r1][c1] == other(player):
        score += 1_234

    adv = r1 if player == P1 else (rows - 1 - r1)
    score += adv

    center = (cols - 1) / 2.0
    score += max(0, 3 - int(abs(c1 - center)))

    return score



def order_moves(board: List[List[str]], player: str,
                moves: List[Move]) -> List[Move]:
    return sorted(
        moves,
        key=lambda m: move_priority(board, player, m),
        reverse=True,
    )