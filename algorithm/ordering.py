from typing import List, Tuple

from config import P1
from core.rules import goal_row, other, direction


Move = Tuple[int, int, int, int]


def move_priority(board: List[List[str]], player: str, move: Move) -> int:
    r0, c0, r1, c1 = move
    rows   = len(board)
    cols   = len(board[0])
    score  = 0

    if r1 == goal_row(player, rows): # If the move reaches the goal row, it's a winning move, we give it a very high score
        score += 123_456

    if board[r1][c1] == other(player): # If the move captures an opponent's piece, it's a good move, we give it a high score
        score += 1_234

    adv = r1 if player == P1 else (rows - 1 - r1) # The more advanced the piece is, the better, we give it a score based on how far it is from the starting row
    score += adv

    center = (cols - 1) / 2.0 # The closer the move is to the center, the better, we give it a score based on how close it is to the center column
    score += max(0, 3 - int(abs(c1 - center)))

    return score



def order_moves(board: List[List[str]], player: str,
                moves: List[Move]) -> List[Move]:
    return sorted(
        moves,
        key=lambda m: move_priority(board, player, m),
        reverse=True,
    )