from typing import List, Optional
from config import P1, P2


def other(player: str) -> str:  # Zwracanie symbolu przeciwnika
    return P2 if player == P1 else P1


def direction(player: str) -> int:  # Do kierunku ruchu
    return 1 if player == P1 else -1


def check_winner(board: List[List[str]]) -> Optional[str]:
    rows = len(board)
    cols = len(board[0]) if rows else 0

    for c in range(cols): # checking if P1/P2 won by reaching the opposite edge of the board
        if board[rows - 1][c] == P1:
            return P1
        if board[0][c] == P2:
            return P2

    # p1_alive = any(cell == P1 for row in board for cell in row)
    # p2_alive = any(cell == P2 for row in board for cell in row)

    p1_alive = False
    p2_alive = False
    for row in board: # checking if P1/P2 lost all his pieces
        for cell in row:
            if cell == P1:
                p1_alive = True
            elif cell == P2:
                p2_alive = True
            if p1_alive and p2_alive:
                return None   
    if not p1_alive:
        return P2
    if not p2_alive:
        return P1
    return None

def goal_row(player: str, rows: int) -> int:
    return rows - 1 if player == P1 else 0