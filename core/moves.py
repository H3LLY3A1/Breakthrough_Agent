from typing import List, Tuple
from config import EMPTY, LASTMOVE
from core.rules import direction, other
from core.board import copy_board
Move = Tuple[int, int, int, int]



def get_moves(board: List[List[str]], player: str) -> List[Move]:
    rows = len(board)
    cols = len(board[0]) if rows else 0
    dr = direction(player)
    opp = other(player)
    moves: List[Move] = []

    for r in range(rows):
        for c in range(cols):
            if board[r][c] != player:
                continue

            nr = r + dr
            if not (0 <= nr < rows):
                continue

            if board[nr][c] in (EMPTY, LASTMOVE):
                moves.append((r, c, nr, c))

            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < cols:
                    target = board[nr][nc]
                    if target in (EMPTY, LASTMOVE) or target == opp:
                        moves.append((r, c, nr, nc))

    return moves


def apply_move(board: List[List[str]], move: Move, player: str) -> List[List[str]]:
    r0, c0, r1, c1 = move
    new_board = copy_board(board)

    for r in range(len(new_board)):
        for c in range(len(new_board[0])):
            if new_board[r][c] == LASTMOVE:
                new_board[r][c] = EMPTY

    new_board[r1][c1] = player
    new_board[r0][c0] = LASTMOVE
    return new_board
