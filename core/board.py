import sys
from typing import List

from config import EMPTY, P1, P2



def create_board(rows: int = 8, cols: int = 8) -> List[List[str]]:
    board = [[EMPTY] * cols for _ in range(rows)]
    for c in range(cols):
        board[0][c] = P1
        board[1][c] = P1
        board[rows - 2][c] = P2
        board[rows - 1][c] = P2
    return board



def read_board(lines: List[str]) -> List[List[str]]:
    board = []
    for ln in lines:
        ln = ln.strip()
        if ln:
            board.append(ln.split())
    return board


def read_board_from_stdin() -> List[List[str]]:
    lines = sys.stdin.readlines()
    return read_board(lines) if any(l.strip() for l in lines) else []



def copy_board(board: List[List[str]]) -> List[List[str]]:
    return [row[:] for row in board]


def board_hash(board: List[List[str]]) -> tuple:
    """Zwraca hashowaną krotkę planszy – klucz tablicy transpozycji."""
    return tuple(tuple(row) for row in board)



def board_to_str(board: List[List[str]]) -> str:
    return '\n'.join(' '.join(row) for row in board)


def pretty_print(board: List[List[str]], file=sys.stderr) -> None:
    cols   = len(board[0])
    header = '   ' + ' '.join(f'{c:2}' for c in range(cols))
    sep    = '   ' + '-' * (cols * 3)
    print(header, file=file)
    print(sep,    file=file)
    for r, row in enumerate(board):
        cells = '  '.join(row)
        print(f'{r:2} | {cells}', file=file)
    print('', file=file)
