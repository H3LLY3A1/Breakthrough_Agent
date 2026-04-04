import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest
from config import LASTMOVE, P1, P2, EMPTY
from ćwiczenie2.breakthrough.core.board import create_board, copy_board
from core.rules import check_winner, direction, goal_row, other
from core.moves import get_moves, apply_move


class TestRules(unittest.TestCase):

    def test_other(self):
        self.assertEqual(other(P1), P2)
        self.assertEqual(other(P2), P1)

    def test_direction(self):
        self.assertEqual(direction(P1),  1)
        self.assertEqual(direction(P2), -1)

    def test_goal_row(self):
        self.assertEqual(goal_row(P1, 8), 7)
        self.assertEqual(goal_row(P2, 8), 0)

    def test_no_winner_on_start(self):
        board = create_board(8, 8)
        self.assertIsNone(check_winner(board))

    def test_p1_wins_on_last_row(self):
        board = create_board(4, 4)
        board[3] = [EMPTY, EMPTY, EMPTY, EMPTY]
        board[3][2] = P1
        self.assertEqual(check_winner(board), P1)

    def test_p2_wins_on_first_row(self):
        board = create_board(4, 4)
        board[0] = [EMPTY, EMPTY, EMPTY, EMPTY]
        board[0][1] = P2
        self.assertEqual(check_winner(board), P2)

    def test_p2_wins_by_eliminating_p1(self):
        board = [[EMPTY] * 4 for _ in range(4)]
        board[2][0] = P2
        board[3][0] = P2
        self.assertEqual(check_winner(board), P2)

    def test_p1_wins_by_eliminating_p2(self):
        board = [[EMPTY] * 4 for _ in range(4)]
        board[0][0] = P1
        board[1][0] = P1
        self.assertEqual(check_winner(board), P1)


class TestMoves(unittest.TestCase):

    def _simple_board(self):
        return [
            [EMPTY, EMPTY, EMPTY, EMPTY],
            [EMPTY, P1,    EMPTY, EMPTY],
            [EMPTY, EMPTY, P2,    EMPTY],
            [EMPTY, EMPTY, EMPTY, EMPTY],
        ]

    def test_p1_forward_move(self):
        board = self._simple_board()
        moves = get_moves(board, P1)
        self.assertIn((1, 1, 2, 1), moves)

    def test_p1_diagonal_capture(self):
        board = self._simple_board()
        moves = get_moves(board, P1)
        self.assertIn((1, 1, 2, 2), moves)

    def test_no_direct_capture(self):
        board = [
            [EMPTY, EMPTY, EMPTY, EMPTY],
            [EMPTY, P1,    EMPTY, EMPTY],
            [EMPTY, P2,    EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY, EMPTY],
        ]
        moves = get_moves(board, P1)
        self.assertNotIn((1, 1, 2, 1), moves)

    def test_p2_moves_up(self):
        board = [
            [EMPTY, EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, P2,    EMPTY],
            [EMPTY, EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY, EMPTY],
        ]
        moves = get_moves(board, P2)
        self.assertIn((1, 2, 0, 2), moves)

    def test_no_backward_moves(self):
        board = self._simple_board()
        moves_p1 = get_moves(board, P1)
        for r0, c0, r1, c1 in moves_p1:
            self.assertGreater(r1, r0, f"Cofający ruch: {(r0,c0)}→{(r1,c1)}")

    def test_apply_move_no_mutation(self):
        board  = self._simple_board()
        before = copy_board(board)
        move   = (1, 1, 2, 1)
        apply_move(board, move, P1)
        self.assertEqual(board, before)

    def test_apply_move_sets_origin(self):
        board    = self._simple_board()
        new_board = apply_move(board, (1, 1, 2, 1), P1)
        self.assertEqual(new_board[1][1], LASTMOVE)
        self.assertEqual(new_board[2][1], P1)

    def test_apply_move_clears_old_origin(self):
        board = self._simple_board()
        b2    = apply_move(board, (1, 1, 2, 1), P1)
        b3    = apply_move(b2,    (2, 1, 3, 1), P1)
        self.assertEqual(b3[1][1], EMPTY)
        self.assertEqual(b3[2][1], LASTMOVE)

    def test_capture_removes_opponent(self):
        board = self._simple_board()
        new_board = apply_move(board, (1, 1, 2, 2), P1)
        self.assertEqual(new_board[2][2], P1)


class TestStartingBoard(unittest.TestCase):

    def test_correct_piece_count(self):
        board = create_board(8, 8)
        p1_count = sum(cell == P1 for row in board for cell in row)
        p2_count = sum(cell == P2 for row in board for cell in row)
        self.assertEqual(p1_count, 16)
        self.assertEqual(p2_count, 16)

    def test_p1_in_top_rows(self):
        board = create_board(8, 8)
        for c in range(8):
            self.assertEqual(board[0][c], P1)
            self.assertEqual(board[1][c], P1)

    def test_p2_in_bottom_rows(self):
        board = create_board(8, 8)
        for c in range(8):
            self.assertEqual(board[6][c], P2)
            self.assertEqual(board[7][c], P2)

    def test_starting_moves_count_8x8(self):
        """Na starcie każdy gracz ma 22 legalne ruchy (8×2 + 6×1)."""
        board = create_board(8, 8)
        self.assertEqual(len(get_moves(board, P1)), 22)
        self.assertEqual(len(get_moves(board, P2)), 22)


if __name__ == '__main__':
    unittest.main(verbosity=2)
