import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest
from config import P1, P2, EMPTY, WIN_SCORE, LOSE_SCORE
from ćwiczenie2.breakthrough.core.board import create_board
from core.rules import check_winner
from algorithm.heuristics import (
    h_aggressive, h_defensive, h_balanced,
    h_mobility, h_endgame, h_adaptive,
    HEURISTICS, evaluate,
)
from algorithm.minmax import alphabeta, reset_stats
from config import INF


class TestHeuristicsSymmetry(unittest.TestCase):

    def setUp(self):
        self.board = create_board(8, 8)

    def _check_symmetric(self, hfn, name):
        v1 = hfn(self.board, P1)
        v2 = hfn(self.board, P2)
        if v1 != 0 or v2 != 0:
            ratio = abs(v1 - v2) / (abs(v1) + abs(v2) + 1e-9)
            self.assertLess(ratio, 0.05, f"{name}: brak symetrii ({v1:.2f} vs {v2:.2f})")

    def test_aggressive_symmetric(self):
        self._check_symmetric(h_aggressive, 'aggressive')

    def test_defensive_symmetric(self):
        self._check_symmetric(h_defensive, 'defensive')

    def test_balanced_symmetric(self):
        self._check_symmetric(h_balanced, 'balanced')

    def test_mobility_symmetric(self):
        self._check_symmetric(h_mobility, 'mobility')

    def test_endgame_symmetric(self):
        self._check_symmetric(h_endgame, 'endgame')


class TestHeuristicsDirection(unittest.TestCase):

    def _board_with_runner(self, row: int, player: str) -> list:
        board = [[EMPTY] * 6 for _ in range(6)]
        board[row][3] = player
        return board

    def test_p1_advanced_better(self):
        board_front = self._board_with_runner(4, P1)  
        board_back  = self._board_with_runner(1, P1)   
        self.assertGreater(
            h_endgame(board_front, P1),
            h_endgame(board_back,  P1),
        )

    def test_p2_advanced_better(self):
        board_front = self._board_with_runner(1, P2)   
        board_back  = self._board_with_runner(4, P2)   
        self.assertGreater(
            h_endgame(board_front, P2),
            h_endgame(board_back,  P2),
        )


class TestEvaluateTerminal(unittest.TestCase):

    def test_win_returns_win_score(self):
        board = [[EMPTY] * 4 for _ in range(4)]
        board[3][2] = P1   
        val = evaluate(board, P1, h_balanced)
        self.assertEqual(val, WIN_SCORE)

    def test_loss_returns_lose_score(self):
        board = [[EMPTY] * 4 for _ in range(4)]
        board[3][2] = P1
        val = evaluate(board, P2, h_balanced)
        self.assertEqual(val, LOSE_SCORE)


class TestAlphabetaBasic(unittest.TestCase):

    def test_finds_winning_move(self):
        board = [[EMPTY] * 4 for _ in range(4)]
        board[2][1] = P1   
        board[3][3] = P2   
        board[2][3] = P2

        reset_stats()
        val, move = alphabeta(board, 2, -INF, INF, True, P1, h_endgame)
        self.assertIsNotNone(move)
        r0, c0, r1, c1 = move
        self.assertEqual(r0, 2)
        self.assertEqual(r1, 3)

    def test_higher_depth_finds_better_or_equal_move(self):
        """Głębsze przeszukiwanie nie powinno zwracać gorszego wyniku."""
        board = create_board(6, 6)
        reset_stats()
        val1, _ = alphabeta(board, 1, -INF, INF, True, P1, h_balanced)
        reset_stats()
        val2, _ = alphabeta(board, 2, -INF, INF, True, P1, h_balanced)
        self.assertAlmostEqual(val1, val2, delta=50.0)

    def test_all_heuristics_return_move(self):
        """Wszystkie zarejestrowane heurystyki muszą zwrócić ruch."""
        board = create_board(6, 6)
        for name, hfn in HEURISTICS.items():
            with self.subTest(heuristic=name):
                reset_stats()
                _, move = alphabeta(board, 1, -INF, INF, True, P1, hfn)
                self.assertIsNotNone(move, f"Heurystyka '{name}' nie zwróciła ruchu")


class TestHeuristicsRegistry(unittest.TestCase):

    def test_all_heuristics_registered(self):
        expected = {'aggressive', 'defensive', 'balanced', 'mobility', 'endgame', 'adaptive'}
        self.assertEqual(set(HEURISTICS.keys()), expected)

    def test_heuristics_callable(self):
        board = create_board(8, 8)
        for name, fn in HEURISTICS.items():
            with self.subTest(heuristic=name):
                result = fn(board, P1)
                self.assertIsInstance(result, float, f"{name} nie zwraca float")


if __name__ == '__main__':
    unittest.main(verbosity=2)
