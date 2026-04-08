"""
Tryby uruchomienia:
  (brak flag)    – Wersja podstawowa: pełna gra AI vs AI
  --match        – Wersja rozszerzona: mecz dwóch agentów (różne heurystyki)
  --extended     – Wersja rozszerzona: agent pipe (stdin→stdout)

Przykłady:
  python main.py -d 4
  python main.py -d 5 -h1 aggressive -h2 defensive
  python main.py --match -h1 aggressive -h2 defensive -d 4 -v
  python main.py --extended --player B -d 4 -h1 adaptive
  python main.py -d 3 --no-ab
    python main.py -d 5 --engine negamax --no-null-move
  python main.py -d 5 --engine pvs -h1 supreme -h2 supreme
  python main.py -d 4 < plansza.txt


HEURYSTYKI:
  aggressive  H1: Agresywna – priorytet zaawansowania i bić
  defensive   H2: Defensywna – priorytet ochrony pionków i struktury
  balanced    H3: Zbalansowana – równowaga wszystkich aspektów
  mobility    H4: Mobilnościowa – maksymalizuj liczbę dostępnych ruchów
  endgame     H5: Końcówki – wygraj za wszelką cenę (runner)
    corridor    H6: Korytarza – analiza blokad kolumnowych
    adaptive    H7: Adaptacyjna – automatycznie przełącza strategię
    learned     H8: Learned TD – wagi uczone przez self-play
"""

import sys
import argparse
from typing import List, Tuple

from config import DEFAULT_DEPTH, DEFAULT_ROWS, DEFAULT_COLS, DEFAULT_H1, DEFAULT_H2, P1, P2
from core.board import create_board, read_board, pretty_print, board_to_str
from algorithm.heuristics import HEURISTICS

Move = Tuple[int, int, int, int]
TurnLog = Tuple[int, str, Move, float, List[List[str]]]

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='breakthrough',
        description='Breakthrough AI – Minimax + Alpha-Beta Pruning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('-d', '--depth', type=int, default=DEFAULT_DEPTH)
    parser.add_argument('--engine', choices=['minmax', 'negamax', 'pvs'], default='pvs')
    parser.add_argument('-h1', '--heuristic1', default=DEFAULT_H1, choices=HEURISTICS.keys(), metavar='HEURYSTYKA')
    parser.add_argument('-h2', '--heuristic2', default=DEFAULT_H2, choices=HEURISTICS.keys(), metavar='HEURYSTYKA')
    parser.add_argument('--no-ab', action='store_true')
    parser.add_argument('--no-null-move', action='store_true')
    parser.add_argument('--rows', type=int, default=DEFAULT_ROWS)
    parser.add_argument('--cols', type=int, default=DEFAULT_COLS)
    parser.add_argument('-v', '--verbose', action='store_true')
    
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extended', action='store_true')
    mode.add_argument('--match', action='store_true')
    parser.add_argument('--player', choices=[P1, P2], default=P1)

    return parser


def _load_board(args) -> list:
    if not sys.stdin.isatty():
        lines = sys.stdin.readlines()
        board = read_board(lines)
        if board:
            return board
    return create_board(args.rows, args.cols)


def _print_turn_logs(logs: List[TurnLog], h1_name: str, h2_name: str) -> None:
    for turn, mover, move, dt, board_after in logs:
        r0, c0, r1, c1 = move
        h_name = h1_name if mover == P1 else h2_name
        print(f"Tura {turn:3d} │ {mover} ({h_name}): ({r0},{c0})→({r1},{c1}) │ {dt:.3f}s",
              file=sys.stderr)
        pretty_print(board_after, file=sys.stderr)


def _print_stats(elapsed: float, visited: int) -> None:
    print(f"\nOdwiedzone węzły: {visited}", file=sys.stderr)
    print(f"Czas działania:   {elapsed:.4f} s", file=sys.stderr)
    if elapsed > 0:
        print(f"Węzły/sekunda:    {visited / elapsed:.0f}", file=sys.stderr)


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()
    use_ab = not args.no_ab
    use_null_move = not args.no_null_move

    if args.extended:
        from agents.agent import extended_agent
        hfn_name = args.heuristic1 if args.player == P1 else args.heuristic2
        extended_agent(args.depth, args.player, hfn_name, use_ab, args.engine, use_null_move)
        return

    board = _load_board(args)

    if args.match:
        from game import play_match
        final_board, rounds, winner, elapsed, logs, visited = play_match(
            board, args.depth, args.heuristic1, args.heuristic2,
            use_ab=use_ab, use_null_move=use_null_move,
            engine=args.engine, verbose=args.verbose,
        )

        print("=" * 60)
        print(f"MECZ: B({args.heuristic1}) vs W({args.heuristic2}) | depth={args.depth}")
        print(f"Engine: {args.engine}")
        print(f"Alpha-Beta: {'TAK' if use_ab else 'NIE'}")
        if args.engine == 'negamax':
            print(f"Null Move Pruning: {'TAK' if use_null_move else 'NIE'}")
        print("=" * 60)

        if args.verbose:
            _print_turn_logs(logs, args.heuristic1, args.heuristic2)

        print(board_to_str(final_board))
        w_str = (f"Gracz 1 (B, {args.heuristic1})"
                 if winner == P1 else f"Gracz 2 (W, {args.heuristic2})")
        print(f"Rundy: {rounds} | Zwycięzca: {w_str}")
        _print_stats(elapsed, visited)
        return

    from game import play_game
    final_board, rounds, winner, elapsed, logs, visited = play_game(
        board, args.depth,
        args.heuristic1, args.heuristic2,
        use_ab=use_ab, use_null_move=use_null_move,
        engine=args.engine, verbose=args.verbose,
    )

    if args.verbose:
        _print_turn_logs(logs, args.heuristic1, args.heuristic2)

    print(board_to_str(final_board))
    w_str = (f"Gracz 1 (B, {args.heuristic1})"
             if winner == P1 else f"Gracz 2 (W, {args.heuristic2})")
    print(f"Rundy: {rounds} | Zwycięzca: {w_str}")
    _print_stats(elapsed, visited)


if __name__ == '__main__':
    main()
