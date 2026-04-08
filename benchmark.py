import argparse
import random
from dataclasses import dataclass

from config import DEFAULT_COLS, DEFAULT_DEPTH, DEFAULT_ROWS, P1, P2
from core.board import create_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from game import play_game


@dataclass
class Stats:
    games: int = 0
    p1_wins: int = 0
    p2_wins: int = 0
    total_rounds: int = 0
    total_time: float = 0.0
    total_nodes: int = 0


def run_benchmark(
    games: int,
    depth: int,
    engine: str,
    use_ab: bool,
    use_null_move: bool,
    h_a: str,
    h_b: str,
    rows: int,
    cols: int,
    opening_random_plies: int,
    seed: int,
) -> None:
    stats = Stats()
    wins_by_heur = {h_a: 0, h_b: 0}
    rng = random.Random(seed)

    for i in range(games):
        swap = (i % 2 == 1)
        h1 = h_b if swap else h_a
        h2 = h_a if swap else h_b

        board = create_board(rows, cols)
        current = P1
        for _ in range(max(0, opening_random_plies)):
            winner = check_winner(board)
            if winner is not None:
                break
            legal = get_moves(board, current)
            if not legal:
                break
            board = apply_move(board, rng.choice(legal), current)
            current = other(current)

        _, rounds, winner, elapsed, _, visited = play_game(
            board,
            depth,
            h1,
            h2,
            use_ab=use_ab,
            use_null_move=use_null_move,
            engine=engine,
            verbose=False,
        )

        stats.games += 1
        stats.total_rounds += rounds
        stats.total_time += elapsed
        stats.total_nodes += visited

        if winner == P1:
            stats.p1_wins += 1
            wins_by_heur[h1] += 1
        elif winner == P2:
            stats.p2_wins += 1
            wins_by_heur[h2] += 1

        print(
            f"Game {i + 1:3d}/{games} | "
            f"B={h1:<9} W={h2:<9} | "
            f"Winner={winner} | rounds={rounds} | "
            f"nodes={visited} | time={elapsed:.3f}s"
        )

    avg_rounds = stats.total_rounds / max(stats.games, 1)
    avg_time = stats.total_time / max(stats.games, 1)
    avg_nodes = stats.total_nodes / max(stats.games, 1)

    print("\n" + "=" * 72)
    print("BENCHMARK SUMMARY")
    print("=" * 72)
    print(f"Games: {stats.games}")
    print(f"Engine: {engine} | alpha-beta: {use_ab} | null-move: {use_null_move}")
    print(f"Depth: {depth} | Board: {rows}x{cols}")
    print(f"Opening random plies: {opening_random_plies} | seed: {seed}")
    print("-")
    print(f"P1 wins: {stats.p1_wins} ({100.0 * stats.p1_wins / max(stats.games, 1):.1f}%)")
    print(f"P2 wins: {stats.p2_wins} ({100.0 * stats.p2_wins / max(stats.games, 1):.1f}%)")
    print("-")
    print(f"{h_a} wins: {wins_by_heur[h_a]} ({100.0 * wins_by_heur[h_a] / max(stats.games, 1):.1f}%)")
    print(f"{h_b} wins: {wins_by_heur[h_b]} ({100.0 * wins_by_heur[h_b] / max(stats.games, 1):.1f}%)")
    print("-")
    print(f"Avg rounds: {avg_rounds:.2f}")
    print(f"Avg nodes:  {avg_nodes:.0f}")
    print(f"Avg time:   {avg_time:.3f}s")
    if stats.total_time > 0:
        print(f"Nodes/sec:  {stats.total_nodes / stats.total_time:.0f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='benchmark',
    )
    p.add_argument('--games', type=int, default=20)
    p.add_argument('--depth', type=int, default=DEFAULT_DEPTH)
    p.add_argument('--engine', choices=['minmax', 'negamax', 'pvs'], default='negamax')
    p.add_argument('--hA', default='learned', help='Heuristic A name')
    p.add_argument('--hB', default='adaptive', help='Heuristic B name')
    p.add_argument('--no-ab', action='store_true')
    p.add_argument('--no-null-move', action='store_true')
    p.add_argument('--rows', type=int, default=DEFAULT_ROWS)
    p.add_argument('--cols', type=int, default=DEFAULT_COLS)
    p.add_argument('--opening-random-plies', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    run_benchmark(
        games=args.games,
        depth=args.depth,
        engine=args.engine,
        use_ab=not args.no_ab,
        use_null_move=not args.no_null_move,
        h_a=args.hA,
        h_b=args.hB,
        rows=args.rows,
        cols=args.cols,
        opening_random_plies=args.opening_random_plies,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
