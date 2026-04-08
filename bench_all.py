"""Benchmark learned heuristic against ALL other heuristics."""
import argparse
import sys
import json
import random
from config import P1, P2, DEFAULT_ROWS, DEFAULT_COLS
from core.board import create_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from game import play_game
from algorithm.heuristics import HEURISTICS, load_learned_weights


def bench_all(games_per_matchup=20, depth=4, engine='negamax', seed=42,
              opening_plies=4, target_heuristic='learned'):
    load_learned_weights()
    opponents = [h for h in HEURISTICS if h != target_heuristic]
    results = {}
    rng = random.Random(seed)

    for opp in opponents:
        wins = 0
        losses = 0
        for i in range(games_per_matchup):
            game_seed = rng.randint(0, 2**31)
            game_rng = random.Random(game_seed)
            swap = (i % 2 == 1)
            h1 = opp if swap else target_heuristic
            h2 = target_heuristic if swap else opp

            board = create_board(DEFAULT_ROWS, DEFAULT_COLS)
            current = P1
            for _ in range(max(0, opening_plies)):
                winner = check_winner(board)
                if winner is not None:
                    break
                legal = get_moves(board, current)
                if not legal:
                    break
                board = apply_move(board, game_rng.choice(legal), current)
                current = other(current)

            _, rounds, winner, elapsed, _, visited = play_game(
                board, depth, h1, h2,
                use_ab=True, use_null_move=True,
                engine=engine, verbose=False,
            )

            # Determine if learned won
            if swap:
                learned_won = (winner == P2)
            else:
                learned_won = (winner == P1)

            if learned_won:
                wins += 1
            else:
                losses += 1

        win_pct = 100.0 * wins / games_per_matchup
        results[opp] = {'wins': wins, 'losses': losses, 'win_pct': win_pct}
        print(f"  vs {opp:12s}: {wins:3d}/{games_per_matchup} = {win_pct:5.1f}%")

    # Summary
    total_wins = sum(r['wins'] for r in results.values())
    total_games = sum(r['wins'] + r['losses'] for r in results.values())
    overall = 100.0 * total_wins / total_games if total_games > 0 else 0.0
    print(f"\n  OVERALL: {total_wins}/{total_games} = {overall:.1f}%")

    # Check 75% target
    below_target = [opp for opp, r in results.items() if r['win_pct'] < 75.0]
    if below_target:
        print(f"\n  BELOW 75% TARGET: {', '.join(below_target)}")
    else:
        print(f"\n  ALL HEURISTICS ABOVE 75% TARGET!")

    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--games', type=int, default=20)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--engine', default='negamax')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--opening-plies', type=int, default=4)
    args = p.parse_args()

    print("=" * 60)
    print("BENCHMARK: learned vs ALL heuristics")
    print("=" * 60)
    bench_all(
        games_per_matchup=args.games,
        depth=args.depth,
        engine=args.engine,
        seed=args.seed,
        opening_plies=args.opening_plies,
    )
