"""Sweep multiple weight configurations and benchmark each."""
import json
import random
import sys
from pathlib import Path
from config import P1, P2, DEFAULT_ROWS, DEFAULT_COLS
from core.board import create_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from game import play_game
from algorithm.heuristics import (
    HEURISTICS, load_learned_weights, save_learned_weights,
    _learned_weights, _learned_feature_scales, set_learned_feature_scales,
    LEARNED_WEIGHT_FILE, LEARNED_FEATURE_NAMES,
)
import algorithm.heuristics as hmod

OPPONENTS = [k for k in HEURISTICS if k != 'learned']
GAMES_PER = 20
DEPTH = 2
OPENING_PLIES = 4
SEED = 42

WEIGHT_FILE = Path(__file__).parent / 'algorithm' / 'learned_weights.json'

CONFIGS = {
    'baseline': {
        'weights': [32.0, -12.0, 2.0, 30.0, -25.0, 6.0, 2.0, 1.0, 12.0, 2.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'tempo_like': {
        'weights': [24.0, -20.0, 2.0, 60.0, -60.0, 6.0, 2.0, 1.0, 16.0, 6.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'mat_heavy': {
        'weights': [25.0, -15.0, 16.0, 30.0, -30.0, 12.0, 10.0, 4.0, 12.0, 6.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'defensive_like': {
        'weights': [16.0, -16.0, 14.0, 20.0, -15.0, 6.0, 10.0, 2.0, 8.0, 4.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'runner_extreme': {
        'weights': [40.0, -20.0, 4.0, 100.0, -100.0, 8.0, 4.0, 2.0, 20.0, 8.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'all_rounder': {
        'weights': [30.0, -18.0, 10.0, 40.0, -40.0, 10.0, 8.0, 4.0, 16.0, 6.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'mobility_counter': {
        'weights': [20.0, -20.0, 8.0, 30.0, -30.0, 16.0, 8.0, 6.0, 20.0, 10.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
    'corridor_counter': {
        'weights': [30.0, -15.0, 12.0, 40.0, -30.0, 10.0, 6.0, 2.0, 24.0, 8.0],
        'scales':  [8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0],
    },
}


def set_weights(weights, scales):
    for i in range(len(weights)):
        hmod._learned_weights[i] = weights[i]
    set_learned_feature_scales(scales)


def benchmark_current(games_per=GAMES_PER, depth=DEPTH, seed=SEED):
    rng = random.Random(seed)
    results = {}
    for opp in OPPONENTS:
        wins = 0
        for i in range(games_per):
            game_seed = rng.randint(0, 2**31)
            game_rng = random.Random(game_seed)
            swap = (i % 2 == 1)
            h1 = opp if swap else 'learned'
            h2 = 'learned' if swap else opp
            board = create_board()
            current = P1
            for _ in range(OPENING_PLIES):
                w = check_winner(board)
                if w: break
                legal = get_moves(board, current)
                if not legal: break
                board = apply_move(board, game_rng.choice(legal), current)
                current = other(current)
            _, rounds, winner, elapsed, _, visited = play_game(
                board, depth, h1, h2, use_ab=True, use_null_move=True,
                engine='negamax', verbose=False)
            learned_side = P1 if not swap else P2
            if winner == learned_side:
                wins += 1
        pct = 100.0 * wins / games_per
        results[opp] = pct
    return results


def main():
    load_learned_weights()

    all_results = {}
    for name, cfg in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"Config: {name}")
        eff = [f'{w/s:.2f}' for w, s in zip(cfg['weights'], cfg['scales'])]
        print(f"Effective weights: {eff}")
        print(f"{'='*60}")

        set_weights(cfg['weights'], cfg['scales'])
        results = benchmark_current()

        total_w = sum(1 for p in results.values() if p >= 75)
        min_pct = min(results.values())
        avg_pct = sum(results.values()) / len(results)

        for opp, pct in sorted(results.items(), key=lambda x: x[1]):
            marker = "OK" if pct >= 75 else "FAIL"
            print(f"  vs {opp:12s}: {pct:5.1f}%  [{marker}]")

        print(f"\n  Min: {min_pct:.1f}% | Avg: {avg_pct:.1f}% | >= 75%: {total_w}/{len(results)}")
        all_results[name] = {'results': results, 'avg': avg_pct, 'min': min_pct, 'pass_count': total_w}

    # Final summary
    print(f"\n\n{'='*80}")
    print("FINAL RANKING")
    print(f"{'='*80}")
    for name, data in sorted(all_results.items(), key=lambda x: (-x[1]['min'], -x[1]['avg'])):
        print(f"  {name:20s}: min={data['min']:5.1f}% avg={data['avg']:5.1f}% pass={data['pass_count']}/{len(OPPONENTS)}")


if __name__ == '__main__':
    main()
