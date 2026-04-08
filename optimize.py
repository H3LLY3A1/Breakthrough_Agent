"""
Aggressive optimization of learned weights.
Strategy: Set weights to match the best hand-crafted heuristics, then fine-tune.
"""
import json
import random
import copy
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from config import P1, P2, DEFAULT_ROWS, DEFAULT_COLS
from core.board import create_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from game import play_game
from algorithm.heuristics import (
    HEURISTICS, LEARNED_FEATURE_NAMES, LEARNED_DEFAULT_FEATURE_SCALES,
    load_learned_weights, save_learned_weights,
    set_learned_feature_scales, _learned_weights, _learned_feature_scales,
    LEARNED_WEIGHT_FILE,
)


def set_weights_and_scales(weights, scales):
    """Directly set the learned weights and scales."""
    import algorithm.heuristics as h
    h._learned_weights = list(weights)
    h._learned_feature_scales = list(scales)
    h._learned_loaded = True


def save_config(weights, scales, path=None):
    if path is None:
        path = LEARNED_WEIGHT_FILE
    payload = {
        'feature_names': list(LEARNED_FEATURE_NAMES),
        'feature_scales': list(scales),
        'weights': list(weights),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding='utf-8')


def quick_bench(games_per_matchup=10, depth=2, seed=42, opening_plies=4,
                opponents=None):
    """Quick benchmark returning {opponent: win_pct}."""
    if opponents is None:
        opponents = [h for h in HEURISTICS if h != 'learned']

    rng = random.Random(seed)
    results = {}

    for opp in opponents:
        wins = 0
        for i in range(games_per_matchup):
            game_seed = rng.randint(0, 2**31)
            game_rng = random.Random(game_seed)
            swap = (i % 2 == 1)
            h1 = opp if swap else 'learned'
            h2 = 'learned' if swap else opp

            board = create_board(DEFAULT_ROWS, DEFAULT_COLS)
            current = P1
            for _ in range(max(0, opening_plies)):
                w = check_winner(board)
                if w is not None:
                    break
                legal = get_moves(board, current)
                if not legal:
                    break
                board = apply_move(board, game_rng.choice(legal), current)
                current = other(current)

            _, rounds, winner, elapsed, _, visited = play_game(
                board, depth, h1, h2,
                use_ab=True, use_null_move=True,
                engine='negamax', verbose=False,
            )

            learned_won = (winner == P2) if swap else (winner == P1)
            if learned_won:
                wins += 1

        win_pct = 100.0 * wins / games_per_matchup
        results[opp] = win_pct

    return results


def print_results(results, label=""):
    if label:
        print(f"\n--- {label} ---")
    total_w = 0
    total_g = 0
    all_above = True
    for opp, pct in sorted(results.items()):
        marker = "OK" if pct >= 75.0 else "XX"
        print(f"  vs {opp:12s}: {pct:5.1f}% [{marker}]")
        total_w += pct
        total_g += 1
        if pct < 75.0:
            all_above = False
    avg = total_w / total_g if total_g > 0 else 0
    print(f"  AVERAGE: {avg:.1f}%  {'ALL >= 75%!' if all_above else ''}")
    return avg


def try_config(weights, scales, label, games=10, depth=2, opponents=None):
    set_weights_and_scales(weights, scales)
    results = quick_bench(games_per_matchup=games, depth=depth, opponents=opponents)
    avg = print_results(results, label)
    return results, avg


if __name__ == '__main__':
    # The learned features are:
    # 0: advancement(player)       - own advancement score
    # 1: opp_advancement           - opponent advancement (should be negative weight)
    # 2: material                  - net piece diff
    # 3: runner_score(player)      - own runner score (CRITICAL)
    # 4: opp_runner_score          - opponent runner (should be very negative)
    # 5: threat_safety             - capture threats balance
    # 6: structure                 - piece support
    # 7: centrality               - center control
    # 8: lane_control              - open lanes
    # 9: capture_asymmetry         - quality captures

    # Default scales
    scales = list(LEARNED_DEFAULT_FEATURE_SCALES)
    # (8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0)

    # ========================================================================
    # CONFIG 1: Supreme-inspired weights
    # h_supreme uses h_tempo in runner race and h_positional early.
    # h_tempo effective weights on raw features:
    #   adv(p)=3.0, adv(o)=-2.5, mat=0.5, runner(p)=6.0, runner(o)=-6.0,
    #   threat=0, struct=0, central=0, lane=2.0, capture=1.5
    # h_positional:
    #   adv(p)=2.0, adv(o)=-1.0, mat=1.5, runner(p)=0, runner(o)=0,
    #   threat=0.5, struct=2.0, central=2.5, lane=2.0, capture=1.5
    # Average (blended):
    #   adv(p)=2.5, adv(o)=-1.75, mat=1.0, runner(p)=3.0, runner(o)=-3.0,
    #   threat=0.25, struct=1.0, central=1.25, lane=2.0, capture=1.5
    #
    # To get effective_weight_on_raw = w_i, we need learned_weight = w_i * scale_i
    # ========================================================================

    configs = []

    # Config 1: Supreme-blend
    w1 = [
        2.5 * 8.0,    # advancement: 20.0
        -1.75 * 8.0,  # opp_advancement: -14.0
        1.0 * 4.0,    # material: 4.0
        3.0 * 10.0,   # runner_score: 30.0
        -3.0 * 10.0,  # opp_runner_score: -30.0
        0.25 * 4.0,   # threat_safety: 1.0
        1.0 * 4.0,    # structure: 4.0
        1.25 * 2.0,   # centrality: 2.5
        2.0 * 8.0,    # lane_control: 16.0
        1.5 * 2.0,    # capture_asymmetry: 3.0
    ]
    configs.append(("Supreme-blend", w1, scales))

    # Config 2: Tempo-heavy (for racing games)
    w2 = [
        3.0 * 8.0,    # 24
        -2.5 * 8.0,   # -20
        0.5 * 4.0,    # 2
        6.0 * 10.0,   # 60
        -6.0 * 10.0,  # -60
        1.0 * 4.0,    # 4
        0.5 * 4.0,    # 2
        0.0 * 2.0,    # 0
        2.0 * 8.0,    # 16
        1.5 * 2.0,    # 3
    ]
    configs.append(("Tempo-heavy", w2, scales))

    # Config 3: Aggressive-inspired
    w3 = [
        4.0 * 8.0,    # 32
        -1.5 * 8.0,   # -12
        0.5 * 4.0,    # 2
        3.0 * 10.0,   # 30
        -2.5 * 10.0,  # -25
        1.5 * 4.0,    # 6
        0.5 * 4.0,    # 2
        0.5 * 2.0,    # 1
        1.5 * 8.0,    # 12
        1.0 * 2.0,    # 2
    ]
    configs.append(("Aggressive-inspired", w3, scales))

    # Config 4: Balanced supreme with stronger runner emphasis
    w4 = [
        3.0 * 8.0,    # 24
        -2.0 * 8.0,   # -16
        1.5 * 4.0,    # 6
        5.0 * 10.0,   # 50
        -5.0 * 10.0,  # -50
        1.0 * 4.0,    # 4
        1.5 * 4.0,    # 6
        1.0 * 2.0,    # 2
        2.5 * 8.0,    # 20
        2.0 * 2.0,    # 4
    ]
    configs.append(("Balanced-runner", w4, scales))

    # Config 5: Defense-aware
    w5 = [
        2.0 * 8.0,    # 16
        -2.0 * 8.0,   # -16
        2.0 * 4.0,    # 8
        4.0 * 10.0,   # 40
        -5.0 * 10.0,  # -50
        1.5 * 4.0,    # 6
        2.0 * 4.0,    # 8
        1.0 * 2.0,    # 2
        2.0 * 8.0,    # 16
        1.5 * 2.0,    # 3
    ]
    configs.append(("Defense-aware", w5, scales))

    # Config 6: Runner-dominant (runners are everything in Breakthrough)
    w6 = [
        2.5 * 8.0,    # 20
        -2.5 * 8.0,   # -20
        0.8 * 4.0,    # 3.2
        8.0 * 10.0,   # 80
        -8.0 * 10.0,  # -80
        0.5 * 4.0,    # 2
        0.5 * 4.0,    # 2
        0.5 * 2.0,    # 1
        3.0 * 8.0,    # 24
        2.0 * 2.0,    # 4
    ]
    configs.append(("Runner-dominant", w6, scales))

    print("=" * 60)
    print("OPTIMIZATION: Testing handcrafted weight configurations")
    print("=" * 60)

    best_avg = 0
    best_config = None
    best_weights = None

    for label, weights, sc in configs:
        results, avg = try_config(weights, sc, label, games=10, depth=2)
        if avg > best_avg:
            best_avg = avg
            best_config = label
            best_weights = weights

    print(f"\n{'='*60}")
    print(f"BEST CONFIG: {best_config} with avg {best_avg:.1f}%")
    print(f"Weights: {best_weights}")
    print(f"{'='*60}")

    # Now do a deeper benchmark on the best config
    print(f"\nRunning deeper benchmark on {best_config} (20 games, depth 3)...")
    set_weights_and_scales(best_weights, scales)
    results = quick_bench(games_per_matchup=20, depth=3, seed=123)
    avg = print_results(results, f"DEEP: {best_config}")

    # Save the best
    save_config(best_weights, scales)
    print(f"\nSaved best config to {LEARNED_WEIGHT_FILE}")
