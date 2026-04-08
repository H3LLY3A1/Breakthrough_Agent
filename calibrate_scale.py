import random, json, math
from pathlib import Path
from config import P1
from core.board import create_board, copy_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from algorithm.heuristics import HEURISTICS, _raw_feature_vector, LEARNED_FEATURE_NAMES
from algorithm import negamax


def collect_scales(opponent_name, n_games=1000, depth=2, seed=42):
    random.seed(seed)
    hfn = HEURISTICS[opponent_name]
    samples = []

    for game in range(n_games):
        board = create_board()
        current = P1
        for _ in range(random.randint(4, 6)):
            if check_winner(board): break
            moves = get_moves(board, current)
            if not moves: break
            board = apply_move(board, random.choice(moves), current)
            current = other(current)
        for step in range(80):
            if check_winner(board): break
            moves = get_moves(board, current)
            if not moves: break
            move = negamax.choose_move(board, depth, current, hfn)
            if move is None: break
            samples.append((copy_board(board), current))
            board = apply_move(board, move, current)
            current = other(current)

    n = len(samples)
    cols = len(LEARNED_FEATURE_NAMES)
    sums  = [0.0] * cols
    sums2 = [0.0] * cols

    for board, player in samples:
        vals = _raw_feature_vector(board, player)
        for i, v in enumerate(vals):
            sums[i]  += v
            sums2[i] += v * v

    scales = []
    for i in range(cols):
        mean = sums[i] / n
        std  = math.sqrt(max(0.0, sums2[i]/n - mean*mean))
        if std < 0.01:
            scale = 999999.0
        else:
            scale = round(std, 4)
        scales.append(scale)

    return scales


OPPONENTS = ['adaptive', 'corridor', 'balanced', 'aggressive']
all_scales = {}

for opp in OPPONENTS:
    all_scales[opp] = collect_scales(opp, n_games=1000)

scales_avg = []
for i, name in enumerate(LEARNED_FEATURE_NAMES):
    vals = [all_scales[o][i] for o in OPPONENTS]
    live = [v for v in vals if v != 999999.0]
    if not live:
        avg = 999999.0
    else:
        avg = round(sum(live) / len(live), 4)
    scales_avg.append(avg)

for opp in OPPONENTS:
    path = Path('algorithm') / f'learned_weights_{opp}.json'
    path.write_text(json.dumps({
        'feature_names':  list(LEARNED_FEATURE_NAMES),
        'feature_scales': all_scales[opp],
        'weights':        [2.5, 1.0, 3.0, 0.0, 0.5, 0.0]
    }, indent=2))

path_avg = Path('algorithm/learned_weights_avg.json')
path_avg.write_text(json.dumps({
    'feature_names':  list(LEARNED_FEATURE_NAMES),
    'feature_scales': scales_avg,
    'weights':        [2.5, 1.0, 3.0, 0.0, 0.5, 0.0]
}, indent=2))
print('FINISHED')