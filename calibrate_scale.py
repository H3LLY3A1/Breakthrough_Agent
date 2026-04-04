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

    print(f'Zbieram sample z gier vs {opponent_name} ({n_games} gier)...')
    for game in range(n_games):
        if game % 100 == 0:
            print(f'  gra {game}/{n_games}, sampli: {len(samples)}')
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
    mins  = [float('inf')] * cols
    maxs  = [float('-inf')] * cols

    for board, player in samples:
        vals = _raw_feature_vector(board, player)
        for i, v in enumerate(vals):
            sums[i]  += v
            sums2[i] += v * v
            if v < mins[i]: mins[i] = v
            if v > maxs[i]: maxs[i] = v

    print(f'  Lacznie sampli: {n}')
    print()
    print('  {:<15} {:>8} {:>8} {:>8} {:>8} {:>8}'.format('Cecha', 'mean', 'std', 'min', 'max', 'skala'))
    print('  ' + '-' * 65)

    scales = []
    for i in range(cols):
        mean = sums[i] / n
        std  = math.sqrt(max(0.0, sums2[i]/n - mean*mean))
        if std < 0.01:
            scale = 999999.0
            label = 'MARTWA'
        else:
            scale = round(std, 4)
            label = ''
        scales.append(scale)
        print('  {:<15} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.4f}  {}'.format(
            LEARNED_FEATURE_NAMES[i], mean, std, mins[i], maxs[i], scale, label))
    print()
    return scales


OPPONENTS = ['adaptive', 'corridor', 'balanced', 'aggressive']
all_scales = {}

for opp in OPPONENTS:
    all_scales[opp] = collect_scales(opp, n_games=1000)

# Podsumowanie
print('=' * 80)
print('PODSUMOWANIE WSZYSTKICH PRZECIWNIKOW:')
print('=' * 80)
header = '  {:<15}'.format('Cecha') + ''.join('{:>12}'.format(o) for o in OPPONENTS) + '{:>12}'.format('SREDNIA')
print(header)
print('  ' + '-' * (15 + 12 * len(OPPONENTS) + 12))

scales_avg = []
for i, name in enumerate(LEARNED_FEATURE_NAMES):
    vals = [all_scales[o][i] for o in OPPONENTS]
    live = [v for v in vals if v != 999999.0]
    if not live:
        avg = 999999.0
        row = '  {:<15}'.format(name) + ''.join('{:>12}'.format('MARTWA') for _ in vals) + '{:>12}'.format('MARTWA')
    else:
        avg = round(sum(live) / len(live), 4)
        row = '  {:<15}'.format(name)
        for v in vals:
            row += '{:>12}'.format('MARTWA') if v == 999999.0 else '{:>12.4f}'.format(v)
        row += '{:>12.4f}'.format(avg)
    scales_avg.append(avg)
    print(row)

print()

for opp in OPPONENTS:
    path = Path('algorithm') / f'learned_weights_{opp}.json'
    path.write_text(json.dumps({
        'feature_names':  list(LEARNED_FEATURE_NAMES),
        'feature_scales': all_scales[opp],
        'weights':        [2.5, 1.0, 3.0, 0.0, 0.5, 0.0]
    }, indent=2))
    print(f'Zapisano: learned_weights_{opp}.json')

path_avg = Path('algorithm/learned_weights_avg.json')
path_avg.write_text(json.dumps({
    'feature_names':  list(LEARNED_FEATURE_NAMES),
    'feature_scales': scales_avg,
    'weights':        [2.5, 1.0, 3.0, 0.0, 0.5, 0.0]
}, indent=2))
print('Zapisano: learned_weights_avg.json')
print()
print('Skopiuj wybrany plik jako learned_weights.json przed treningiem.')
print('Przyklad: Copy-Item algorithm/learned_weights_avg.json algorithm/learned_weights.json')