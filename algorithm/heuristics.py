import json
import math
from pathlib import Path
from typing import Callable, Dict, List
from config import LOSE, WIN, P1, EPS, EMPTY, LASTMOVE
from core.rules import check_winner, direction, other
from core.moves import get_moves


LEARNED_WEIGHT_FILE = Path(__file__).with_name('learned_weights.json')
LEARNED_FEATURE_NAMES = (
    'advancement',
    'material',
    'runner_score',
    'threat_safety',
    'structure',
    'centrality',
)
LEARNED_DEFAULT_FEATURE_SCALES = (100.0, 16.0, 100.0, 32.0, 8.0, 16.0)
_learned_feature_scales: List[float] = list(LEARNED_DEFAULT_FEATURE_SCALES)
_learned_weights: List[float] = [2.5, 1.0, 3.0, 1.0, 0.5, 1.5]
_learned_loaded = False


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _raw_feature_vector(board: List[List[str]], player: str) -> List[float]:
    return [
        advancement(board, player),
        material(board, player),
        runner_score(board, player),
        threat_safety(board, player),
        structure(board, player),
        centrality(board, player),
    ]

 
def _feature_vector(board: List[List[str]], player: str) -> List[float]: # skalowanie cech surowych przez odpowiednie wartości skalujące, aby zapewnić, że różne cechy mają porównywalny wpływ na ocenę heurystyczną
    raw = _raw_feature_vector(board, player)
    return [v / s for v, s in zip(raw, _learned_feature_scales)]


def get_learned_feature_scales() -> List[float]:
    if not _learned_loaded:
        load_learned_weights()
    return _learned_feature_scales[:]


def set_learned_feature_scales(scales: List[float]) -> None:
    global _learned_feature_scales
    if len(scales) != len(LEARNED_FEATURE_NAMES):
        raise ValueError('Invalid number of scales.')
    _learned_feature_scales = [max(float(s), EPS) for s in scales]


def auto_calibrate_feature_scales(samples: List[tuple]) -> List[float]:
    if not samples:
        return get_learned_feature_scales()

    cols = len(LEARNED_FEATURE_NAMES)
    sums = [0.0] * cols
    sums2 = [0.0] * cols
    n = 0

    for board, player in samples:
        vals = _raw_feature_vector(board, player)
        for i, v in enumerate(vals):
            sums[i] += v
            sums2[i] += v * v
        n += 1

    scales: List[float] = []
    for i in range(cols):
        mean = sums[i] / n
        var = max(0.0, (sums2[i] / n) - mean * mean)
        std = math.sqrt(var)
        min_scale = LEARNED_DEFAULT_FEATURE_SCALES[i] * 0.05
        scales.append(max(std, min_scale, EPS))

    set_learned_feature_scales(scales)
    return get_learned_feature_scales()


def load_learned_weights(path: Path = LEARNED_WEIGHT_FILE) -> List[float]:
    global _learned_weights, _learned_loaded
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        w = data.get('weights')
        if isinstance(w, list) and len(w) == len(LEARNED_FEATURE_NAMES):
            _learned_weights = [float(x) for x in w]
        fs = data.get('feature_scales')
        if isinstance(fs, list) and len(fs) == len(LEARNED_FEATURE_NAMES):
            set_learned_feature_scales([float(x) for x in fs])
    except FileNotFoundError:
        pass
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        pass
    _learned_loaded = True
    return _learned_weights[:]


def save_learned_weights(path: Path = LEARNED_WEIGHT_FILE) -> None:
    payload = {
        'feature_names': list(LEARNED_FEATURE_NAMES),
        'feature_scales': _learned_feature_scales,
        'weights': _learned_weights,
    }
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def td_eval(board: List[List[str]], player: str) -> float:
    if not _learned_loaded:
        load_learned_weights()
    f = _feature_vector(board, player)
    return _dot(_learned_weights, f)


def td_update(prev_board: List[List[str]], next_board: List[List[str]],
              player: str, reward: float,
              terminal: bool = False,
              lr: float = 0.01,
              gamma: float = 0.95) -> float:
    if not _learned_loaded:
        load_learned_weights()

    v_now = td_eval(prev_board, player)
    v_next = 0.0 if terminal else td_eval(next_board, player)
    delta = reward + gamma * v_next - v_now
    f = _feature_vector(prev_board, player)

    for i in range(len(_learned_weights)):
        _learned_weights[i] += lr * delta * f[i]

    return delta


def evaluate(board: List[List[str]], player: str, heuristicf: Callable) -> float:
    winner = check_winner(board)
    if winner == player:
        return WIN
    if winner is not None:
        return LOSE
    return heuristicf(board, player)


def count_pieces(board: List[List[str]], player: str) -> int:
    return sum(cell == player for row in board for cell in row)

def advancement(board: List[List[str]], player: str) -> float: # advance pionkow na plaszy im dalej tym lepiej
    rows  = len(board)
    score = 0.0
    for r, row in enumerate(board):
        for cell in row:
            if cell == player:
                adv = r / (rows - 1) if player == P1 else (rows - 1 - r) / (rows - 1)
                score += adv * adv
    return score * 10.0

def material(board: List[List[str]], player: str) -> float: # liczba pionkow na planszy, im wiecej tym lepiej
    return float(count_pieces(board, player) - count_pieces(board, other(player)))

def centrality(board: List[List[str]], player: str) -> float:
    # wedlug jednego art warto miec duzo pionkow na srodku bo maja wicej ruchow
    cols   = len(board[0])
    center = (cols - 1) / 2.0
    score  = 0.0
    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell == player:
                score -= abs(c - center) / max(center, 1.0)
    return score


def threat_safety(board: List[List[str]], player: str) -> float:
    # sprawdzanie czy pionki sa zagrozone lub zagrażają przeciwnikowi, im więcej zagrożeń dla przeciwnika i mniej dla siebie tym lepiej
    rows = len(board)
    cols = len(board[0])
    opp  = other(player)
    dr_p = direction(player)
    dr_o = direction(opp)
    score = 0.0

    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            nr_p = r + dr_p
            nr_o = r + dr_o

            if cell == player and 0 <= nr_p < rows:
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < cols and board[nr_p][nc] == opp:
                        score += 1.0

            if cell == opp and 0 <= nr_o < rows:
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < cols and board[nr_o][nc] == player:
                        score -= 1.0

    return score

def is_free_runner(board: List[List[str]], r: int, c: int,
                    player: str) -> bool:
    # Sprawdza, czy pionek na (r, c) może bezpiecznie dotrzeć do celu bez bycia przechwyconym.
    rows = len(board)
    cols = len(board[0])
    opp  = other(player)

    dist_runner = (rows - 1 - r) if player == P1 else r
    goal_r      = (rows - 1)     if player == P1 else 0

    if dist_runner == 0: 
        return True  

    for or_ in range(rows):
        for oc in range(cols):
            if board[or_][oc] == opp:
                opp_dist = max(abs(or_ - goal_r), abs(oc - c)) 
                # opp_dist to minimalna liczba ruchów, jaką przeciwnik potrzebuje, aby dotrzeć do (r, c) i zbić pionka
                #bazuje na odlegosci Chebysheva, bo przeciwnik może poruszać się po przekątnej, więc liczy się maksymalna różnica w rzędach i kolumnach
                if opp_dist <= dist_runner: # jeśli przeciwnik może dotrzeć do (r, c) w czasie krótszym lub równym niż runner do celu, to runner nie jest bezpieczny
                    return False   # opp może przechwycić
    return True

def runner_score(board: List[List[str]], player: str) -> float:
    # Ocena dla pionka, który jest blisko celu i może tam dotrzeć bezpiecznie. Im bliżej celu i im bardziej "wolny" tym lepiej.
    rows  = len(board)
    cols  = len(board[0])
    best  = 0.0

    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell != player:
                continue
            adv = r / (rows - 1) if player == P1 else (rows - 1 - r) / (rows - 1)
            if adv < EPS:  # jeśli pionek jest bardzo daleko od celu, nie warto go oceniać jako runner
                continue
            multiplier = 5.0 if is_free_runner(board, r, c, player) else 1.0
            val = adv * multiplier
            if val > best:
                best = val

    return best * 20.0

def mobility(board: List[List[str]], player: str) -> float:
    return float(len(get_moves(board, player)))

def forward_coverage(board: List[List[str]], player: str) -> float:
    # sprawdzanie mozliwosci ruchu dla pionkow, im wiecej mozliwosci tym lepiej
    rows  = len(board)
    cols  = len(board[0])
    dr    = direction(player)
    opp   = other(player)
    score = 0.0

    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell != player:
                continue
            nr = r + dr
            if not (0 <= nr < rows):
                continue
            if board[nr][c] in (EMPTY, LASTMOVE):
                score += 2.0
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < cols:
                    t = board[nr][nc]
                    if t in (EMPTY, LASTMOVE) or t == opp:
                        score += 1.0
    return score



def structure(board: List[List[str]], player: str) -> float: 
    # sprawdzanie czy pionki sie wspieraja, czyli czy sa za soba, jesli tak to lepiej bo trudniej je zbic
    rows  = len(board)
    cols  = len(board[0])
    dr    = direction(player)
    score = 0.0

    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell == player:
                behind = r - dr
                if 0 <= behind < rows:
                    for dc in (-1, 1):
                        bc = c + dc
                        if 0 <= bc < cols and board[behind][bc] == player:
                            score += 0.5
                            break
    return score





def count_pieces_heuristic(board: List[List[str]], player: str) -> float: # Bazowa do testowania
    return float(count_pieces(board, player) - count_pieces(board, other(player)))

def distance_to_goal_heuristic(board: List[List[str]], player: str) -> float:
    rows = len(board)
    cols = len(board[0]) if rows else 0
    goal_row = rows - 1 if player == 'P1' else 0
    distance = 0.0

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == player:
                distance += abs(r - goal_row)

    return -distance


def h_aggressive(board: List[List[str]], player: str) -> float:
    opp = other(player)
    return (
        4.0 * advancement(board, player)
      - 1.5 * advancement(board, opp)
      + 3.0 * runner_score(board, player)
      - 2.5 * runner_score(board, opp)
      + 1.5 * threat_safety(board, player)
      + 0.5 * material(board, player)
      + 0.3 * forward_coverage(board, player)
    )


def h_defensive(board: List[List[str]], player: str) -> float:
    opp = other(player)
    return (
        3.5 * material(board, player)
      + 2.0 * advancement(board, player)
      - 2.0 * advancement(board, opp)
      + 2.5 * structure(board, player)
      + 1.5 * threat_safety(board, player)
      + 2.0 * runner_score(board, player)
      - 1.5 * runner_score(board, opp)
    )
 

def h_balanced(board: List[List[str]], player: str) -> float:
    opp = other(player)
    return (
        2.5 * advancement(board, player)
      - 1.0 * advancement(board, opp)
      + 3.0 * runner_score(board, player)
      - 2.0 * runner_score(board, opp)
      + 1.0 * material(board, player)
      + 1.5 * centrality(board, player)
      + 1.0 * threat_safety(board, player)
      + 0.5 * structure(board, player)
      + 0.3 * forward_coverage(board, player)
    )

def h_mobility(board: List[List[str]], player: str) -> float:
    opp = other(player)
    return (
        3.0 * mobility(board, player)
      - 2.0 * mobility(board, opp)
      + 3.0 * runner_score(board, player)
      + 2.0 * advancement(board, player)
      - 1.0 * advancement(board, opp)
      + 0.5 * material(board, player)
    )

def h_endgame(board: List[List[str]], player: str) -> float:
    opp = other(player)
    return (
       10.0 * runner_score(board, player)
      - 8.0 * runner_score(board, opp)
      + 3.0 * advancement(board, player)
      - 2.0 * advancement(board, opp)
      + 1.0 * threat_safety(board, player)
      + 0.3 * material(board, player)
    )


def h_corridor(board: List[List[str]], player: str) -> float: 
    # sprawdza, czy przeciwnik ma pionki w "korytarzu" czyli blisko celu, im mniej pionków przeciwnika w korytarzu tym lepiej
    rows = len(board)
    cols = len(board[0])
    opp = other(player)
    total = 0.0

    for r in range(rows):
        for c in range(cols):
            if board[r][c] != player:
                continue

            dist = (rows - 1 - r) if player == P1 else r
            cost = 1.0 / (dist + 1)

            ahead = range(r + 1, rows) if player == P1 else range(r - 1, -1, -1)
            for nr in ahead:
                if board[nr][c] == opp:
                    cost *= 0.5
                    break

            total += cost

    return total * 15.0

def h_adaptive(board: List[List[str]], player: str) -> float:
    # Wybiera heurystykę na podstawie sytuacji na planszy: jeśli mamy silnego runnera, skupiamy się na endgame; jeśli przeciwnik ma silnego runnera, stawiamy na defensywę; w innych przypadkach balansujemy.
    opp  = other(player)
    rows = len(board)
    cols = len(board[0])

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == player and is_free_runner(board, r, c, player):
                return h_endgame(board, player)
            if board[r][c] == opp and is_free_runner(board, r, c, opp):
                return h_defensive(board, player)

    total = count_pieces(board, player) + count_pieces(board, opp)
    if total > 24:
        return h_balanced(board, player)
    elif total > 12:
        return h_aggressive(board, player)
    else:
        return h_endgame(board, player)


def h_learned(board: List[List[str]], player: str) -> float:
    return td_eval(board, player)
    


HEURISTICS: Dict[str, Callable] = {
    'aggressive': h_aggressive,
    'defensive':  h_defensive,
    'balanced':   h_balanced,
    'mobility':   h_mobility,
    'endgame':    h_endgame,
    'corridor':   h_corridor,
    'adaptive':   h_adaptive,
    'learned':    h_learned,
}