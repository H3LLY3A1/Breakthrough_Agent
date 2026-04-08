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
    'opp_advancement',
    'material',
    'runner_score',
    'opp_runner_score',
    'threat_safety',
    'structure',
    'centrality',
    'lane_control',
    'capture_asymmetry',
    'mobility_own',
    'mobility_opp',
    'forward_coverage_own',
)
# Typical std of each feature across real game positions (used as auto-calibration floor).
LEARNED_DEFAULT_FEATURE_SCALES = (8.0, 8.0, 4.0, 10.0, 10.0, 4.0, 4.0, 2.0, 8.0, 2.0, 10.0, 10.0, 10.0)
_learned_feature_scales: List[float] = list(LEARNED_DEFAULT_FEATURE_SCALES)
# Initial weights: positive for own features, negative for opponent features.
_learned_weights: List[float] = [2.5, -1.5, 1.0, 3.0, -4.0, 1.0, 0.5, 1.5, 1.5, 1.0, 2.0, -2.0, 1.0]
_learned_loaded = False

# Sign constraints for projected gradient descent.
# +1 = must stay >= 0,  -1 = must stay <= 0,  0 = unconstrained.
# These encode domain knowledge that cannot flip: e.g. own runner score is
# always good, opponent runner score is always bad.
LEARNED_WEIGHT_SIGNS = (
    +1,  # advancement        — own advancement is always good
    -1,  # opp_advancement    — opponent advancement is always bad
     0,  # material           — net piece diff, can be nuanced
    +1,  # runner_score       — own free runner is ALWAYS good (key fix)
    -1,  # opp_runner_score   — opponent free runner is ALWAYS bad
    +1,  # threat_safety      — having more capture threats is good
    +1,  # structure          — piece support is good
     0,  # centrality         — can genuinely be negative
    +1,  # lane_control       — own open lanes are good
    +1,  # capture_asymmetry  — quality captures are good
    +1,  # mobility_own       — more own moves is good
    -1,  # mobility_opp       — more opponent moves is bad
    +1,  # forward_coverage   — forward coverage is good
)


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _raw_feature_vector(board: List[List[str]], player: str) -> List[float]:
    opp = other(player)
    return [
        advancement(board, player),
        advancement(board, opp),
        material(board, player),
        runner_score(board, player),
        runner_score(board, opp),
        threat_safety(board, player),
        structure(board, player),
        centrality(board, player),
        lane_control(board, player),
        capture_asymmetry(board, player),
        mobility(board, player),
        mobility(board, opp),
        forward_coverage(board, player),
    ]


def _feature_vector(board: List[List[str]], player: str) -> List[float]:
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
    n = len(LEARNED_FEATURE_NAMES)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        w = data.get('weights')
        if isinstance(w, list):
            if len(w) == n:
                _learned_weights = [float(x) for x in w]
            elif len(w) < n:
                # Backward compatibility: pad with default initial weights
                defaults = [2.5, -1.5, 1.0, 3.0, -4.0, 1.0, 0.5, 1.5, 1.5, 1.0, 2.0, -2.0, 1.0]
                _learned_weights = [float(x) for x in w] + defaults[len(w):n]
        fs = data.get('feature_scales')
        if isinstance(fs, list):
            if len(fs) == n:
                set_learned_feature_scales([float(x) for x in fs])
            elif len(fs) < n:
                padded = [float(x) for x in fs] + list(LEARNED_DEFAULT_FEATURE_SCALES[len(fs):n])
                set_learned_feature_scales(padded)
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
    """One-step TD(0) update with projected gradient descent.

    After each weight update the weights are projected back onto the feasible
    set defined by LEARNED_WEIGHT_SIGNS:
      sign=+1  →  w >= 0   (feature is always beneficial)
      sign=-1  →  w <= 0   (feature is always harmful)
      sign= 0  →  unconstrained

    This prevents gradient instability from flipping e.g. runner_score
    negative even when correlated opponent features are also being learned.
    """
    if not _learned_loaded:
        load_learned_weights()

    v_now = td_eval(prev_board, player)
    v_next = 0.0 if terminal else td_eval(next_board, player)
    delta = reward + gamma * v_next - v_now
    f = _feature_vector(prev_board, player)

    for i in range(len(_learned_weights)):
        _learned_weights[i] += lr * delta * f[i]
        # Projected gradient: clamp to sign constraint.
        s = LEARNED_WEIGHT_SIGNS[i]
        if s == +1 and _learned_weights[i] < 0.0:
            _learned_weights[i] = 0.0
        elif s == -1 and _learned_weights[i] > 0.0:
            _learned_weights[i] = 0.0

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
    # return score * 14.0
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
    """Check whether the piece at (r, c) can reach its goal row without being intercepted.

    BUG FIX: The original code ignored opponent piece directionality. Opponents can only
    move *forward* (toward their own goal), so an opponent that is already behind the runner
    (in the runner's direction of travel) cannot reverse and intercept. We now only consider
    opponent pieces that are in front of or level with the runner (i.e. between the runner
    and the runner's goal row, inclusive), because only those pieces could physically
    reach a cell on the runner's path.

    For P1 (moves down, goal = rows-1): only P2 pieces at rows >= r can intercept.
    For P2 (moves up, goal = 0):        only P1 pieces at rows <= r can intercept.

    The interception condition uses Chebyshev distance from the opponent to the runner's
    goal cell (goal_r, c): if that distance <= dist_runner, the opponent can race there
    at least as fast as the runner.
    """
    rows = len(board)
    cols = len(board[0])
    opp  = other(player)

    dist_runner = (rows - 1 - r) if player == P1 else r
    goal_r      = (rows - 1)     if player == P1 else 0

    if dist_runner == 0:
        return True

    for or_ in range(rows):
        # Directional filter: skip opponent pieces that are already behind the runner.
        # P1 runner moves down (increasing r): only P2 at or_ >= r can intercept.
        # P2 runner moves up  (decreasing r): only P1 at or_ <= r can intercept.
        if player == P1 and or_ < r:
            continue
        if player != P1 and or_ > r:
            continue

        for oc in range(cols):
            if board[or_][oc] == opp:
                # Chebyshev distance from opponent to the runner's goal cell (goal_r, c).
                opp_dist = max(abs(or_ - goal_r), abs(oc - c))
                if opp_dist <= dist_runner:
                    return False   # opponent can reach goal cell at least as fast as runner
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
    # BUG FIX: was comparing player == 'P1' (string literal) instead of player == P1 (constant 'B').
    # That made goal_row always rows-1, giving wrong results for P2.
    rows = len(board)
    cols = len(board[0]) if rows else 0
    goal_r = rows - 1 if player == P1 else 0
    distance = 0.0

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == player:
                distance += abs(r - goal_r)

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
    """Ocena korytarzy: pionki z zablokowaną kolumną są mniej wartościowe."""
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
    """Phase-adaptive heuristic that selects a sub-heuristic based on board state.

    BUG FIX: The original loop interleaved player/opponent free-runner checks in a single
    pass, so the chosen sub-heuristic depended on the arbitrary scan order of cells rather
    than strategic priority. An opponent free runner is an *immediate* win threat and must
    be handled with h_defensive regardless of whether we also have a free runner.
    Priority order (highest to lowest):
      1. Opponent has a free runner  -> h_defensive (must block or race)
      2. We have a free runner       -> h_endgame   (push the winning piece)
      3. Phase-based fallback        -> balanced / aggressive / endgame
    """
    opp  = other(player)
    rows = len(board)
    cols = len(board[0])

    player_has_runner = False
    opp_has_runner    = False

    for r in range(rows):
        for c in range(cols):
            cell = board[r][c]
            if cell == player and not player_has_runner:
                if is_free_runner(board, r, c, player):
                    player_has_runner = True
            elif cell == opp and not opp_has_runner:
                if is_free_runner(board, r, c, opp):
                    opp_has_runner = True
            if player_has_runner and opp_has_runner:
                break
        if player_has_runner and opp_has_runner:
            break

    # Opponent free runner is the highest-priority threat.
    if opp_has_runner:
        return h_defensive(board, player)
    if player_has_runner:
        return h_endgame(board, player)

    total = count_pieces(board, player) + count_pieces(board, opp)
    if total > 24:
        return h_balanced(board, player)
    elif total > 12:
        return h_aggressive(board, player)
    else:
        return h_endgame(board, player)


def capture_asymmetry(board: List[List[str]], player: str) -> float:
    """Reward capturing advanced opponent pieces while trading less-advanced own pieces.

    A capture is 'good' when we take a piece that is farther advanced than the piece
    we lose. This component computes, for every threatened capture by *player*, the
    net advancement gain: opponent_adv - player_adv.  Positive means we gain tempo by
    removing a dangerous opponent piece with a less-advanced own piece.

    This addresses a gap in the existing heuristics: threat_safety counts the *number*
    of threats/captures but not their *quality*.  A capture that removes the opponent's
    most advanced piece is far more valuable than one that removes a back-rank piece.
    """
    rows = len(board)
    cols = len(board[0])
    opp  = other(player)
    dr   = direction(player)
    score = 0.0

    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell != player:
                continue
            nr = r + dr
            if not (0 <= nr < rows):
                continue
            # Our advancement (0 = start row, 1 = goal row)
            own_adv = r / (rows - 1) if player == P1 else (rows - 1 - r) / (rows - 1)
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < cols and board[nr][nc] == opp:
                    # Opponent's advancement toward *their* goal
                    opp_adv = (rows - 1 - nr) / (rows - 1) if player == P1 else nr / (rows - 1)
                    # Positive when opponent piece is more advanced than ours
                    score += (opp_adv - own_adv)

    return score


def lane_control(board: List[List[str]], player: str) -> float:
    """Reward controlling columns (lanes) that have no opponent blocker ahead.

    A 'clear lane' in column c means: no opponent piece occupies any cell in column c
    between the player's most advanced piece in that column and the goal row.  Each
    player piece in a clear lane scores proportional to its advancement, so both
    'owning the lane' and 'being advanced in it' are rewarded.

    This captures the strategic concept that advanced pieces in uncontested columns
    are far more dangerous than those with blockers directly ahead, complementing
    h_corridor which only applies a flat 0.5x penalty for any same-column opponent.
    """
    rows = len(board)
    cols = len(board[0])
    opp  = other(player)
    dr   = direction(player)
    score = 0.0

    for c in range(cols):
        # Collect all player pieces in this column, sorted from most advanced to least.
        pieces_in_col = []
        for r in range(rows):
            if board[r][c] == player:
                adv = r / (rows - 1) if player == P1 else (rows - 1 - r) / (rows - 1)
                pieces_in_col.append((adv, r))

        if not pieces_in_col:
            continue

        # Find the most advanced piece in this column.
        best_adv, best_r = max(pieces_in_col)

        # Check whether any opponent piece sits between best_r and the goal row.
        goal_r = (rows - 1) if player == P1 else 0
        lane_blocked = False
        r_iter = range(best_r + 1, rows) if player == P1 else range(best_r - 1, -1, -1)
        for nr in r_iter:
            if board[nr][c] == opp:
                lane_blocked = True
                break

        if not lane_blocked:
            # Reward each piece in the lane, scaled by its advancement.
            for adv, _ in pieces_in_col:
                score += adv * 2.0

    return score


def h_tempo(board: List[List[str]], player: str) -> float:
    """Race-and-urgency heuristic focused on winning the advancement contest.

    Strategic rationale: Breakthrough is fundamentally a race. When both sides have
    advanced pieces, the player who can move a piece to the goal row first wins.
    This heuristic explicitly models:
      - Our best runner's proximity to goal (weighted heavily)
      - Opponent's best runner's proximity (subtracted heavily)
      - Net material as a tiebreaker
      - Capture quality (capture_asymmetry): prioritise removing the opponent's
        most dangerous (most advanced) pieces

    Use case: mid-to-late game when advancement race dominates over positional play.
    Compared to h_endgame, this heuristic adds capture_asymmetry and lane_control
    to distinguish between runners that are truly free vs. those in contested lanes.
    """
    opp = other(player)
    return (
        6.0  * runner_score(board, player)
      - 6.0  * runner_score(board, opp)
      + 3.0  * advancement(board, player)
      - 2.5  * advancement(board, opp)
      + 2.0  * lane_control(board, player)
      - 1.5  * lane_control(board, opp)
      + 1.5  * capture_asymmetry(board, player)
      + 0.5  * material(board, player)
    )


def h_positional(board: List[List[str]], player: str) -> float:
    """Structure-and-control heuristic for the opening and early midgame.

    Strategic rationale: In the early game (many pieces, no free runners yet),
    positional factors determine who gains long-term advantage:
      - Central pieces have more capture options and are harder to sidestep.
      - Supported pieces (structure) are safe from diagonal captures.
      - Controlling open lanes (lane_control) prepares runners.
      - Modest advancement bonus keeps pieces moving forward.
      - Capturing quality (capture_asymmetry) rewards trading back-rank pieces for
        advanced opponent pieces even in the opening.

    This fills a gap: h_balanced uses centrality+structure but at low weights and
    mixes in runner_score which is near-zero early. h_positional commits fully to
    the opening-game strategic concepts.
    """
    opp = other(player)
    return (
        2.0  * advancement(board, player)
      - 1.0  * advancement(board, opp)
      + 2.5  * centrality(board, player)
      + 2.0  * structure(board, player)
      + 2.0  * lane_control(board, player)
      - 1.0  * lane_control(board, opp)
      + 1.5  * capture_asymmetry(board, player)
      + 1.5  * material(board, player)
      + 0.5  * threat_safety(board, player)
    )


def _corridor_bonus(board: List[List[str]], player: str) -> float:
    """Corridor-style evaluation: reward pieces close to goal in unblocked columns."""
    rows = len(board)
    cols = len(board[0])
    opp = other(player)
    score = 0.0
    for c_col in range(cols):
        for r_row in range(rows):
            if board[r_row][c_col] != player:
                continue
            dist = (rows - 1 - r_row) if player == P1 else r_row
            cost = 1.0 / (dist + 1)
            ahead = range(r_row + 1, rows) if player == P1 else range(r_row - 1, -1, -1)
            for nr in ahead:
                if board[nr][c_col] == opp:
                    cost *= 0.4
                    break
            score += cost
    return score


def h_learned(board: List[List[str]], player: str) -> float:
    """Phase-adaptive learned heuristic.

    Uses the TD-learned linear weights as a base, then adds phase-specific
    bonuses to handle situations that a single linear function cannot capture.
    """
    opp = other(player)
    rows = len(board)
    cols = len(board[0])

    # Base score from learned weights
    base = td_eval(board, player)

    # Detect free runners
    player_has_runner = False
    opp_has_runner = False
    best_player_runner_adv = 0.0
    best_opp_runner_adv = 0.0

    for r in range(rows):
        for c in range(cols):
            cell = board[r][c]
            if cell == player:
                if is_free_runner(board, r, c, player):
                    adv = r / (rows - 1) if player == P1 else (rows - 1 - r) / (rows - 1)
                    if adv > best_player_runner_adv:
                        best_player_runner_adv = adv
                    player_has_runner = True
            elif cell == opp:
                if is_free_runner(board, r, c, opp):
                    adv = (rows - 1 - r) / (rows - 1) if player == P1 else r / (rows - 1)
                    if adv > best_opp_runner_adv:
                        best_opp_runner_adv = adv
                    opp_has_runner = True

    # Phase-specific adjustments
    if opp_has_runner and not player_has_runner:
        base += 8.0 * material(board, player)
        base += 6.0 * structure(board, player)
        base -= 15.0 * best_opp_runner_adv
    elif player_has_runner:
        base += 20.0 * best_player_runner_adv
        if opp_has_runner:
            base -= 18.0 * best_opp_runner_adv

    # Corridor bonus
    base += 3.0 * _corridor_bonus(board, player)

    return base


def h_supreme(board: List[List[str]], player: str) -> float:
    """Best-available phase-adaptive heuristic.

    Priority logic:
      1. Opponent has free runner, we don't  -> h_defensive (must block/race)
      2. Both have free runners, or only we do -> h_tempo (runner race)
      3. No runners, early game (>20 pieces)  -> h_positional (structure/lanes)
      4. No runners, mid/late transition      -> interpolate positional and tempo
      5. No runners, endgame (<10 pieces)     -> h_tempo (advancement race)

    Uses the direction-corrected is_free_runner and the new lane_control /
    capture_asymmetry primitives via h_tempo and h_positional.
    """
    opp  = other(player)
    rows = len(board)
    cols = len(board[0])

    player_has_runner = False
    opp_has_runner    = False

    for r in range(rows):
        for c in range(cols):
            cell = board[r][c]
            if cell == player and not player_has_runner:
                if is_free_runner(board, r, c, player):
                    player_has_runner = True
            elif cell == opp and not opp_has_runner:
                if is_free_runner(board, r, c, opp):
                    opp_has_runner = True
            if player_has_runner and opp_has_runner:
                break
        if player_has_runner and opp_has_runner:
            break

    # Opponent free runner with no counter-runner: must defend/block.
    if opp_has_runner and not player_has_runner:
        return h_defensive(board, player)

    # Runner race (we have one, or both do): pure tempo.
    if player_has_runner or opp_has_runner:
        return h_tempo(board, player)

    # No free runners yet — phase-based selection.
    total = count_pieces(board, player) + count_pieces(board, opp)

    if total > 20:
        # Opening / early midgame: prioritise structure, lanes, centrality.
        return h_positional(board, player)

    if total > 10:
        # Transition: smoothly blend positional → tempo as pieces thin out.
        t = (total - 10) / 10.0          # 1.0 at total=20, 0.0 at total=10
        return t * h_positional(board, player) + (1.0 - t) * h_tempo(board, player)

    # Late endgame: everything is about who advances fastest.
    return h_tempo(board, player)


HEURISTICS: Dict[str, Callable] = {
    'aggressive':  h_aggressive,
    'defensive':   h_defensive,
    'balanced':    h_balanced,
    'mobility':    h_mobility,
    'endgame':     h_endgame,
    'corridor':    h_corridor,
    'adaptive':    h_adaptive,
    'tempo':       h_tempo,
    'positional':  h_positional,
    'supreme':     h_supreme,
    'learned':     h_learned,
}