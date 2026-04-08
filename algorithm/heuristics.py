from typing import Callable, Dict, List
from config import LOSE, WIN, P1, EPS, EMPTY, LASTMOVE
from core.rules import check_winner, direction, other
from core.moves import get_moves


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