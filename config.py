
DEFAULT_DEPTH   = 4
DEFAULT_ROWS    = 8
DEFAULT_COLS    = 8
DEFAULT_H1      = 'adaptive'
DEFAULT_H2      = 'adaptive'
P1     = 'B'   
P2     = 'W' 
EMPTY  = '_'   
LASTMOVE   = 'o' 


TERMINAL_SCORE = 1_000_000.0
WIN = TERMINAL_SCORE
LOSE = -TERMINAL_SCORE
# WIN = float('inf')
# LOSE = -float('inf')
INF = float('inf')
EPS = 1e-9


TT_EXACT = 0   
TT_LOWER = 1   
TT_UPPER = 2  


NULL_REDUCTION = 1 # i think i is better to have a smaller reduction, because breakthrough has a relatively small branching factor, and we don't want to miss too many good moves by doing a large reduction
NULL_ENDGAME_PIECES = 12