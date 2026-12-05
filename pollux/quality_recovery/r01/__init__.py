"""R01 prospective foreground representation recovery; no work on import.

R3 is a new scratch candidate. Closed D2/C2 artifacts and code remain immutable.
Actual source inspection, neural diagnostics and fit require their exact grants.
"""

OUTLINE_SHA256 = '94681bd139fb6e78e915781acca8f54466717e11d9773764eb2af5340b1cc861'
TERMS = ('RGB', 'ball_neighborhood', 'ball_core', 'player_core', 'opponent_core',
         'ball_context', 'player_context', 'opponent_context')
WEIGHTS = (1.0, 0.25, 1.0, 0.5, 0.5, 0.25, 0.25, 0.25)
CONTEXT_RADIUS = 2
OBJECTS = ('ball', 'player', 'opponent')
