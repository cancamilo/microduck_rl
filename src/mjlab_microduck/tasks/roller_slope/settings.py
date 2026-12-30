"""Tunable numbers of the RollerSlope task."""

import math
from dataclasses import dataclass

from mjlab_microduck.framework.task import TaskSettings
from mjlab_microduck.tasks.roller_slope.terrain import RAMP_DEG_MAX

Range = tuple[float, float]


@dataclass(frozen=True)
class RollerSlopeSettings(TaskSettings):
    # Géométrie du terrain plat+rampe+sortie.
    flat_length: float = 2.0
    ramp_length_range: Range = (3.0, 8.0)  # longueur horizontale de la rampe, tirée au hasard par tuile
    runout_length: float = 4.0  # plat de sortie en bas
    spawn_on_ramp: float = 0.3  # spawn ce nb de m sur la rampe (gravité -> roulement, pas de patinage)
    entry_velocity_x: Range = (0.25, 0.45)  # petit élan initial vers l'avant/descente (m/s)
    tile_size: Range = (15.0, 4.0)  # >= flat + ramp_max + runout (= 14) + marge
    spawn_yaw: Range = (0.0, 0.0)  # face à la descente (+x), fixe

    # Raideur au PLAY : None = aléatoire (comme à l'entraînement). Mettre une valeur
    # 0..1 pour forcer une pente précise (1.0 = la plus raide ~20°, 0.5 = moyenne).
    # Surchargeable sans éditer le code via la variable d'env SLOPE_PLAY_DIFFICULTY
    # (ex: SLOPE_PLAY_DIFFICULTY=1.0 uv run play ... ; "none"/"random" = aléatoire).
    play_difficulty: float | None = None

    max_iterations: int = 8_000

    # Terminaison « tombé dans le vide » : sous le plat de sortie le plus bas
    # (rampe la plus raide et la plus longue), avec marge => ne se déclenche jamais
    # pendant une descente normale, seulement si le robot quitte le solide.
    @property
    def void_floor(self) -> float:
        max_drop = self.ramp_length_range[1] * math.tan(math.radians(RAMP_DEG_MAX))
        return -max_drop - 0.5
