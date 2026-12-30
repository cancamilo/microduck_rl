"""Tunable numbers of the spin task.

For domain randomization and pushes, a range of None switches that one off.
"""

from dataclasses import dataclass

from mjlab_microduck.framework.task import TaskSettings
from mjlab_microduck.tasks.spin.rewards import SPIN_PERIOD

Range = tuple[float, float]


@dataclass(frozen=True)
class SpinSettings(TaskSettings):
    # La symétrie G/D transformerait un spin à gauche en spin à droite : interdit ici.
    symmetry: bool = False

    # period=4.0 = défaut de --ground-pick-period (rien à passer au runtime).
    period: float = SPIN_PERIOD

    # Le bouton peut être pressé à l'arrêt OU en roulement lent : la policy apprend
    # à tuer l'élan résiduel avant/pendant le lancement de la rotation.
    entry_velocity_x: Range = (0.0, 0.3)

    # DR — repris du roller env
    com_range: float | None = 0.003
    head_com_range: float | None = 0.003
    mass_inertia_range: Range | None = (0.95, 1.05)
    joint_friction_range: Range | None = (0.9, 1.1)
    armature_range: Range | None = (0.9, 1.1)
    wheel_friction: bool = True
    push_interval_s: Range = (3.0, 6.0)
    push_range: Range | None = (-0.2, 0.2)
    imu_misalignment_deg: float | None = 6.0
    encoder_bias_range: Range | None = (-0.015, 0.015)

    max_iterations: int = 8_000
