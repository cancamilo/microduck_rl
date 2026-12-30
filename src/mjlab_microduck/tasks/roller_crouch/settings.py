"""Tunable numbers of the roller crouch task.

For domain randomization and pushes, a range of None switches that one off.
"""

from dataclasses import dataclass, field

from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]

# Pose ACCROUPI cible (rad, par NOM d'articulation) — composée dans
# scripts/crouch_pose_editor.py. La reward interpole DEBOUT(HOME) <-> cette pose
# selon la phase. Résolution par nom -> robuste aux roues intercalées.
# Pose DEBOUT (départ/fin du trick). Défaut = HOME du sim (convention validée
# égale à la lecture robot). Remplace ces valeurs par une lecture read_pose.py
# du robot debout si tu veux une autre station debout.
# ⚠️ au déploiement, à la fin du trick le runtime rend la main à la policy roller
# qui repart de HOME — garde STAND_POSE proche de HOME pour un retour propre.
STAND_POSE = {
    # Lue sur le VRAI robot (read_pose.py) — station debout voulue pour le trick.
    "left_hip_yaw": -0.0476, "left_hip_roll": -0.0629, "left_hip_pitch": -0.2869,
    "left_knee": 0.9618, "left_ankle": 1.1674,
    "neck_pitch": 0.6029, "head_pitch": 0.543, "head_yaw": -0.069, "head_roll": -0.0414,
    "right_hip_yaw": -0.0337, "right_hip_roll": -0.0061, "right_hip_pitch": 0.1534,
    "right_knee": -0.9725, "right_ankle": -1.0646,
}

CROUCH_POSE = {
    # Lue sur le VRAI robot (Dynamixel XL330, read_pose.py) — pose tenable.
    "left_hip_yaw": -0.0184,
    "left_hip_roll": 0.0307,
    "left_hip_pitch": 1.4082,
    "left_knee": 1.5248,
    "left_ankle": -0.0675,
    "neck_pitch": 1.0937,
    "head_pitch": 1.2149,
    "head_yaw": -0.0184,
    "head_roll": -0.0368,
    "right_hip_yaw": 0.0184,
    "right_hip_roll": -0.0169,
    "right_hip_pitch": -1.4757,
    "right_knee": -1.5907,
    "right_ankle": 0.0568,
}


@dataclass(frozen=True)
class RollerCrouchSettings(TaskSettings):
    symmetry: bool = False

    # Timing du cycle (phase), 4 segments sur une période de 5 s :
    #   descente     [0, descent_end]        = 0.10*5 = 0.5 s  (se baisser)
    #   bas/accroupi [descent_end, hold_end] = 0.40*5 = 2.0 s  (glisse accroupie)
    #   remontée     [hold_end, rise_end]    = 0.10*5 = 0.5 s  (se lever)
    #   haut/debout  [rise_end, 1.0]         = 0.40*5 = 2.0 s  (repos debout)
    # NB: la période DOIT matcher --ground-pick-period au déploiement (5.0).
    period: float = 5.0
    descent_end: float = 0.10
    hold_end: float = 0.50
    rise_end: float = 0.60

    stand_pose: dict[str, float] = field(default_factory=lambda: dict(STAND_POSE))
    crouch_pose: dict[str, float] = field(default_factory=lambda: dict(CROUCH_POSE))
    crouch_pose_std: float = 0.4  # tolérance gaussienne par joint (rad)
    crouch_lean_pitch: float = 0.08  # léger penché avant pendant l'accroupi (rad ≈ 4.6°)

    entry_velocity_x: Range = (0.2, 0.5)  # m/s : le robot arrive en roulant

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
