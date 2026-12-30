"""Tunable numbers of the ground pick task.

For domain randomization and pushes, a range of None switches that one off.
"""

from dataclasses import dataclass

from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]


@dataclass(frozen=True)
class GroundPickSettings(TaskSettings):
    # ── Profil de phase SEGMENTÉ (durées indépendantes) ──────────────────────
    # Au lieu de la pondération sinusoïdale (qui couple descente/palier/remontée),
    # on gate les rewards par un profil à 4 segments : descente et remontée LENTES,
    # palier bas COURT, repos debout long.
    # Durées à period = 4 s :
    #   descente   [0, descent_end)        1.5 s  transition STAND->bas
    #   palier bas [descent_end, hold_end) 0.2 s  effleure (court)
    #   remontée   [hold_end, rise_end)    1.5 s  transition bas->STAND
    #   repos      [rise_end, 1)           0.8 s  debout
    # ⚠️ rise_end=0.80 > coupure φ=0.7 du script infer_policy : la remontée n'est
    # complète que si le slot joue jusqu'à φ~1.0 (toute la période). Vérifier la
    # fenêtre réelle du runtime.  ⚠️ --ground-pick-period au déploiement = 4.0.
    period: float = 4.0
    descent_end: float = 0.375
    hold_end: float = 0.425
    rise_end: float = 0.80

    # Symmetry — disabled for v1.5: SYMMETRY_CFG's _OBS_PERM is hardcoded for the
    # old 51D obs layout and breaks on the new 61D obs (which includes the
    # head_command/body_command padding). All v1.5 envs run with symmetry off
    # until SYMMETRY_CFG gets rewritten for the new obs structure.
    symmetry: bool = False

    # ── Domain randomisation (matched to the velocity env) ───────────────────
    # No joint damping, base orientation or neck offset randomization (neck
    # offset: the head is used for the task).
    com_range: float | None = 0.003  # ±3mm initial, ramped via curriculum
    head_com_range: float | None = 0.003  # ±3mm initial, ramped via curriculum
    kp_range: Range | None = None  # off, like velocity
    kd_range: Range | None = None
    mass_inertia_range: Range | None = (0.95, 1.05)
    joint_friction_range: Range | None = (0.9, 1.1)  # scales BAM friction budget per-env
    armature_range: Range | None = (0.9, 1.1)  # reflected rotor inertia (affects BAM)
    push_interval_s: Range = (3.0, 6.0)
    # geste quasi-statique -> pushes doux (±0.3 le faisait tomber même droit)
    push_range: Range | None = (-0.15, 0.15)
    # Play : intervalle espacé (2-4 s) pour juger le geste sur un comportement
    # réaliste, pas sous mitraille (0.5-1 s était un stress-test agressif qui
    # faisait "tomber même droit").
    play_push_interval_s: Range = (2.0, 4.0)
    imu_misalignment_deg: float | None = 6.0  # applied at obs level; match velocity (was 1.0)
    encoder_bias_range: Range | None = (-0.015, 0.015)  # actor obs sees joint_pos + per-env bias

    max_iterations: int = 20_000
