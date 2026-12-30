"""Tunable numbers of the RollerStandUp task. Curricula are (iteration, value) stages.

Reward weights sit next to their tuning notes in task.py.
"""

from dataclasses import dataclass

from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]

# ── Indices de joints — les roues passives sont INTERCALÉES ───────────────────
# Indices des joints en VUE SERVO (layout.py, mouth en 9 depuis 2026-12) : les
# récompenses de pose (pose_target_match, pose_l1_penalty, standing_composite_score)
# indexent _servo_joint_pos, où les roues passive_* n'apparaissent pas. (Avant 2026-12
# ce fichier utilisait les indices bruts du modèle à roues — faux dans la vue servo.)
# WHEEL_JOINTS reste en indices BRUTS du modèle rollers (doc + test) :
#   0-4 jambe gauche, 5-6 passive_LF/LR_wheel, 7-10 cou/tête, 11 mouth,
#   12-16 jambe droite, 17-18 passive_RF/RR_wheel. Verrouillé par tests/test_roller_standup_cfg.py.
LEG_JOINTS = list(layout.LEGS)  # servo view, layout.py
NECK_JOINTS = list(layout.NECK)
WHEEL_JOINTS = [5, 6, 17, 18]


@dataclass(frozen=True)
class RollerStandUpSettings(TaskSettings):
    # ── Hauteurs de tronc (m) ─────────────────────────────────────────────────
    # Mesurées par cinématique exacte (minimum des sommets de maillage des géoms
    # collidantes, pose STAND, tronc ramené au contact) sur scene_rollers.xml :
    # debout 0.1407, repos à plat ventre 0.0752, repos à plat dos 0.0475.
    # Contrôle : le modèle SANS roues donne 0.1172 en cinématique contre STAND_Z=0.115
    # mesuré sous charge par standup → ~2 mm d'affaissement, appliqué ici aussi.
    # 0.138 tombe dans le reset_base z (0.1335–0.1435) déjà utilisé par l'env roller.
    stand_z: float = 0.138
    prone_z: float = 0.075

    episode_length_s: float = 6.0  # monter + stabiliser, comme standup

    # ── Override de play : forcer la proportion de départs SUR LE DOS ─────────
    # Au play, l'env est reconstruit à neuf : common_step_counter repart à 0, donc le
    # curriculum ground_state_mix applique son palier 0, où face_up_prob = 0. On ne
    # voit donc JAMAIS de départ sur le dos au play — or c'est le cas le plus dur,
    # celui qu'on veut inspecter à l'œil. La variable d'env le force.
    #   STANDUP_PLAY_FACE_UP=1.0  -> 100 % de départs sur le dos
    #   STANDUP_PLAY_FACE_UP=0.4  -> le mélange du dernier palier du curriculum
    #   non définie / "none" / "random" -> comportement par défaut (palier 0)
    # N'a d'effet QUE sur play=True. Même motif que SLOPE_PLAY_DIFFICULTY dans
    # roller_slope.
    play_face_up: float | None = None
    # Rapport ventre:debout du DERNIER palier du curriculum (0.40 / 0.20 = 2:1). Le
    # reste (1 - face_up) est réparti dans ce rapport, si bien que 0.4 reproduit
    # exactement le mélange de fin d'entraînement.
    play_face_down_share: float = 2.0 / 3.0

    # ── Curriculum des poses de départ ────────────────────────────────────────
    # (iteration, standing_prob, face_down_prob, face_up_prob) ; pas de bucket assis.
    ground_state_stages: tuple[tuple[int, float, float, float], ...] = (
        (0, 0.50, 0.50, 0.00),
        (600, 0.35, 0.45, 0.20),
        (1500, 0.25, 0.40, 0.35),
        (2500, 0.20, 0.40, 0.40),
    )
    # Friction de roulement INVERSÉE : freinées → libres (voir task.py).
    wheel_friction_stages: tuple[tuple[int, Range], ...] = (
        (0, (0.0500, 0.0500)),
        (1000, (0.0200, 0.0200)),
        (2000, (0.0080, 0.0080)),
        (3000, (0.0030, 0.0030)),
        (4000, (0.0015, 0.0015)),
    )
    # La rampe du standup, pas celle du roller (voir task.py).
    action_rate_weight: float = -0.6
    action_rate_stages: tuple[tuple[int, float], ...] = ((0, -0.4), (250, -0.8), (500, -1.0))
    # Poussées rampées, (iteration, plage x et y en m/s).
    push_stages: tuple[tuple[int, Range], ...] = (
        (0, (0.0, 0.0)),
        (500, (-0.08, 0.08)),
        (1000, (-0.2, 0.2)),
    )

    max_iterations: int = 15_000
