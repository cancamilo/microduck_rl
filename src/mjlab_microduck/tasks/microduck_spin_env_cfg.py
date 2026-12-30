"""Microduck SPIN task — rotation rapide sur place, sur rollers.

Geste cyclique déclenché au bouton A via le slot --ground-pick du runtime :
~1 tour anti-horaire à ~3 rad/s puis arrêt propre debout.

Hybride :
  - physique / robot roller  ← microduck_velocity_rollers_env_cfg.py
  - machinerie phase cyclique ← microduck_roller_crouch_env_cfg.py
    (commande GroundPickPhaseCommand : [cos(2πφ), sin(2πφ), 0], période 4 s)

Différence de fond avec le crouch : la phase pilote une VITESSE DE LACET cible
(objectif de résultat) et non une pose articulaire. Deux amorces décroissantes
poussent vers le roulement différentiel — le seul mécanisme physique certain sur
4 roues passives : patin gauche vers l'arrière, patin droit vers l'avant.

Obs 61D unifié → interchangeable au runtime avec roller / ground_pick / crouch.
Voir docs/superpowers/specs/2026-08-04-spin-env-design.md.
"""


# La symétrie G/D transformerait un spin à gauche en spin à droite : interdit ici.
ENABLE_SYMMETRY = False

# DR — repris du roller env
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_WHEEL_FRICTION_RANDOMIZATION  = True
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

COM_RANDOMIZATION_RANGE          = 0.003
HEAD_COM_RANDOMIZATION_RANGE     = 0.003
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE     = (0.9, 1.1)
VELOCITY_PUSH_INTERVAL_S         = (3.0, 6.0)
VELOCITY_PUSH_RANGE              = (-0.2, 0.2)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0
ENCODER_BIAS_RANGE               = (-0.015, 0.015)

# Le bouton peut être pressé à l'arrêt OU en roulement lent : la policy apprend
# à tuer l'élan résiduel avant/pendant le lancement de la rotation.
ENTRY_VELOCITY_X = (0.0, 0.3)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.framework.features.actuator import add_action_history_reset
from mjlab_microduck.framework.features.domain_randomization import (
    add_armature_randomization,
    add_com_randomization,
    add_com_range_curriculum,
    add_head_com_range_curriculum,
    add_head_com_randomization,
    add_joint_friction_randomization,
    add_mass_inertia_randomization,
    add_velocity_pushes,
    add_wheel_friction_randomization,
)
from mjlab_microduck.framework.features.mouth import add_mouth_command
from mjlab_microduck.framework.features.nan_guard import add_nan_termination
from mjlab_microduck.framework.features.observations import (
    add_actor_sensor_realism,
    add_zero_command_slots,
    use_deployable_observations,
)
from mjlab_microduck.framework.features.sensors import roller_feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROLLERS_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG

# Enveloppe de phase : constantes canoniques définies dans mdp/rewards/spin.py.
SPIN_PERIOD = microduck_mdp.SPIN_PERIOD
_ENVELOPE = {
    "rate_max": microduck_mdp.SPIN_RATE_MAX,
    "accel_end": microduck_mdp.SPIN_ACCEL_END,
    "hold_end": microduck_mdp.SPIN_HOLD_END,
    "brake_end": microduck_mdp.SPIN_BRAKE_END,
}
# Nuque/tête tenues près du neutre SAUF head_yaw, laissé libre : il peut servir
# de volant d'inertie pour lancer la rotation.
NECK_PATTERN_NO_YAW = r"^(neck_pitch|head_pitch|head_roll)$"


def make_microduck_spin_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Env spin sur rollers, piloté par la phase du slot ground-pick."""

    feet_ground_cfg = roller_feet_ground_sensor()
    self_collision_cfg = self_collision_sensor()

    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROLLERS_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # === REWARDS ===
    # ⚠️ angular_momentum n'est PAS gardée : elle pénalise la norme 3D du moment
    # angulaire, donc elle combattrait directement le spin. body_ang_vel, elle,
    # ne pénalise que x/y (« Don't penalize z-angular velocity » dans mjlab) →
    # gardée, elle mate le ballant roulis/tangage sans gêner la rotation.
    keep = {"upright", "body_ang_vel", "action_rate_l2"}
    for name in list(cfg.rewards.keys()):
        if name not in keep:
            del cfg.rewards[name]

    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["action_rate_l2"].weight = -1.0

    # Objectif principal : suivre la vitesse de lacet cible ω*(φ) (trapèze).
    cfg.rewards["spin_rate_track"] = RewardTermCfg(
        func=microduck_mdp.spin_rate_track,
        weight=6.0,
        params={"command_name": "twist", "std": 1.5, **_ENVELOPE},
    )
    # Bootstrap L1 : gradient constant quand la gaussienne sature loin de la cible.
    cfg.rewards["spin_rate_l1"] = RewardTermCfg(
        func=microduck_mdp.spin_rate_l1,
        weight=0.5,
        params={"command_name": "twist", **_ENVELOPE},
    )
    # Tourner SUR PLACE, et tuer l'élan d'entrée. Renforcé -1.0 -> -3.0 : au run de
    # calibrage à 500 it. le tronc translatait à ~0.35 m/s (~ω·demi-voie), signature
    # d'un pivot sur un seul patin plutôt qu'un spin centré sur le corps — c'est le
    # seul terme qui distingue un spin centré d'un pivot excentré.
    # Atténué pendant la rampe de lancement [0, ACCEL_END) : c'est le moment où le
    # robot doit pousser au sol pour s'injecter du moment angulaire, et où l'élan
    # d'entrée (jusqu'à 0.3 m/s) doit être CONVERTI en rotation — le facturer plein
    # tarif là s'opposerait au lancement. Plein tarif sur régime/freinage/repos.
    cfg.rewards["spin_stay_in_place"] = RewardTermCfg(
        func=microduck_mdp.spin_stay_in_place,
        weight=-3.0,
        params={
            "command_name": "twist",
            "launch_scale": microduck_mdp.SPIN_LAUNCH_DRIFT_SCALE,
            "accel_end": microduck_mdp.SPIN_ACCEL_END,
        },
    )
    # Amorce 1 : tourner EN ROULEMENT (patins en sens opposés), pas en patinage.
    cfg.rewards["spin_wheel_differential"] = RewardTermCfg(
        func=microduck_mdp.spin_wheel_differential,
        weight=1.0,
        params={
            "command_name": "twist",
            "omega_scale": microduck_mdp.SPIN_WHEEL_OMEGA_SCALE,
            **_ENVELOPE,
        },
    )
    # Amorce 2 : ciseau des jambes (décroît par curriculum, voir plus bas).
    cfg.rewards["leg_antisymmetry"] = RewardTermCfg(
        func=microduck_mdp.leg_antisymmetry,
        weight=1.0,
        params={
            "command_name": "twist",
            "joint_bases": ("hip_pitch", "knee"),
            **_ENVELOPE,
        },
    )
    # Les deux lames au sol pendant le spin (pas de vrille en l'air).
    cfg.rewards["spin_grounded"] = RewardTermCfg(
        func=microduck_mdp.spin_grounded,
        weight=0.5,
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "twist",
            **_ENVELOPE,
        },
    )
    # Stabilité / sim2real
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=microduck_mdp.feet_flat_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
            "sensor_name": "feet_ground_contact",
        },
    )
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": "self_collision"},
    )
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-0.5
    )
    cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2,
        weight=-0.2,
        params={"pattern": NECK_PATTERN_NO_YAW},
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2, weight=-1e-3
    )

    # === TERMINATIONS ===
    add_nan_termination(cfg)

    # === EVENTS ===
    add_action_history_reset(cfg)
    del cfg.events["foot_friction"]

    if ENABLE_VELOCITY_PUSHES:
        add_velocity_pushes(cfg, VELOCITY_PUSH_INTERVAL_S, VELOCITY_PUSH_RANGE)

    cfg.events["reset_base"].params["pose_range"]["z"] = (0.1335, 0.1435)
    # Élan d'entrée : injecté via reset_root_state_uniform (état par défaut PROPRE
    # + range), et NON via push_by_setting_velocity en mode reset, qui additionne à
    # une vitesse racine potentiellement divergente et fait exploser le free-joint
    # de la base -> NaN. Régression connue du roller_crouch.
    cfg.events["reset_base"].params["velocity_range"] = {"x": ENTRY_VELOCITY_X}

    if ENABLE_WHEEL_FRICTION_RANDOMIZATION:
        add_wheel_friction_randomization(cfg, r"^passive_.*")
    if ENABLE_COM_RANDOMIZATION:
        add_com_randomization(cfg, COM_RANDOMIZATION_RANGE)
    if ENABLE_HEAD_COM_RANDOMIZATION:
        add_head_com_randomization(cfg, HEAD_COM_RANDOMIZATION_RANGE)
    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        add_mass_inertia_randomization(cfg, MASS_INERTIA_RANDOMIZATION_RANGE)
    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        add_joint_friction_randomization(cfg, JOINT_FRICTION_RANDOMIZATION_RANGE)
    if ENABLE_ARMATURE_RANDOMIZATION:
        add_armature_randomization(cfg, ARMATURE_RANDOMIZATION_RANGE, joint_names=(r"^(?!passive_).*",))

    # === OBSERVATIONS (unified 61D layout) ===
    use_deployable_observations(cfg)
    add_actor_sensor_realism(
        cfg,
        imu_misalignment_deg=IMU_ORIENTATION_RANDOMIZATION_ANGLE if ENABLE_IMU_ORIENTATION_RANDOMIZATION else None,
        encoder_bias_range=ENCODER_BIAS_RANGE if ENABLE_ENCODER_BIAS else None,
    )

    wheel_cfg = SceneEntityCfg("robot", joint_names=(r"^passive_.*",))
    cfg.observations["critic"].terms["wheel_vel"] = ObservationTermCfg(
        func=mdp.joint_vel_rel, scale=1.0, params={"asset_cfg": wheel_cfg},
    )

    add_zero_command_slots(cfg)

    # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
    add_mouth_command(cfg)

    # === COMMAND: phase (comme ground_pick / roller_crouch) ===
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    # period=4.0 = défaut de --ground-pick-period (rien à passer au runtime) ;
    # randomize_phase=False -> chaque épisode démarre debout à phase 0, comme le
    # bouton au déploiement. Épisode 20 s = 5 cycles complets du geste.
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        **{
            **vars(command),
            "class_type": microduck_mdp.GroundPickPhaseCommand,
            "period": SPIN_PERIOD,
            "randomize_phase": False,
        }
    )

    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # === CURRICULUM ===
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.5},
                {"step": 250 * 24, "weight": -0.8},
                {"step": 500 * 24, "weight": -1.0},
            ],
        },
    )
    # L'amorce ciseau s'efface : elle lance le bon mécanisme puis laisse la policy
    # affiner son propre geste (fréquence de pompage libre).
    cfg.curriculum["leg_antisym_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "leg_antisymmetry",
            "weight_stages": [
                {"step": 0, "weight": 1.0},
                {"step": 1500 * 24, "weight": 0.5},
                {"step": 3000 * 24, "weight": 0.25},
            ],
        },
    )
    if ENABLE_COM_RANDOMIZATION:
        add_com_range_curriculum(cfg, (0.003, 0.005, 0.01))
    if ENABLE_HEAD_COM_RANDOMIZATION:
        add_head_com_range_curriculum(cfg)

    return cfg


MicroduckSpinRlCfg = ppo_runner_cfg(
    "spin",
    max_iterations=8_000,
    symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
)
