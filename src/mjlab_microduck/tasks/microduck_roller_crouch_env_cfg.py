"""Microduck roller crouch-glide task.

Geste one-shot déclenché au bouton A via le slot --ground-pick du runtime :
le robot s'accroupit et glisse sur son élan (palier ~1 s), puis se relève et
rend la main à la policy roller.

Hybride :
  - physique / robot roller  ← microduck_velocity_rollers_env_cfg.py
  - machinerie phase one-shot ← microduck_ground_pick_env_cfg.py
    (commande GroundPickPhaseCommand : [cos(2πφ), sin(2πφ), 0], période 4 s)

Cible de hauteur « en trapèze » (haut→bas→palier 1 s→haut) via
crouch_glide_height_by_phase. Obs 61D unifié → interchangeable au runtime.
"""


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

ENTRY_VELOCITY_X   = (0.2, 0.5)  # m/s : le robot arrive en roulant

# Timing du cycle (phase), 4 segments sur une période de 5 s :
#   descente     [0, DESCENT_END]        = 0.10*5 = 0.5 s  (se baisser)
#   bas/accroupi [DESCENT_END, HOLD_END] = 0.40*5 = 2.0 s  (glisse accroupie)
#   remontée     [HOLD_END, RISE_END]    = 0.10*5 = 0.5 s  (se lever)
#   haut/debout  [RISE_END, 1.0]         = 0.40*5 = 2.0 s  (repos debout)
# NB: la période DOIT matcher --ground-pick-period au déploiement (5.0).
CROUCH_PERIOD = 5.0
DESCENT_END   = 0.10
HOLD_END      = 0.50
RISE_END      = 0.60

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
CROUCH_POSE_STD = 0.4  # tolérance gaussienne par joint (rad)
CROUCH_LEAN_PITCH = 0.08  # léger penché avant pendant l'accroupi (rad ≈ 4.6°)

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


def make_microduck_roller_crouch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Env crouch-glide sur rollers, piloté par la phase du slot ground-pick."""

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
    keep = {"upright", "body_ang_vel", "angular_momentum", "action_rate_l2"}
    for name in list(cfg.rewards.keys()):
        if name not in keep:
            del cfg.rewards[name]

    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["action_rate_l2"].weight = -1.0

    # Reward principale : POSE interpolée par la phase (DEBOUT <-> ACCROUPI).
    # Directive : dit au robot la configuration articulaire exacte à chaque
    # instant. « Se relever » (phase->1, cible = HOME) est récompensé EXACTEMENT
    # comme « s'accroupir » (palier, cible = CROUCH_POSE) — symétrique.
    _pose_params = {
        "command_name": "twist",
        "crouch_pose": CROUCH_POSE,
        "stand_pose": STAND_POSE,
        "descent_end": DESCENT_END,
        "hold_end": HOLD_END,
        "rise_end": RISE_END,
    }
    cfg.rewards["crouch_glide_pose"] = RewardTermCfg(
        func=microduck_mdp.crouch_glide_pose_by_phase,
        weight=6.0,
        params={**_pose_params, "std": CROUCH_POSE_STD},
    )
    # Bootstrap L1 : gradient constant vers la cible même quand la gaussienne
    # sature loin de la pose.
    cfg.rewards["crouch_glide_pose_l1"] = RewardTermCfg(
        func=microduck_mdp.crouch_glide_pose_l1,
        weight=2.0,
        params=_pose_params,
    )
    # Conserver l'élan (ne pas freiner) — indépendant de la commande.
    cfg.rewards["forward_speed"] = RewardTermCfg(
        func=microduck_mdp.forward_speed_reward,
        weight=1.0,
        params={"vel_ref": 0.2},
    )
    # Léger penché avant pendant l'accroupi -> contre la bascule arrière observée
    # sur le vrai robot lors de la descente rapide. Gaté par le blend (crouch only).
    cfg.rewards["crouch_forward_lean"] = RewardTermCfg(
        func=microduck_mdp.crouch_forward_lean,
        weight=1.0,
        params={
            "command_name": "twist",
            "target_pitch": CROUCH_LEAN_PITCH,
            "std": 0.1,
            "descent_end": DESCENT_END,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    # Stabilité de glisse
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
    # Vitesse d'entrée : le robot démarre en roulant vers l'avant (élan à conserver
    # pendant l'accroupi). Injectée via reset_root_state_uniform (état par défaut
    # PROPRE + range), et NON via push_by_setting_velocity en mode reset qui, lui,
    # additionne à la vitesse racine courante (potentiellement divergente) et fait
    # exploser le free-joint de la base -> NaN. Voir le commentaire ENTRY_VELOCITY_X.
    cfg.events["reset_base"].params["velocity_range"] = {"x": ENTRY_VELOCITY_X}

    if ENABLE_WHEEL_FRICTION_RANDOMIZATION:
        add_wheel_friction_randomization(cfg, r"^passive_.*wheel")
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

    wheel_cfg = SceneEntityCfg("robot", joint_names=(r"^passive_.*wheel",))
    cfg.observations["critic"].terms["wheel_vel"] = ObservationTermCfg(
        func=mdp.joint_vel_rel, scale=1.0, params={"asset_cfg": wheel_cfg},
    )

    add_zero_command_slots(cfg)

    # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
    add_mouth_command(cfg)

    # === COMMAND: phase (comme ground_pick) ===
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    # period=CROUCH_PERIOD (descente plus lente) ; randomize_phase=False -> chaque
    # épisode démarre debout (phase 0), comme au déploiement (le bouton lance le
    # cycle à phase 0). Évite d'apprendre "reste bas" depuis des départs déjà bas.
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        **{
            **vars(command),
            "class_type": microduck_mdp.GroundPickPhaseCommand,
            "period": CROUCH_PERIOD,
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
    if ENABLE_COM_RANDOMIZATION:
        add_com_range_curriculum(cfg, (0.003, 0.005, 0.01))
    if ENABLE_HEAD_COM_RANDOMIZATION:
        add_head_com_range_curriculum(cfg)

    return cfg


MicroduckRollerCrouchRlCfg = ppo_runner_cfg(
    "roller_crouch",
    max_iterations=8_000,
    symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
)
