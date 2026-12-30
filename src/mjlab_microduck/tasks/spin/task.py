"""Microduck SPIN task — rotation rapide sur place, sur rollers.

Geste cyclique déclenché au bouton A via le slot --ground-pick du runtime :
~1 tour anti-horaire à ~3 rad/s puis arrêt propre debout.

Hybride :
  - physique / robot roller  ← tasks/rollers/
  - machinerie phase cyclique ← tasks/roller_crouch/
    (commande GroundPickPhaseCommand : [cos(2πφ), sin(2πφ), 0], période 4 s)

Différence de fond avec le crouch : la phase pilote une VITESSE DE LACET cible
(objectif de résultat) et non une pose articulaire. Deux amorces décroissantes
poussent vers le roulement différentiel — le seul mécanisme physique certain sur
4 roues passives : patin gauche vers l'arrière, patin droit vers l'avant.

Obs 61D unifié → interchangeable au runtime avec roller / ground_pick / crouch.
Voir docs/superpowers/specs/2026-08-04-spin-env-design.md.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp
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
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.phase import GroundPickPhaseCommand, GroundPickPhaseCommandCfg
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.rewards.regularization import joint_torques_l2, neck_action_rate_l2, neck_joint_pos_l2
from mjlab_microduck.mdp.rewards.rollers import feet_flat_penalty
from mjlab_microduck.tasks.spin.rewards import (
    SPIN_ACCEL_END,
    SPIN_BRAKE_END,
    SPIN_HOLD_END,
    SPIN_LAUNCH_DRIFT_SCALE,
    SPIN_RATE_MAX,
    SPIN_WHEEL_OMEGA_SCALE,
    leg_antisymmetry,
    spin_grounded,
    spin_rate_l1,
    spin_rate_track,
    spin_stay_in_place,
    spin_wheel_differential,
)
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROLLERS_ROBOT_CFG
from mjlab_microduck.tasks.spin.settings import SpinSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

# Enveloppe de phase : constantes canoniques définies dans mdp/rewards/spin.py.
ENVELOPE = {
    "rate_max": SPIN_RATE_MAX,
    "accel_end": SPIN_ACCEL_END,
    "hold_end": SPIN_HOLD_END,
    "brake_end": SPIN_BRAKE_END,
}
# Nuque/tête tenues près du neutre SAUF head_yaw, laissé libre : il peut servir
# de volant d'inertie pour lancer la rotation.
NECK_PATTERN_NO_YAW = r"^(neck_pitch|head_pitch|head_roll)$"
# ⚠️ angular_momentum n'est PAS gardée : elle pénalise la norme 3D du moment
# angulaire, donc elle combattrait directement le spin. body_ang_vel, elle,
# ne pénalise que x/y (« Don't penalize z-angular velocity » dans mjlab) →
# gardée, elle mate le ballant roulis/tangage sans gêner la rotation.
KEPT_REWARDS = ("upright", "body_ang_vel", "action_rate_l2")


class SpinTask(MicroduckTask):
    """Env spin sur rollers, piloté par la phase du slot ground-pick."""

    task_id = "Mjlab-Spin-Flat-MicroDuck"
    settings_cls = SpinSettings
    settings: SpinSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene, command ────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.scene.entities = {"robot": MICRODUCK_WALK_ROLLERS_ROBOT_CFG}
        cfg.scene.sensors = (roller_feet_ground_sensor(), self_collision_sensor())
        cfg.viewer.body_name = "trunk_base"

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Phase command (comme ground_pick / roller_crouch)."""
        command = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        # randomize_phase=False -> chaque épisode démarre debout à phase 0, comme le
        # bouton au déploiement. Épisode 20 s = 5 cycles complets du geste.
        cfg.commands["twist"] = GroundPickPhaseCommandCfg(
            **{
                **vars(command),
                "class_type": GroundPickPhaseCommand,
                "period": self.settings.period,
                "randomize_phase": False,
            }
        )

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in list(cfg.rewards.keys()):
            if name not in KEPT_REWARDS:
                del cfg.rewards[name]

        cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["upright"].weight = 2.0
        cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["body_ang_vel"].weight = -0.05
        cfg.rewards["action_rate_l2"].weight = -1.0

        self._add_spin_rewards(cfg)
        self._add_regularizers(cfg)

    def _add_spin_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Objectif principal : suivre la vitesse de lacet cible ω*(φ) (trapèze).
        cfg.rewards["spin_rate_track"] = RewardTermCfg(
            func=spin_rate_track,
            weight=6.0,
            params={"command_name": "twist", "std": 1.5, **ENVELOPE},
        )
        # Bootstrap L1 : gradient constant quand la gaussienne sature loin de la cible.
        cfg.rewards["spin_rate_l1"] = RewardTermCfg(
            func=spin_rate_l1,
            weight=0.5,
            params={"command_name": "twist", **ENVELOPE},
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
            func=spin_stay_in_place,
            weight=-3.0,
            params={
                "command_name": "twist",
                "launch_scale": SPIN_LAUNCH_DRIFT_SCALE,
                "accel_end": SPIN_ACCEL_END,
            },
        )
        # Amorce 1 : tourner EN ROULEMENT (patins en sens opposés), pas en patinage.
        cfg.rewards["spin_wheel_differential"] = RewardTermCfg(
            func=spin_wheel_differential,
            weight=1.0,
            params={
                "command_name": "twist",
                "omega_scale": SPIN_WHEEL_OMEGA_SCALE,
                **ENVELOPE,
            },
        )
        # Amorce 2 : ciseau des jambes (décroît par curriculum, voir plus bas).
        cfg.rewards["leg_antisymmetry"] = RewardTermCfg(
            func=leg_antisymmetry,
            weight=1.0,
            params={
                "command_name": "twist",
                "joint_bases": ("hip_pitch", "knee"),
                **ENVELOPE,
            },
        )
        # Les deux lames au sol pendant le spin (pas de vrille en l'air).
        cfg.rewards["spin_grounded"] = RewardTermCfg(
            func=spin_grounded,
            weight=0.5,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                **ENVELOPE,
            },
        )

    def _add_regularizers(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Stabilité / sim2real."""
        cfg.rewards["feet_flat"] = RewardTermCfg(
            func=feet_flat_penalty,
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
        cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(func=neck_action_rate_l2, weight=-0.5)
        cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(
            func=neck_joint_pos_l2,
            weight=-0.2,
            params={"pattern": NECK_PATTERN_NO_YAW},
        )
        cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=joint_torques_l2, weight=-1e-3)

    # ── Observations, termination ─────────────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Unified 61D layout."""
        s = self.settings
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )

        wheel_cfg = SceneEntityCfg("robot", joint_names=(r"^passive_.*",))
        cfg.observations["critic"].terms["wheel_vel"] = ObservationTermCfg(
            func=mdp.joint_vel_rel, scale=1.0, params={"asset_cfg": wheel_cfg},
        )

        add_zero_command_slots(cfg)

        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_nan_termination(cfg)

    # ── Events ────────────────────────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # No add_bam_friction_fields here, unlike most standalone tasks. Kept as it was.
        add_action_history_reset(cfg)
        del cfg.events["foot_friction"]

        if self.settings.push_range is not None:
            add_velocity_pushes(cfg, self.settings.push_interval_s, self.settings.push_range)

        cfg.events["reset_base"].params["pose_range"]["z"] = (0.1335, 0.1435)
        # Élan d'entrée : injecté via reset_root_state_uniform (état par défaut PROPRE
        # + range), et NON via push_by_setting_velocity en mode reset, qui additionne à
        # une vitesse racine potentiellement divergente et fait exploser le free-joint
        # de la base -> NaN. Régression connue du roller_crouch.
        cfg.events["reset_base"].params["velocity_range"] = {"x": self.settings.entry_velocity_x}

        self._add_randomization(cfg)

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.wheel_friction:
            add_wheel_friction_randomization(cfg, r"^passive_.*")
        if s.com_range is not None:
            add_com_randomization(cfg, s.com_range)
        if s.head_com_range is not None:
            add_head_com_randomization(cfg, s.head_com_range)
        if s.mass_inertia_range is not None:
            add_mass_inertia_randomization(cfg, s.mass_inertia_range)
        if s.joint_friction_range is not None:
            add_joint_friction_randomization(cfg, s.joint_friction_range)
        if s.armature_range is not None:
            add_armature_randomization(cfg, s.armature_range, joint_names=(r"^(?!passive_).*",))

    # ── Curriculum, PPO ───────────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        del cfg.curriculum["terrain_levels"]
        del cfg.curriculum["command_vel"]
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.5},
                    {"step": 250 * NUM_STEPS_PER_ENV, "weight": -0.8},
                    {"step": 500 * NUM_STEPS_PER_ENV, "weight": -1.0},
                ],
            },
        )
        # L'amorce ciseau s'efface : elle lance le bon mécanisme puis laisse la policy
        # affiner son propre geste (fréquence de pompage libre).
        cfg.curriculum["leg_antisym_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "leg_antisymmetry",
                "weight_stages": [
                    {"step": 0, "weight": 1.0},
                    {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 0.5},
                    {"step": 3000 * NUM_STEPS_PER_ENV, "weight": 0.25},
                ],
            },
        )
        if self.settings.com_range is not None:
            add_com_range_curriculum(cfg, (0.003, 0.005, 0.01))
        if self.settings.head_com_range is not None:
            add_head_com_range_curriculum(cfg)

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(
            "spin",
            max_iterations=self.settings.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if self.settings.symmetry else None,
        )
