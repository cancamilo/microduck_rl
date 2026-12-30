"""Microduck roller crouch-glide task.

Geste one-shot déclenché au bouton A via le slot --ground-pick du runtime :
le robot s'accroupit et glisse sur son élan (palier ~1 s), puis se relève et
rend la main à la policy roller.

Hybride :
  - physique / robot roller  ← tasks/rollers/
  - machinerie phase one-shot ← tasks/ground_pick/
    (commande GroundPickPhaseCommand : [cos(2πφ), sin(2πφ), 0], période 4 s)

Cible de hauteur « en trapèze » (haut→bas→palier 1 s→haut) via
crouch_glide_height_by_phase. Obs 61D unifié → interchangeable au runtime.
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
from mjlab_microduck.mdp.rewards.regularization import joint_torques_l2, neck_action_rate_l2
from mjlab_microduck.tasks.roller_crouch.rewards import (
    crouch_forward_lean,
    crouch_glide_pose_by_phase,
    crouch_glide_pose_l1,
    forward_speed_reward,
)
from mjlab_microduck.mdp.rewards.rollers import feet_flat_penalty
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROLLERS_ROBOT_CFG
from mjlab_microduck.tasks.roller_crouch.settings import RollerCrouchSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

KEPT_REWARDS = ("upright", "body_ang_vel", "angular_momentum", "action_rate_l2")


class RollerCrouchTask(MicroduckTask):
    """Env crouch-glide sur rollers, piloté par la phase du slot ground-pick."""

    task_id = "Mjlab-RollerCrouch-Flat-MicroDuck"
    settings_cls = RollerCrouchSettings
    settings: RollerCrouchSettings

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
        """Phase command (comme ground_pick)."""
        command = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        # descente plus lente que ground_pick ; randomize_phase=False -> chaque
        # épisode démarre debout (phase 0), comme au déploiement (le bouton lance le
        # cycle à phase 0). Évite d'apprendre "reste bas" depuis des départs déjà bas.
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
        cfg.rewards["angular_momentum"].weight = -0.02
        cfg.rewards["action_rate_l2"].weight = -1.0

        self._add_crouch_rewards(cfg)
        self._add_regularizers(cfg)

    def _add_crouch_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Reward principale : POSE interpolée par la phase (DEBOUT <-> ACCROUPI).
        # Directive : dit au robot la configuration articulaire exacte à chaque
        # instant. « Se relever » (phase->1, cible = HOME) est récompensé EXACTEMENT
        # comme « s'accroupir » (palier, cible = CROUCH_POSE) — symétrique.
        pose_params = {
            "command_name": "twist",
            "crouch_pose": s.crouch_pose,
            "stand_pose": s.stand_pose,
            "descent_end": s.descent_end,
            "hold_end": s.hold_end,
            "rise_end": s.rise_end,
        }
        cfg.rewards["crouch_glide_pose"] = RewardTermCfg(
            func=crouch_glide_pose_by_phase,
            weight=6.0,
            params={**pose_params, "std": s.crouch_pose_std},
        )
        # Bootstrap L1 : gradient constant vers la cible même quand la gaussienne
        # sature loin de la pose.
        cfg.rewards["crouch_glide_pose_l1"] = RewardTermCfg(
            func=crouch_glide_pose_l1,
            weight=2.0,
            params=pose_params,
        )
        # Conserver l'élan (ne pas freiner) — indépendant de la commande.
        cfg.rewards["forward_speed"] = RewardTermCfg(
            func=forward_speed_reward,
            weight=1.0,
            params={"vel_ref": 0.2},
        )
        # Léger penché avant pendant l'accroupi -> contre la bascule arrière observée
        # sur le vrai robot lors de la descente rapide. Gaté par le blend (crouch only).
        cfg.rewards["crouch_forward_lean"] = RewardTermCfg(
            func=crouch_forward_lean,
            weight=1.0,
            params={
                "command_name": "twist",
                "target_pitch": s.crouch_lean_pitch,
                "std": 0.1,
                "descent_end": s.descent_end,
                "hold_end": s.hold_end,
                "rise_end": s.rise_end,
            },
        )

    def _add_regularizers(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Stabilité de glisse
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
        cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=joint_torques_l2, weight=-1e-3)

    # ── Observations, termination ─────────────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Unified 61D layout."""
        s = self.settings
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )

        wheel_cfg = SceneEntityCfg("robot", joint_names=(r"^passive_.*wheel",))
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
        # Vitesse d'entrée : le robot démarre en roulant vers l'avant (élan à conserver
        # pendant l'accroupi). Injectée via reset_root_state_uniform (état par défaut
        # PROPRE + range), et NON via push_by_setting_velocity en mode reset qui, lui,
        # additionne à la vitesse racine courante (potentiellement divergente) et fait
        # exploser le free-joint de la base -> NaN.
        cfg.events["reset_base"].params["velocity_range"] = {"x": self.settings.entry_velocity_x}

        self._add_randomization(cfg)

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.wheel_friction:
            add_wheel_friction_randomization(cfg, r"^passive_.*wheel")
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
        if self.settings.com_range is not None:
            add_com_range_curriculum(cfg, (0.003, 0.005, 0.01))
        if self.settings.head_com_range is not None:
            add_head_com_range_curriculum(cfg)

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(
            "roller_crouch",
            max_iterations=self.settings.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if self.settings.symmetry else None,
        )
