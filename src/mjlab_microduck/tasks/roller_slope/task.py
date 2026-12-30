"""Microduck roller slope — descente passive équilibrée.

Le robot spawne sur du plat (impulsion vers l'avant), roule sur une rampe
descendante et se laisse glisser en restant debout. Aucun pilotage : la
commande twist est neutralisée (rel_standing_envs=1.0). Terrain custom
plat+rampe (FlatRampTerrainCfg), curriculum de raideur (terrain_levels_slope).
Obs 61D unifié → interchangeable au runtime (--new-cmd-obs) — hérité tel quel
de RollersTask (DR/obs/reset non touchés ici).
"""

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.framework.features.actuator import add_action_history_reset
from mjlab_microduck.framework.features.nan_guard import add_nan_termination
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.mdp.curriculums.general import terrain_levels_slope
from mjlab_microduck.mdp.events.resets import reset_rolling_entry
from mjlab_microduck.mdp.rewards.locomotion import heading_hold_reward
from mjlab_microduck.mdp.rewards.posture import body_upright_gaussian, is_alive
from mjlab_microduck.mdp.rewards.regularization import joint_torques_l2, neck_action_rate_l2, neck_joint_pos_l2
from mjlab_microduck.mdp.rewards.rollers import feet_flat_penalty, wheel_glide_reward
from mjlab_microduck.mdp.terminations.state import root_height_below
from mjlab_microduck.tasks.roller_slope.settings import RollerSlopeSettings
from mjlab_microduck.tasks.rollers.task import RollersTask
from mjlab_microduck.tasks.roller_slope.terrain import FlatRampTerrainCfg

# mouth: a policy joint everywhere since 2026-12
KEPT_ROLLER_REWARDS = ("action_rate_l2", "mouth_tracking")


def _resolve_play_difficulty(default: float | None) -> float | None:
    """Difficulté de play : env SLOPE_PLAY_DIFFICULTY sinon le réglage."""
    raw = os.environ.get("SLOPE_PLAY_DIFFICULTY")
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("", "none", "random"):
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        print(f"[roller_slope] SLOPE_PLAY_DIFFICULTY='{raw}' invalide -> défaut {default}")
        return default


class RollerSlopeTask(MicroduckTask):
    task_id = "Mjlab-RollerSlope-Flat-MicroDuck"
    settings_cls = RollerSlopeSettings
    settings: RollerSlopeSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return RollersTask().build(play)

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === TERRAIN : plat + rampe (longueur aléatoire) + plat de sortie ===
        s = self.settings
        cfg.scene.terrain = TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=s.tile_size,
                curriculum=True,
                num_rows=10,          # 10 niveaux de raideur
                num_cols=1,
                difficulty_range=(0.0, 1.0),
                sub_terrains={
                    "flat_ramp": FlatRampTerrainCfg(
                        flat_length=s.flat_length,
                        ramp_length_range=s.ramp_length_range,
                        runout_length=s.runout_length,
                        spawn_on_ramp=s.spawn_on_ramp,
                    )
                },
            ),
            max_init_terrain_level=0,  # curriculum : démarrer sur la rampe la plus douce
        )

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === COMMANDE neutralisée (équilibre pur) ===
        command = cfg.commands["twist"]
        command.rel_standing_envs = 1.0
        command.rel_heading_envs = 0.0
        command.ranges.lin_vel_x = (0.0, 0.0)
        command.ranges.lin_vel_y = (0.0, 0.0)
        if getattr(command.ranges, "ang_vel_z", None) is not None:
            command.ranges.ang_vel_z = (0.0, 0.0)

    # ── Récompenses ───────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === RÉCOMPENSES : équilibre LIBRE (il place son centre de gravité lui-même) ===
        # PAS de récompense de pose fixe : on ne lui dicte plus la posture debout du
        # plat (qui l'empêchait de fléchir/pencher). Il est libre de bouger son CoM
        # (hanches/genoux, inclinaison) pour tenir la pente. On récompense juste :
        # rester debout, vivre, glisser, aller droit — et ne pas tomber (terminaisons).
        for name in list(cfg.rewards.keys()):
            if name not in KEPT_ROLLER_REWARDS:
                del cfg.rewards[name]

        self._add_balance_rewards(cfg)
        self._add_posture_rewards(cfg)
        cfg.rewards["action_rate_l2"].weight = -1.0

    def _add_balance_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.rewards["upright"] = RewardTermCfg(
            func=body_upright_gaussian,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "std": 0.2},
        )
        cfg.rewards["alive"] = RewardTermCfg(func=is_alive, weight=1.0)
        # Se LAISSER GLISSER (rouler), PAS accélérer/courir : récompense le ROULEMENT
        # des roues vers le bas, plafonné à cap_speed. Plafonné => pas d'incitation à
        # pousser plus vite ; basé sur les roues => "courir" (pousser la base sans
        # rouler) ne rapporte pas. Sans récompense de glisse, l'optimum serait de
        # rester immobile ; avec, il se laisse rouler tant qu'il tient l'équilibre.
        cfg.rewards["wheel_glide"] = RewardTermCfg(
            func=wheel_glide_reward, weight=2.0, params={"cap_speed": 0.35},
        )
        # ALLER DROIT : maintenir le yaw de spawn (= 0 = face à la descente). Corrigeant
        # (le robot peut se rattraper), c'est la bonne façon d'aller tout droit. NB: la
        # symétrie PPO (SYMMETRY_CFG) est codée pour l'ancien obs 51D -> inutilisable ici.
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=heading_hold_reward, weight=1.5, params={"std": 0.4},
        )

    def _add_posture_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.rewards["feet_flat"] = RewardTermCfg(
            func=feet_flat_penalty,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
                "sensor_name": "feet_ground_contact",
            },
        )
        cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
            func=neck_action_rate_l2, weight=-0.5,
        )
        # GARDER LA TÊTE DROITE : pénalise la déviation des joints cou/tête par rapport
        # à la position home. On a retiré la pose fixe des JAMBES (pour l'équilibre
        # libre), mais rien ne tenait la tête -> elle partait n'importe où. Ceci ne
        # contraint QUE la tête/cou, pas les jambes.
        cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(
            func=neck_joint_pos_l2, weight=-0.75,
        )
        cfg.rewards["joint_torques_l2"] = RewardTermCfg(
            func=joint_torques_l2, weight=-1e-3,
        )

    # ── Observations, events, terminaisons, curriculum ────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === OBS : assainir les NaN/Inf (robustesse aux divergences de contact rares) ===
        # Un contact rare (~1/25M pas-env) fait diverger le free-joint en NaN. À cause
        # du décalage d'un sous-pas, la terminaison nan_state ne l'attrape qu'AU PAS
        # SUIVANT (reset), mais le NaN atteint déjà l'obs du pas courant -> check_nan de
        # rsl_rl tue l'entraînement. nan_policy="sanitize" remplace NaN/Inf par 0 dans
        # l'obs renvoyée (pas de crash) ; nan_state reset ensuite l'env fautif.
        for grp in ("actor", "critic"):
            cfg.observations[grp].nan_policy = "sanitize"

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # === RESET : toujours face à la descente (+x), PAS de poussée de base ===
        # Le yaw hérité est aléatoire (-180°/+180°) -> on le fixe à 0 (face au bas de
        # la pente). Aucune vitesse de base injectée : le robot spawne sur la rampe
        # (voir spawn_on_ramp), la gravité fait rouler les roues (élan aux roues,
        # sans glissement). L'ancienne poussée de base (base rapide, roues immobiles)
        # patinait -> pic de contact -> divergence NaN, et le robot "marchait pour
        # s'arrêter" au lieu de rouler.
        cfg.events["reset_base"].params["pose_range"]["yaw"] = s.spawn_yaw
        # PAS de poussée de base ici (base qui bouge + roues immobiles = à-coup de
        # patinage au 1er pas). L'élan initial est donné en ROULEMENT cohérent
        # (base + roues, ω·r = v) par reset_rolling_entry ci-dessous -> départ propre.
        cfg.events["reset_base"].params["velocity_range"] = {}

        add_action_history_reset(cfg)
        # Départ en roulement (élan aux roues, sans patinage). APRÈS reset_base.
        cfg.events["reset_rolling_entry"] = EventTermCfg(
            func=reset_rolling_entry, mode="reset",
            params={"speed_range": s.entry_velocity_x},
        )

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === TERMINATIONS : chute + tombé dans le vide ===
        # Le plat de sortie donne du solide au bas de la rampe, donc plus besoin de
        # terminer « au bord » (terrain_edge_reached coupait trop tôt les rampes
        # longues). On garde : chute (bad_orientation), NaN, et « tombé dans le vide »
        # (trunk sous le plat de sortie le plus bas) au cas où le robot quitte le solide.
        cfg.terminations["fell_over"] = TerminationTermCfg(
            func=base_mdp.bad_orientation,
            params={"limit_angle": 1.0, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
        )
        if "out_of_terrain_bounds" in cfg.terminations:
            del cfg.terminations["out_of_terrain_bounds"]
        cfg.terminations["fell_into_void"] = TerminationTermCfg(
            func=root_height_below,
            params={
                "min_height": self.settings.void_floor,
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )
        add_nan_termination(cfg)

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # === CURRICULUM : raideur doux -> raide ===
        # Démarre sur la pente la plus douce (2°) et promeut vers plus raide (jusqu'à
        # 20°) quand le robot a descendu assez loin (terrain_levels_slope, basé sur la
        # distance parcourue). Viable maintenant que descent_speed le fait AVANCER
        # (avant il restait immobile -> jamais promu). Il apprend l'équilibre
        # progressivement au lieu d'être jeté d'emblée sur du 20° (où il pique du nez).
        for name in list(cfg.curriculum.keys()):
            del cfg.curriculum[name]
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=terrain_levels_slope)

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Au play : montrer des pentes variées. difficulté None -> raideurs aléatoires
        # (niveau tiré sur toutes les rangées) ; une valeur 0..1 force une raideur
        # précise (1.0 = la plus raide). Pilotable via SLOPE_PLAY_DIFFICULTY.
        play_difficulty = _resolve_play_difficulty(self.settings.play_difficulty)
        if play_difficulty is not None:
            cfg.scene.terrain.terrain_generator.difficulty_range = (play_difficulty, play_difficulty)
        else:
            cfg.scene.terrain.max_init_terrain_level = None

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg("roller_slope", max_iterations=self.settings.max_iterations)
