"""Microduck roller standup — se relever sur rollers.

Policy DÉDIÉE épisodique : le robot démarre au sol (à plat ventre, à plat dos) ou
déjà debout, et doit se remettre debout sur ses rollers puis TENIR la station.
Portage de la recette `standup` (canard marcheur) vers le modèle rollers.

Dérive de l'env roller (`RollersTask`) → hérite tel quel le robot rollers, les
capteurs, toute la DR et l'observation 61D, donc interchangeable au runtime
(--new-cmd-obs). C'est le pattern de roller_slope.

Deux différences structurelles avec `standup` :
  - les roues passives sont INTERCALÉES dans l'ordre des joints → indices
    remappés (LEG_JOINTS dans settings.py), verrouillés par
    tests/test_roller_standup_cfg.py ;
  - pas de commande head_pose : les slots head/body restent zero-paddés
    (convention de la famille roller) et la tête est tenue droite par
    neck_joint_pos_l2, qui résout par NOM.

La pièce nouvelle est le curriculum de friction de roulement, INVERSÉ (roues
freinées → libres) : les roues roulent, donc il n'y a aucune adhérence pour
pousser sur le sol. On bootstrappe avec des roues quasi bloquées puis on rampe
vers la vraie valeur. Si `standing_composite` s'écroule à un palier, le geste
« pieds adhérents » ne transfère pas et il faudra guider une technique de
patineur (appui genou, un patin à la fois).

Déploiement visé : en `--standing` face à la policy roller en `--walking`, avec
la bascule automatique sur la magnitude de la commande de vitesse
(infer_policy.py:262, seuil 0.05) ; le slot twist y est laissé à zéro
(infer_policy.py:239).

Symétrie PPO OFF : SYMMETRY_CFG est câblé pour l'ancien layout 51D et casse sur
le 61D (même situation que tous les envs v1.5+).
"""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.velocity import VelocityCommandCommandOnlyCfg
from mjlab_microduck.mdp.curriculums.events import (
    event_param_curriculum,
    push_curriculum,
    wheel_friction_curriculum,
)
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.events.spawn_states import set_random_ground_state
from mjlab_microduck.mdp.rewards.poses import pose_l1_penalty, pose_target_match
from mjlab_microduck.mdp.rewards.posture import (
    body_upright_linear,
    height_l1_penalty,
    height_target_gaussian,
    standing_composite_score,
    trunk_vertical_accel_penalty,
    upright_gaussian_at_height,
)
from mjlab_microduck.mdp.rewards.recovery import com_upward_velocity
from mjlab_microduck.mdp.rewards.regularization import joint_torque_rate_l2
from mjlab_microduck.tasks.roller_standup.settings import LEG_JOINTS, RollerStandUpSettings
from mjlab_microduck.tasks.rollers.task import RollersTask

# Récompenses de PATINAGE de l'env roller : aucun sens quand on est par terre.
# feet_flat : les lames ne sont PAS à plat pendant la montée → combattrait le geste.
# hip_roll_neutral : se relever demande d'écarter les jambes.
# pose / com_height_target : remplacés par les cibles pose/hauteur du relevé.
# upright (gaussienne de base) : remplacée par upright_linear + upright_sharp.
SKATING_REWARDS = (
    "wheel_speed",
    "braking",
    "skating_air_time",
    "glide",
    "single_support",
    "gait_symmetry",
    "forward_lean",
    "heading_hold",
    "feet_flat",
    "hip_roll_neutral",
    "pose",
    "com_height_target",
    "upright",
)


def _resolve_play_face_up(default: float | None) -> float | None:
    """Proportion de départs sur le dos au play : env STANDUP_PLAY_FACE_UP sinon le réglage."""
    raw = os.environ.get("STANDUP_PLAY_FACE_UP")
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("", "none", "random"):
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        print(f"[roller_standup] STANDUP_PLAY_FACE_UP='{raw}' invalide -> défaut {default}")
        return default


def _trunk() -> SceneEntityCfg:
    # NB : un SceneEntityCfg NEUF par terme — mjlab les résout et les mute en
    # place, un objet partagé donne des indices périmés.
    return SceneEntityCfg("robot", body_names=("trunk_base",))


class RollerStandUpTask(MicroduckTask):
    """Env « se relever sur rollers » : départ au sol, cible = debout sur roues."""

    task_id = "Mjlab-RollerStandUp-Flat-MicroDuck"
    settings_cls = RollerStandUpSettings
    settings: RollerStandUpSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return RollersTask().build(play)

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.episode_length_s = self.settings.episode_length_s

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # ── Commande : slot twist neutralisé (≈ 0) ───────────────────────────
        # L'env roller installe un RelativeHeadingVelocityCommandCfg (cmd[2] = erreur
        # de cap calculée en interne). Ici on ne pilote rien : on repasse au
        # command-only neutralisé, comme standup. Les slots head_pose (4) et
        # body_pose (6) restent zero-paddés → parité d'obs 61D préservée.
        command = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs  = 0.0
        command.heading_command   = False
        command.ranges.heading    = None
        command.resampling_time_range = (self.settings.episode_length_s, self.settings.episode_length_s * 2)
        command.debug_vis = False
        command.ranges.lin_vel_x = (-0.01, 0.01)
        command.ranges.lin_vel_y = (-0.01, 0.01)
        command.ranges.ang_vel_z = (-0.05, 0.05)
        cfg.commands["twist"] = VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Récompenses ───────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # ── Récompenses de patinage retirées ─────────────────────────────────
        for name in SKATING_REWARDS:
            cfg.rewards.pop(name, None)

        # ── Récompenses de relevé — transplant du standup, remappé ───────────
        # Les poids viennent des itérations documentées dans
        # tasks/standup/ : ne les retoucher qu'avec une raison. Seuls
        # les indices de joints et les deux hauteurs changent ici.
        self._add_pose_and_height_rewards(cfg)
        self._add_rise_rewards(cfg)
        self._add_upright_rewards(cfg)
        self._add_damping(cfg)
        # ── action_rate : la rampe du standup, pas celle du roller ───────────
        # L'env roller monte à -2.0 pour un gait calme. C'est un bloqueur de
        # mouvement : il ralentit l'action rapide dont le relevé depuis le dos a
        # besoin (le standup documente qu'un action_rate trop fort tuait cette
        # récupération). La douceur est portée ici par joint_torque_rate_l2.
        cfg.rewards["action_rate_l2"].weight = self.settings.action_rate_weight

    def _add_pose_and_height_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        stand_z = self.settings.stand_z
        # Pose cible = HOME (target_overrides=None), JAMBES seulement : le cou et la
        # tête sont tenus par neck_joint_pos_l2 (hérité), qui résout par NOM.
        cfg.rewards["pose_stand_legs"] = RewardTermCfg(
            func=pose_target_match,
            weight=8.0,
            params={
                "std": 0.5,
                "joint_indices": LEG_JOINTS,
                "target_overrides": None,
            },
        )
        # Bootstrap L1 : gradient constant même loin de HOME (la gaussienne sature).
        cfg.rewards["pose_stand_l1"] = RewardTermCfg(
            func=pose_l1_penalty,
            weight=5.0,
            params={
                "joint_indices": LEG_JOINTS,
                "target_overrides": None,
            },
        )

        # Hauteur en trois couches : gaussienne large (tire depuis le sol),
        # gaussienne étroite (force les derniers cm, là où la large est saturée),
        # et L1 fort qui rend « rester par terre » net NÉGATIF — sans lui, la policy
        # se contente de l'optimum paresseux « immobile au sol ».
        cfg.rewards["height_stand"] = RewardTermCfg(
            func=height_target_gaussian,
            weight=4.0,
            params={"std": 0.04, "target_height": stand_z, "asset_cfg": _trunk()},
        )
        cfg.rewards["height_stand_sharp"] = RewardTermCfg(
            func=height_target_gaussian,
            weight=4.0,
            params={"std": 0.015, "target_height": stand_z, "asset_cfg": _trunk()},
        )
        cfg.rewards["height_stand_l1"] = RewardTermCfg(
            func=height_l1_penalty,
            weight=30.0,
            params={"target_height": stand_z, "asset_cfg": _trunk()},
        )

    def _add_rise_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Paye le MOUVEMENT de montée, pas seulement la destination : sans ça,
        # « rester assis en collectant la pose partielle » domine. La coupure est
        # 10 mm AU-DESSUS de la cible, sinon la policy se gare à l'altitude de
        # coupure et ne finit pas la montée.
        cfg.rewards["com_upward_velocity"] = RewardTermCfg(
            func=com_upward_velocity,
            weight=3.0,
            params={"asset_cfg": _trunk(), "max_height": self.settings.stand_z + 0.010},
        )
        # Montée douce : pénalise |a_z|. Compatible avec com_upward_velocity — une
        # vitesse verticale constante collecte l'une ET a a_z = 0 → les deux
        # pressions sélectionnent ensemble une montée lisse à vitesse constante.
        #
        # ⚠️ POIDS POSITIF, et ce n'est pas une faute de frappe. mdp.py mélange deux
        # conventions de signe : trunk_vertical_accel_penalty renvoie déjà -|a_z|
        # (mdp.py:2171), comme height_l1_penalty et pose_l1_penalty — qui sont d'ailleurs
        # employées ici avec des poids +30 et +5. Le -0.02 hérité du standup formait donc
        # un double négatif et RÉCOMPENSAIT l'accélération verticale : mesuré à
        # Episode_Reward/gentle_rise = +0.0118 (seul terme de pénalité loggé positif) sur
        # le run vweolw91. C'est la cause du « très violent », et elle explique aussi les
        # tentatives d'amortissement infructueuses documentées dans le standup, qui
        # combattaient un terme poussant activement dans l'autre sens.
        #
        # On garde la magnitude 0.02 (celle voulue à l'origine) DÉLIBÉRÉMENT petite :
        # |a_z| est forcément élevé pendant un retournement depuis le dos, donc un gros
        # poids ici serait un bloqueur de mouvement. L'amortissement réel est porté par
        # joint_torque_rate_l2, qui pénalise la VARIATION de couple et pas le mouvement.
        cfg.rewards["gentle_rise"] = RewardTermCfg(
            func=trunk_vertical_accel_penalty,
            weight=+0.02,
            params={"asset_cfg": _trunk()},
        )

    def _add_upright_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Tronc vertical en deux couches : cos(tilt) a un fort gradient quand on est
        # couché mais s'essouffle près de la verticale ; la gaussienne serrée gatée
        # en hauteur prend le relais et tue le penché-arrière (mode d'échec du
        # standup : basculer en arrière en tendant les jambes).
        cfg.rewards["upright_linear"] = RewardTermCfg(
            func=body_upright_linear,
            weight=6.0,
            params={"asset_cfg": _trunk()},
        )
        cfg.rewards["upright_sharp"] = RewardTermCfg(
            func=upright_gaussian_at_height,
            weight=6.0,
            params={"std": 0.3, "height_low": s.prone_z, "height_high": s.stand_z, "asset_cfg": _trunk()},
        )

        # Score MULTIPLICATIF hauteur × verticalité × pose : comme les facteurs se
        # multiplient, être bon sur 2 critères sur 3 ne rapporte rien → casse les
        # compromis « penché à la bonne hauteur » que les récompenses additives
        # laissent passer. Stds volontairement LARGES pour rester visible pendant la
        # montée (des stds serrées donnaient un score ~5e-5, donc zéro gradient).
        cfg.rewards["standing_composite"] = RewardTermCfg(
            func=standing_composite_score,
            weight=15.0,
            params={
                "target_height": s.stand_z,
                "height_std": 0.04,
                "upright_std": 0.40,
                "pose_std": 0.40,
                "joint_indices": LEG_JOINTS,
                "target_overrides": None,
                "asset_cfg": _trunk(),
            },
        )

    def _add_damping(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Anti-jitter : pénalise la VARIATION de couple, pas son amplitude ni la
        # rotation du tronc → amortit la tremblote sans bloquer le retournement.
        # Le standup l'a identifié comme le seul amortisseur qui ne tue pas le
        # relevé depuis le dos, donc c'est LE levier sûr à remonter.
        #
        # -2e-3 (valeur héritée du standup) ne contribuait que -0.0002/pas face à
        # ~+41.6 de récompense de tâche saturée à 95-99 % — soit rien du tout. Tous
        # amortisseurs confondus le rapport était de ~35:1 en faveur de la tâche, donc
        # aucune raison d'être doux. Mesuré sur le run vweolw91 à l'itération 7500.
        #
        # Recalibrage : la valeur brute de |Δτ|² vaut ~0.1 à convergence, donc
        # contribution ≈ 0.1 × |poids|. Mesuré à -0.255/pas avec un poids -2.0 (run
        # d8rnko6p) — donc PAS la cause du gel, mais on redescend à -0.2 pour dégager
        # le budget d'amortissement le temps d'isoler l'effet du seul bug de signe.
        # Si c'est encore violent, monter CE terme (formule ci-dessus) plutôt que
        # body_ang_vel ou action_rate, qui sont des bloqueurs de mouvement et gelaient
        # le relevé depuis le dos.
        cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
            func=joint_torque_rate_l2,
            weight=-0.2,
        )

        # PAS de pénalité d'impact tête. Essayée avec les valeurs de velstand
        # (body_impact_cost, sous-arbre `neck`, poids -1.0, seuil 2.0) : la policy a
        # convergé vers rester couchée, INERTE. Mesuré (run d8rnko6p) :
        # head_impact_penalty -1.01/pas, le plus gros terme négatif du tableau, pendant
        # que standing_composite s'effondrait de +14.3 à +3.3.
        #
        # L'erreur de raisonnement était de croire qu'une pénalité « ciblée » ne bride
        # pas le mouvement. Faux ici : pour se relever du dos, ce robot PIVOTE sur sa
        # tête et ses épaules. La tête est le point d'appui du retournement, pas un
        # dégât collatéral — la pénaliser bloque le seul mécanisme disponible, et le
        # dos était déjà le cas qui échouait.
        #
        # Hypothèse en cours de test : taper la tête était un SYMPTÔME de la violence
        # (le bug de signe de gentle_rise payait la brutalité, et une montée brutale
        # finit sur la tête), pas un défaut séparé. Si le slam revient une fois le signe
        # corrigé, la reprise doit être une pénalité GATÉE EN HAUTEUR — comme
        # upright_sharp l'est — pour épargner la phase de retournement au sol.
        #
        # ⚠️ Attention à l'optimum paresseux qui rend ce gel possible : pose_stand_legs
        # restait à +7.72 sur 8 alors que le robot était allongé (jambes à HOME en
        # position couchée → récompense encaissée quasi gratuitement). C'est
        # height_stand_l1 (poids +30) qui doit rendre « rester au sol » net négatif.

    # ── Observations, events, terminaisons ────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # ── Robustesse numérique (même choix que roller_slope) ───────────────
        # Un contact rare (~1/25M pas) fait diverger le free-joint en NaN : on
        # assainit l'obs (→ 0) pour ne pas tuer l'entraînement, l'env fautif se reset
        # au pas suivant.
        for grp in ("actor", "critic"):
            cfg.observations[grp].nan_policy = "sanitize"

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_ground_start(cfg)
        # Redondance défensive : le curriculum manager tourne AVANT les événements de
        # reset à chaque reset (y compris le tout premier), et wheel_friction_curriculum
        # défaut lui-même sur le palier 0 — donc cette ligne n'est jamais nécessaire en
        # pratique. Elle garde juste la valeur PAR DÉFAUT de l'événement cohérente avec
        # le palier 0 du curriculum, au cas où quelqu'un retire le curriculum plus tard
        # en laissant l'événement en place.
        cfg.events["randomize_wheel_friction"].params["ranges"] = self.settings.wheel_friction_stages[0][1]

    def _add_ground_start(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # ── Départ AU SOL : à plat ventre / à plat dos / déjà debout ─────────
        # Ajouté en DERNIER dans cfg.events : l'ordre d'exécution suit l'ordre
        # d'insertion, et ce terme doit écraser la pose posée par reset_base /
        # reset_robot_joints.
        # Le bucket « déjà debout » n'est pas décoratif : sans lui la policy apprend
        # à monter mais pas à TENIR, et elle retombe juste après s'être relevée.
        # Pas de bucket « assis » → aucun sitting_joint_overrides à remapper (ceux du
        # standup sont des indices du modèle SANS roues).
        # Les probabilités ci-dessous = palier 0 du curriculum ground_state_mix.
        cfg.events["set_ground_state"] = EventTermCfg(
            func=set_random_ground_state,
            mode="reset",
            params={
                "face_down_prob": 0.50,   # ventre (+90° de pitch)
                "face_up_prob":   0.00,   # dos — le plus dur, introduit tard
                "sitting_prob":   0.00,
                "standing_prob":  0.50,
                "sitting_joint_overrides": None,
                # Les deux poses de départ (ventre/dos) partagent une SEULE plage de z,
                # or leurs contacts n'ont rien de commun : le ventre ne décolle du sol
                # qu'à partir de 0.0752, le dos repose à 0.0475. Un plancher unique ne
                # peut donc pas être idéal pour les deux. On choisit 0.076 pour éliminer
                # toute interpénétration côté ventre (mesuré : à 0.05, +25 mm dans le
                # sol), au prix d'un dos qui démarre 28–42 mm au-dessus de son repos —
                # un artefact bien plus doux qu'un pushout de contact.
                "prone_z_min":    0.076,
                "prone_z_max":    0.09,
                # Debout sur roues : stand_z = 0.138 (contre 0.11–0.12 sans roues).
                "standing_z_min": 0.134,
                "standing_z_max": 0.144,
                # Bruit de pitch/roll au départ. Attention : dans
                # set_random_ground_state le bucket « debout » réutilise le quaternion
                # du bucket « assis », donc ce bruit s'applique AUSSI aux départs
                # debout — c'est voulu (pas de sur-apprentissage du parfaitement droit).
                "sitting_tilt_max": math.radians(10),
            },
        )

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Le robot DÉMARRE tombé → la terminaison sur inclinaison n'a aucun sens ici
        # (elle tuerait l'épisode au premier pas). nan_state, hérité, reste.
        cfg.terminations.pop("fell_over", None)

    # ── Curriculum, play, PPO ─────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_ground_state_curriculum(cfg)
        self._add_wheel_friction_curriculum(cfg)
        s = self.settings
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight}
                    for iteration, weight in s.action_rate_stages
                ],
            },
        )

        # ── Poussées rampées ────────────────────────────────────────────────
        # push_robot est hérité de l'env roller (±0.2 m/s, toutes les 3–6 s) mais
        # sans curriculum. Une bourrade dès le pas 0 parasite le bootstrap du
        # relevé : on la fait monter comme le standup.
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "velocity_range": {"x": xy, "y": xy}}
                    for iteration, xy in s.push_stages
                ],
            },
        )

    def _add_ground_state_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Curriculum des poses de départ, easy → hard. Avec un mélange plat dès le
        # départ, la policy optimise la majorité facile et laisse le dos sous-entraîné
        # (leçon du standup : il gelait en « ne rien faire » sur cette pose). On
        # introduit donc debout+ventre d'abord, le dos tard, et on biaise vers les
        # poses dures à la fin pour qu'elles reçoivent le plus d'entraînement.
        cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
            func=event_param_curriculum,
            params={
                "event_name": "set_ground_state",
                "param_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "params": {
                        "standing_prob": standing, "sitting_prob": 0.00,
                        "face_down_prob": face_down, "face_up_prob": face_up}}
                    for iteration, standing, face_down, face_up in self.settings.ground_state_stages
                ],
            },
        )

    def _add_wheel_friction_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # ── Friction de roulement INVERSÉE : freinées → libres ───────────────
        # C'est la seule pièce vraiment nouvelle de cet env, et le cœur de la
        # difficulté : les roues roulent, donc il n'y a AUCUNE adhérence
        # longitudinale pour pousser sur le sol. L'env roller fait MONTER cette
        # friction (0 → 0.0015) ; ici on la fait DESCENDRE, pour bootstrapper le
        # geste sur un problème facile (roues quasi bloquées ≈ des pieds) avant
        # d'imposer la physique réelle du roulement.
        #
        # DIAGNOSTIC à surveiller : si Episode_Reward/standing_composite s'écroule à
        # un palier, le geste « pieds adhérents » ne transfère pas aux roues libres
        # → il faudra guider une technique de patineur (appui genou intermédiaire,
        # un patin à la fois). C'est un résultat exploitable, pas un échec.
        #
        # ATTENTION sim2real : seuls les checkpoints d'APRÈS le dernier palier
        # (iter 4000+) sont candidats au déploiement. Avant, la policy s'appuie sur
        # une friction de roulement qui n'existe pas sur le vrai robot.
        cfg.curriculum["wheel_friction"] = CurriculumTermCfg(
            func=wheel_friction_curriculum,
            params={
                "event_name": "randomize_wheel_friction",
                "ranges_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "ranges": ranges}
                    for iteration, ranges in self.settings.wheel_friction_stages
                ],
            },
        )

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Override de play : forcer les départs sur le dos pour pouvoir les inspecter.
        # On écrit les probabilités dans l'événement ET on retire le curriculum : sans
        # ça, event_param_curriculum (qui tourne AVANT les événements de reset) les
        # réécrirait avec son palier 0 dès le premier reset. Uniquement en play, donc
        # l'entraînement et son curriculum easy → hard sont intouchés.
        play_face_up = _resolve_play_face_up(self.settings.play_face_up)
        if play_face_up is not None:
            remainder = 1.0 - play_face_up
            share = self.settings.play_face_down_share
            cfg.events["set_ground_state"].params.update({
                "face_up_prob":    play_face_up,
                "face_down_prob":  remainder * share,
                "standing_prob":   remainder * (1.0 - share),
                "sitting_prob":    0.00,
            })
            del cfg.curriculum["ground_state_mix"]

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg("roller_standup", max_iterations=self.settings.max_iterations)
