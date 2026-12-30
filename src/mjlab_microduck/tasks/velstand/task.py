"""Microduck VelStand environment: walking + protective fall + recovery, one policy.

Names in capitals below are the numbers in settings.py, now VelStandSettings fields
in lower case (ENABLE_ dropped: ENABLE_BODY_CONTROL is `body_control`).

CURRENT POLICY (2026-11-10): v7 + yaw remap, wandb n3fg9pgq @ model_2000 — plain resume
of v7 (Hub v9 = v7 = j4i6yoq2@1250, trained from this recipe at commit 53fb7d1) with
ENABLE_ANCHOR_YAW_REMAP on. v8 (0045i2si@2749) was rolled back on the robot; its two
get-up pieces stay here behind ENABLE_JOINT_MASKED_TEACHER / ENABLE_WIDE_SPAWNS, OFF.
All three OFF = the v7 recipe. Lineage, launch commands and eval numbers:
docs/velstand_policy.md.

BODY CONTROL (2026-10, ENABLE_BODY_CONTROL): body_pose roll/pitch (± z) commanded
only while standing (StandingGatedPoseCommand: exact zero while walking, as
deployed). Tilt-only frames are distilled from alpha_stand, z frames left to PPO,
both taken off the walk anchor (distill.py body routing); standing-gated tracking
reward + command-relative upright + relaxed leg-pose stds. Roll/pitch ≈ ±8-10° for
±10° on the robot; z (crouch) is NOT learned. ENABLE_YAW_FIX is a documented
failed experiment (OFF) — see its comment.

PROTECTIVE-FALL REBUILD (2026-09, branch protective_fall). Motivation: the real
robots keep breaking XL330 gearboxes. The daemon's fall-detect limp (kp→50)
helped but is imperfect, and the limp→standup hand-off produces "convulsions".
Goal: ONE policy that walks, falls in a way that protects the servos, and gets
up gently — so the daemon limp can eventually be switched off.

What changed vs the 2026-07 design (kept below, still valid):
  - WARM START from the deployed walk (wandb 441tzs6d @ model_3750 — the exact
    checkpoint behind alpha_walking.onnx). Same 61D obs / 512-256-128 actor /
    76D critic, so `--agent.resume True --wandb-run-path ... --wandb-checkpoint-name
    model_3750.pt` loads everything. Consequence: the walk exists at iter 0, so
    every velocity-recipe curriculum (action_rate ramp, standing-env fraction,
    head/body command ranges, CoM DR, head_pose_bias weight) is COLLAPSED to
    its final stage (WARM_START) — re-running them from stage 0 would re-teach
    the walk under easier conditions and drift it. Only velstand's own phases
    ramp, and they are ~2× shorter than the from-scratch schedule.
    LAUNCH:  MICRODUCK_WARM_START=1 uv run train Mjlab-VelStand-Flat-MicroDuck \
               --env.scene.num-envs 4096 --agent.resume True \
               --wandb-run-path pollen-robotics/mjlab_microduck/441tzs6d \
               --wandb-checkpoint-name model_3750.pt
    The env var matters: mjlab's runner restores common_step_counter (90 000)
    and the iteration (3750) from the checkpoint, which would jump every
    step-based curriculum below to its final stage in iteration 1 (seen in the
    first smoke test). MICRODUCK_WARM_START=1 (framework/patches.py Patch 5) restarts
    both at 0 after loading weights / normalizers / optimizer, so the
    curricula below are relative to THIS run's start. Do NOT warm-start from the stand
    expert (69u48n8l): its obs normalizer has twist std 0.005 — walking
    commands through it are a 40σ input.
  - ROBOT = robot_allcollisions.xml (true full-collision export; identical
    bodies/masses/ranges to groundcontact, 70 collision geoms vs 11), with the
    15 XL330 housing geoms NAMED (name_servo_collision_geoms) so a contact
    sensor can tell "a servo hit the floor" from "the shell hit the floor".
  - SERVO-PROTECTION COSTS, all mjlab-style (>= 0, negative weight), all ≈ 0
    during clean walking so they price only falls and bad recoveries:
      servo_impact    — housing contact force above 2 N (the event that strips
                        gears: a servo case taking the landing)
      head_impact     — head-subtree floor force above 15 N (≈2× body weight:
                        pushing off the head to get up is quasi-static ~7 N and
                        stays FREE — the 2026-07 lesson that an ungated head
                        penalty taxed the recovery strategy; a face-plant is a
                        60 N spike, measured)
      trunk_impact    — trunk shell floor force above 20 N (same logic)
      servo_acc_spike — servo joint |accel| above 300 rad/s² (impact
                        back-driving loads the gear train through the reflected
                        rotor inertia; CPU falls peak 450–550 regardless of
                        limp strategy — the policy's lever is HOW it lands)
      servo_stall     — servos pushing > 0.4 N·m at < 0.5 rad/s (a limb pinned
                        under the body while the servo fights it: the
                        convulsion / gear-strip / overheat case)
      gentle_rise     — trunk |a_z| (self-negating, POSITIVE weight)
    Ramped 25% → 100% after the recovery economics kick in, so the recovery
    discovery window is not taxed by its own failed attempts.
  - TOPPLE PUSHES: a second push event (topple_push) with velocity kicks far
    beyond the walking DR (ramped ±0.6 → ±1.2 m/s; a 1 m/s Δv topples this
    robot ~100% of the time in the CPU baseline), so falls are frequent
    on-policy data rather than rare accidents.
  - Backlash twin: robot_allcollisions_backlash.xml (add_backlash.py, 2° total)
    → Mjlab-VelStand-*-Backlash-MicroDuck mirror the base model as required.
  - NOT modelled on purpose (user decision 2026-09-09): the daemon limp. If the
    policy finds a gentler strategy with full authority, better let it.

Run-1 lesson (wandb 4otqmkb4, killed @1098, headless eval of ckpt 750):
  The walk transferred (iter 100 = source-run tracking/upright) and the topple
  ramp produced falls, but 0 recoveries ever: 73% of eval env-steps fallen,
  fallen action rate 1/5 of upright, torque 1/3 → the policy learned to LIE
  STILL. Two causes, both fixed here:
  (1) ATTEMPT TAX. The warm-start collapse pinned action_rate_l2 at -1.0 from
      step 0 (-1.5..-2/step, the largest cost in the stack). With a flat -0.5
      fallen tax, thrashing costs more than waiting → "do nothing" wins (the
      AGENTS.md smoothness-after-discovery rule, hit from the other side).
      Fix: action_rate / torque_rate are ×FALLEN_SMOOTHNESS_SCALE (0.1) while
      tilt > 40° (action_rate_l2_fallen_scaled) — the walk keeps its full tax.
  (2) SPAWN HOLE. 79% of falls end ON THE SIDE, 20% face-up, 0% face-down; the
      prone init only knew face-down/face-up. Fix: side_prob in the prone slice.
  Also: recovery ramps pulled earlier (walk needs no bootstrap window) and the
  crouch slice enlarged.

Run-2 lesson (wandb 1bqctpkq, killed @1085, per-spawn battery of ckpt 1000):
  standing 98% / crouch→stand 97% / face-down, face-up, side 0% — still lies
  still (fallen |Δa| a quarter of upright). Relieving the attempt tax was not
  enough: the warm-started walk has action std ≈ 0.2, random flailing from
  lying never yields a partial rise, so the potential-based terms never pay →
  no gradient at all (the from-scratch velstand runs discovered recovery with
  std 1.0 flailing, at the cost of the walk). The deployed stand expert
  (69u48n8l@9750) run through the same battery: 100/100/95% (side never
  trained!) within ~1 s. Fix: PpoWithExpertBc — fallen-gated behavior cloning
  toward that frozen expert after each PPO update (distill.py). RL keeps
  shaping the fall itself and the last mile.

Run-3 lesson (wandb 4lflk7ii, @1060): IT STANDS UP from front and back — and
  the walk died at the first BC pass (iteration 8: 20 Adam steps at 1e-3 on a
  few hundred fallen frames; fall terminations 2 → 72 by iteration 12, then a
  falls→fallen-frames→more-BC loop; yaw tracking error 0.9 → 3.4 rad/s).
  Nothing constrained the shared weights on upright frames. Fix (distill.py):
  the warm-start WALK checkpoint is a second frozen teacher anchoring frames
  with tilt < 25°; stand expert on tilt > 35°; PPO alone in between and for
  everything the reward adds on top. BC lr 3e-4, min mini-batch 512. 40-iter
  check at 64 envs with 50% prone spawns + 1 m/s pushes: fallen frac 0.44 →
  0.33 while upright lin-vel error stayed 0.22 m/s (run 3's recipe destroyed
  the walk in 12 iterations under milder conditions). Impact costs were confirmed real but weak (face-plant
  spikes 129 N at 0.5% of steps ≈ -0.3 per fall vs ~7/step walking) — to be
  raised ×5 once recoveries exist, not before.

Run-4 (wandb 6op8a8u8) WORKS, on the robot too → published reference. Sim
  benchmark vs the deployed walk→limp→stand pipeline (3 seeds): recovers 88-95%
  vs 83-86% of push falls, 2.7 s vs 3.3 s median, zero servo-housing contact vs
  50 ms/fall, trunk impact 0 vs 14 N, stall halved; forward speed equal to the
  walk expert; head impact EQUAL (~32 N) — the open target. Turn-in-place yaw
  rate drifted 0.34 → 0.12 rad/s over training (parked, not critical).
  Robot feedback: (a) convulsions rising from the BACK after a real fall — in sim
  face-up LANDINGS after a push recover 58-77% vs 100% from a face-up SPAWN; the
  stand expert has the same hole (71%): a real fall leaves the legs anywhere,
  HOME-pose spawns never show that. (b) occasional backward overshoot after a
  front stand-up — NOT reproduced in sim (0/192 re-falls).

Runs 5-6 (axr82ws4, padquu42; resumed from 5999) — ROLLED BACK 2026-09-13:
  tried post-fall-like prone spawns (randomize_servo_joints_uniform, kept in
  mdp/, OFF here), servo_stall ×3, then fallen smoothness 0.4 / gentle_rise ×4
  / BC coef 0.3. Lessons: servo_stall ×3 made the rise BALLISTIC ("high torque at
  low velocity" IS a slow careful push-up) — robot overshoot + fall back; the
  stand expert is only 83% on randomized-joint face-up spawns and the student
  plateaued there (teacher ceiling); run 6 gave a mild push-recovery gain but
  face-up stayed at 85% and front stand-ups re-fell 9/190 (5999: 0/192), cause
  unknown. Not better than 5999 on the robot → back to this recipe.

Rough+backlash run 1 (wy8gcaus) — CATASTROPHIC, root cause FIXED in mdp/:
  every fallen-spawn function wrote an ABSOLUTE trunk z (0.05-0.09 m); rough env
  origins span 0-0.21 m (slope pyramids) → robots spawned inside the terrain
  from iter 700 (prone spawns on) → value loss 0.6 → 42, entropy 5 → 33. Spawn z
  is now origin-relative (_env_origin_z). The flat run with the same constants
  was stable throughout. Prod recipe = THIS task on
  Mjlab-VelStand-Rough-Backlash-MicroDuck, warm start from 6op8a8u8@5999.

REBASED (2026-07, audit follow-up) on the velocity recipe — the proven
walker — instead of the abandoned older recipe the old velstand used.
The 2026-07 audit found the old design starved the walk: only ~25% of
experience was clean commanded walking (2/3 prone resets + fallen envs farming
recovery reward for full 20 s episodes), the recovery rewards taxed the gait
(always-on posture double-counting, a bounce incentive from com_upward_velocity
below walk height), and the prone init dropped the robot from 0.20–0.25 m
(function defaults — a violent uncontrolled impact opening most episodes).

Design now:
  - Walk layer  = VelocityTask, verbatim. Everything the
    good walker has (tracking weights, air_time, turn-in-place bucket, fixed
    command ranges, DR/noise/obs) flows in by construction.
  - Robot       = all-collision standup XML (body can physically lie down).
  - Recovery    = a small reward layer GATED on actually-being-fallen
    (trunk z < 0.10 m OR tilt > 40°): contributes exactly zero during clean
    walking, steers only when down. upright_linear gives an orientation
    gradient everywhere; com_upward_velocity pays for rising. (The old
    com_height_recovery was dropped: flat/no-gradient inside its band and
    redundant with the two above — audit finding 3.)
  - Impact penalties (trunk/head) discourage hard landings, ungated.
  - joint_torque_rate_l2 (standup's proven anti-jitter) for transfer
    smoothness — penalizes torque CHANGE, never blocks the recovery flip.

Run-5 lesson (crouch endpoint): recoveries walked nicely but parked in a deep
crouch just past the 40° gates — every dense recovery term stops paying there,
and the recovery_success bounty demanded z > 0.105, above the policy's real
standing envelope (0.084–0.096), so it never fired. Fixes: (1) shared
"recovery complete" definition (tilt < 25° AND z > 0.09 — reachable) for the
bounty and (2) a fallen_tax hysteresis that keeps taxing after a fall until
that definition is met, and (3) height_progress — a potential-based Δz term
giving the crouch→stand last mile the dense gradient nothing else provides.

Run-6 lesson (still parked at 4k): fixing the economics wasn't enough — the
bounty fired (rising recovery_success curve) but stayed exploration-rare,
because the last mile got almost no on-policy DATA: a prone episode spends
most of its 5 s fallen budget getting TO the crouch, then fallen_too_long
recycles it right at the frontier. The old velstand learned recovery fast
precisely because 2/3 prone resets + 20 s episodes made fallen-state data
abundant (at the cost of the walk). Run-6 recovers that data density without
the starvation: (1) crouch_prob reverse-curriculum slice — reset directly
into random mid-recovery crouches, dense last-mile data from step 0; (2)
fallen timeout 5 → 8 s; (3) economics at 800 (walk is stable by ~750) and
the whole prone ramp pulled ~500 iters earlier.

Run-7 lesson (headless eval of run 6 vs run 5 @4k, 2026-07-21): the crouch
slice WORKED — run 6 stands truly vertical (tilt ≈1°, z ≈0.117) and recovers
94–97% from crouch inits — but prone recovery collapsed to 0% (run 5: gets up
from prone but parks at ~30°). Cause: run 6 turned on tax + bounty + prone +
crouch ALL at iter 800, deleting the tax-free natural-fall window (500→1200 in
run 5) where prone-flip exploration was cheap and the dense progress terms
alone taught it — run 5's recovery_success was already firing the moment its
weight turned on at 1200. With the tax live from 800 and hopeless prone
episodes bleeding -0.5/step for the full 8 s timeout, the run-3 avoidance/
freeze mechanism re-emerged for prone states while PPO capacity went to the
easy crouch-slice reward. Run-7: keep the crouch slice (validated) + 8 s
timeout, restore econ to 1200 and prone to the run-5 ramp (1500+), crouch
slice alone from 800 (harmless pre-econ: it just adds stand-tall data).

Phases (as before, but with a recovery backstop):
  Phase 1 (0 → 500 iters): `fell_over` termination active (70°) → clean
    walking first.
  Phase 2 (500+): fell_over disabled (limit → π) so falls become recovery
    opportunities — but `fallen_too_long` (5 s continuously down) recycles
    failed recoveries instead of letting them farm the full 20 s episode.
  Phase 3 (1500+): prone-init ramp: face-down first (easier), face-up mixed
    in later, capped at 45% prone so the walking data share stays ≥ ~55%
    (was 2/3 prone → ~25% walking share).
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import push_by_setting_velocity
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.core import layout
from mjlab_microduck.framework.features.domain_randomization import HEAD_BODY_NAMES
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.pose import StandingGatedPoseCommandCfg
from mjlab_microduck.mdp.curriculums.commands import pose_command_range_curriculum
from mjlab_microduck.mdp.curriculums.events import event_param_curriculum, push_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight, termination_param_curriculum
from mjlab_microduck.mdp.events.spawn_states import maybe_set_random_prone_orientation
from mjlab_microduck.mdp.rewards.command_tracking import body_pose_tracking_locomotion
from mjlab_microduck.mdp.rewards.locomotion import (
    body_impact_cost,
    track_yaw_rate_fine,
    upright_body_cmd_relative,
    variable_posture_body_relaxed,
)
from mjlab_microduck.mdp.rewards.posture import trunk_vertical_accel_penalty
from mjlab_microduck.mdp.rewards.recovery import (
    action_rate_l2_fallen_scaled,
    com_upward_velocity,
    fallen_state_penalty,
    feet_air_time_upright,
    height_progress,
    joint_torque_rate_l2_fallen_scaled,
    recovery_success,
    servo_acc_spike_penalty,
    servo_stall_penalty,
    upright_progress,
)
from mjlab_microduck.mdp.terminations.state import fallen_too_long
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG, SERVO_GEOM_SUFFIX
from mjlab_microduck.tasks.velstand.distill import PpoWithExpertBcCfg, default_bc_cfg
from mjlab_microduck.tasks.velocity.task import VelocityTask
from mjlab_microduck.tasks.velstand.settings import VelStandSettings

SERVO_SENSOR = "servo_ground_contact"
HEAD_SENSOR = "head_ground_contact"
TRUNK_SENSOR = "trunk_ground_contact"


def _ground_contact_sensor(name: str, mode: str, pattern: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode=mode, pattern=pattern, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
        num_slots=1,
    )


def _trunk_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("trunk_base",))


def _collapse_curricula_to_final(cfg: ManagerBasedRlEnvCfg) -> None:
    """Warm start: pin every inherited velocity curriculum at its final stage.

    Every velocity-recipe curriculum is a list of ``{"step": ..., ...}`` stage
    dicts under some ``*_stages`` param (weight_stages / standing_stages /
    range_stages / param_stages / push_stages). Keep only the last stage, at
    step 0, and — for reward_weight terms — also write the final weight into
    the reward cfg so step 0 itself already runs at the final value.
    """
    for name, term in cfg.curriculum.items():
        for key, val in list(term.params.items()):
            if isinstance(val, list) and val and all(isinstance(v, dict) and "step" in v for v in val):
                final = {**val[-1], "step": 0}
                term.params[key] = [final]
                if key == "weight_stages" and term.params.get("reward_name") in cfg.rewards:
                    cfg.rewards[term.params["reward_name"]].weight = final["weight"]


class VelStandTask(MicroduckTask):
    settings_cls = VelStandSettings
    settings: VelStandSettings

    def __init__(self, rough: bool = False, settings: VelStandSettings | None = None) -> None:
        super().__init__(settings)
        self.rough = rough
        self.task_id = f"Mjlab-VelStand-{'Rough' if rough else 'Flat'}-MicroDuck"

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        # Walk layer: the PROVEN velocity recipe, verbatim.
        cfg = VelocityTask(rough=self.rough).build(play)
        # Warm start: pin the inherited velocity curricula at their final stage
        # BEFORE adding velstand's own (which must still ramp).
        if self.settings.warm_start and not play:
            _collapse_curricula_to_final(cfg)
        return cfg

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # True full-collision model: the robot can lie on / push off any part, and
        # the servo housings are named so the impact sensor below can single them
        # out. 70 collision geoms (vs 11) → more simultaneous contacts in a pile-up;
        # the rough-terrain nconmax (200) is the right budget here on flat too.
        cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISIONS_ROBOT_CFG}
        cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 200)

        cfg.scene.sensors = tuple(cfg.scene.sensors) + (
            _ground_contact_sensor(SERVO_SENSOR, "geom", rf"^.*{SERVO_GEOM_SUFFIX}$"),
            _ground_contact_sensor(HEAD_SENSOR, "body", rf"^({'|'.join(HEAD_BODY_NAMES)})$"),
            _ground_contact_sensor(TRUNK_SENSOR, "body", "^trunk_base$"),
        )

    # ── Commands ──────────────────────────────────────────────────────────────

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.body_control:
            self._add_body_command(cfg)
        if s.yaw_fix:
            twist = cfg.commands["twist"]
            twist.rel_turn_in_place_envs = s.yaw_fix_turn_in_place_fraction
            twist.turn_in_place_min_frac = s.yaw_fix_turn_in_place_min_frac
        if s.anchor_yaw_remap:
            assert not s.yaw_fix, "the remap needs the turn frames ON the walk anchor"
            twist = cfg.commands["twist"]
            twist.rel_turn_in_place_envs = s.yaw_remap_turn_in_place_fraction
            twist.turn_in_place_min_frac = s.yaw_remap_turn_in_place_min_frac

    def _body_ranges(self, frac: float) -> tuple[tuple[float, float], ...]:
        s = self.settings
        a = s.body_cmd_max_angle * frac
        return (
            (-s.body_alive_xy, s.body_alive_xy),
            (-s.body_alive_xy, s.body_alive_xy),
            (s.body_cmd_z_range[0] * frac, s.body_cmd_z_range[1] * frac),
            (-a, a),
            (-a, a),
            (-s.body_alive_yaw, s.body_alive_yaw),
        )

    def _add_body_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Standing-only body pose control (see settings.body_control).

        Replaces the inherited body_pose command. Play widens the ranges (make_play).
        """
        s = self.settings
        old = cfg.commands["body_pose"]
        cfg.commands["body_pose"] = StandingGatedPoseCommandCfg(
            resampling_time_range=old.resampling_time_range,
            ranges=self._body_ranges(0.5),
            zero_command_prob=s.body_zero_cmd_prob,
            axis_zero_prob=(0.0, 0.0, s.body_z_zero_prob, 0.0, 0.0, 0.0),
            twist_command_name="twist",
        )
        assert list(cfg.commands).index("twist") < list(cfg.commands).index("body_pose"), "twist must be computed first"

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.body_control:
            self._add_body_rewards(cfg)
        if s.yaw_fix or s.anchor_yaw_remap:
            self._add_yaw_reward(cfg)
        self._gate_head_pose_bias(cfg)
        self._add_recovery_rewards(cfg)
        self._scale_smoothness_while_fallen(cfg)
        self._add_protection_costs(cfg)
        self._add_recovery_economics(cfg)

    def _add_body_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        cfg.rewards["body_pose_tracking"] = RewardTermCfg(
            func=body_pose_tracking_locomotion,
            weight=s.body_track_weight,
            params={
                "command_name": "body_pose",
                "nominal_height": s.body_nominal_z,
                "z_std": 0.01,
                "angle_std": math.radians(5),
                "axis_weights": (0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
                "standing_gate_command_name": "twist",
            },
        )
        pose = cfg.rewards["pose"]
        cfg.rewards["pose"] = RewardTermCfg(
            func=variable_posture_body_relaxed,
            weight=pose.weight,
            params={**pose.params, "std_body": s.body_pose_std, "body_command_name": "body_pose"},
        )
        up = cfg.rewards["upright"]
        cfg.rewards["upright"] = RewardTermCfg(
            func=upright_body_cmd_relative,
            weight=up.weight,
            params={"std": up.params["std"], "command_name": "body_pose", "asset_cfg": up.params["asset_cfg"]},
        )

    def _add_yaw_reward(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        cfg.rewards["track_yaw_fine"] = RewardTermCfg(
            func=track_yaw_rate_fine,
            weight=s.track_yaw_fine_weight,
            params={
                "std": s.track_yaw_fine_std,
                "command_name": cfg.rewards["track_angular_velocity"].params["command_name"],
            },
        )

    def _gate_head_pose_bias(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # velocity env's head_pose_bias flows in UNGATED (fine on a walk-only env —
        # fell_over terminates fallen episodes there). Velstand episodes SURVIVE
        # falls, so the ungated EMA would charge head "droop" all through the
        # ground phase — a flat tax on being fallen that the recovery economics
        # (runs 1-7) never priced in. Add the upright gate: error stops feeding the
        # EMA below z=0.09 / beyond 40° tilt (matching reward_gate_tilt_deg), so
        # the term prices exactly what it does in the velocity env — sustained droop while
        # actually standing/walking — and nothing during recovery.
        cfg.rewards["head_pose_bias"].params.update(
            {
                "gate_height_low": 0.09,
                "gate_height_high": 0.11,
                "gate_tilt_full_deg": 20.0,
                "gate_tilt_zero_deg": self.settings.reward_gate_tilt_deg,
            }
        )

    def _add_recovery_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # LESSON (runs 1/2/4 — sitting, lying, head-tripod): ANY positive reward for
        # BEING in a fallen-ish state gets farmed from some comfortable pose. The
        # orientation reward is therefore POTENTIAL-BASED (Δcos tilt): rising pays,
        # falling costs, holding anything pays zero. Unfarmable, ungated, and also
        # rewards catching a stumble while walking. (Run 4 specifically: removing
        # the head-impact penalty unlocked a head-tripod at ~55° farming the gated
        # +2·cos(tilt) — run 2 had only been protected from it by that penalty.)
        cfg.rewards["upright_progress"] = RewardTermCfg(
            func=upright_progress,
            weight=5.0,
            params={"asset_cfg": _trunk_cfg()},
        )
        # z-axis companion to upright_progress (run-5 crouch-endpoint lesson): the
        # crouch→stand last mile is mostly a HEIGHT change at modest tilt — where
        # Δcos(tilt) is tiny and the Gaussian upright/pose rewards are flat. Same
        # potential-based construction: unfarmable (holding/bobbing nets zero),
        # ungated, charges falls symmetrically. Full prone→stand rise (0.05 →
        # 0.115 m) collects Δ≈+0.065 × 30 ≈ +2; the crouch→stand mile ≈ +1.
        cfg.rewards["height_progress"] = RewardTermCfg(
            func=height_progress,
            weight=30.0,
            params={"asset_cfg": _trunk_cfg(), "ceiling": 0.115},
        )
        cfg.rewards["com_upward_velocity"] = RewardTermCfg(
            func=com_upward_velocity,
            weight=0.0,  # recovery term — ramped in at recovery_econ_kickin_iter
            params={
                "asset_cfg": _trunk_cfg(),
                # Height gate slightly above standing (standup uses 0.125) so the
                # rising reward keeps paying until fully up; the fallen gate is
                # what prevents gait-bounce farming, not this ceiling.
                "max_height": 0.125,
                # tilt-only gate: z=0.0 never triggers (see LESSON in settings.py)
                "gate_z_below": 0.0,
                "gate_tilt_above_deg": self.settings.reward_gate_tilt_deg,
            },
        )

    def _scale_smoothness_while_fallen(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        fallen = {"fallen_scale": s.fallen_smoothness_scale, "gate_tilt_above_deg": s.reward_gate_tilt_deg}
        # Standup's proven anti-jitter term: penalizes torque CHANGE (not magnitude
        # or rotation) → smooths transfer without blocking the recovery flip.
        # Run-1 fix (1): both smoothness taxes ×fallen_smoothness_scale while fallen.
        cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
            func=joint_torque_rate_l2_fallen_scaled,
            weight=-2e-3,
            params=dict(fallen),
        )
        action_rate = cfg.rewards["action_rate_l2"]
        cfg.rewards["action_rate_l2"] = RewardTermCfg(
            func=action_rate_l2_fallen_scaled,
            weight=action_rate.weight,
            params=dict(fallen),
        )

    def _protection_weights(self) -> tuple[tuple[str, float], ...]:
        s = self.settings
        return (
            ("servo_impact", s.servo_impact_weight),
            ("head_impact", s.head_impact_weight),
            ("trunk_impact", s.trunk_impact_weight),
            ("servo_acc_spike", s.servo_acc_spike_weight),
            ("servo_stall", s.servo_stall_weight),
            ("gentle_rise", s.gentle_rise_weight),
        )

    def _add_protection_costs(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Servo-protection costs (see module docstring).
        # 2026-07 lesson kept: the head penalty at -1.0 @ 2 N taxed the push-off-
        # with-the-head recovery. These thresholds sit ABOVE quasi-static push-off
        # loads (≈ body weight, 7 N) so only impact spikes are billed. All start at
        # protect_stage0_frac and ramp to full at protect_full_iter.
        s = self.settings
        terms = {
            "servo_impact": (body_impact_cost, {"sensor_name": SERVO_SENSOR, "threshold": s.servo_impact_thresh_n}),
            "head_impact": (body_impact_cost, {"sensor_name": HEAD_SENSOR, "threshold": s.head_impact_thresh_n}),
            "trunk_impact": (body_impact_cost, {"sensor_name": TRUNK_SENSOR, "threshold": s.trunk_impact_thresh_n}),
            "servo_acc_spike": (servo_acc_spike_penalty, {"acc_thresh": s.servo_acc_thresh}),
            "servo_stall": (
                servo_stall_penalty,
                {"torque_thresh": s.servo_stall_torque, "vel_thresh": s.servo_stall_vel},
            ),
            # ⚠️ POSITIVE weight: trunk_vertical_accel_penalty returns -|a_z| already.
            "gentle_rise": (trunk_vertical_accel_penalty, {}),
        }
        for name, full in self._protection_weights():
            func, params = terms[name]
            cfg.rewards[name] = RewardTermCfg(func=func, weight=full * s.protect_stage0_frac, params=params)

    def _add_recovery_economics(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # First-run lessons #3-#5.
        s = self.settings
        # air_time zeroed while fallen: a robot lying on its trunk can rhythmically
        # tap its feet through the swing window — the observed "shaking a leg" farm.
        air_time = cfg.rewards["air_time"]
        cfg.rewards["air_time"] = RewardTermCfg(
            func=feet_air_time_upright,
            weight=air_time.weight,
            params={**dict(air_time.params), "gate_tilt_above_deg": s.reward_gate_tilt_deg},
        )
        # Flat tax while fallen: lying still must be strictly worse than trying.
        # (Without it, waiting 5 s for the fallen_too_long recycle was rational —
        # recovery attempts cost action-rate/torque penalties, waiting cost 0.)
        cfg.rewards["fallen_tax"] = RewardTermCfg(
            func=fallen_state_penalty,
            weight=0.0,  # ramped to -0.5 at recovery_econ_kickin_iter (see curriculum)
            params={
                "asset_cfg": _trunk_cfg(),
                "gate_tilt_above_deg": s.reward_gate_tilt_deg,
                # Hysteresis (run-5 crouch-endpoint lesson): recoveries parked in a
                # deep crouch just under the 40° gate — past every recovery term's
                # gate, but short of standing. With release conditions matching the
                # recovery_success bounty (below), a fall keeps taxing until the
                # stand is actually FINISHED; the sub-40° crouch is no longer a
                # zero-cost rest state. Arms only on tilt > 40°, so normal gait is
                # never taxed.
                "release_tilt_below_deg": s.recovered_up_tilt_deg,
                "release_z_above": s.recovered_up_z,
            },
        )
        # One-shot bounty on a COMPLETED recovery (fallen ≥0.5 s → genuinely up),
        # with hysteresis so gate-oscillation pays nothing. The strong endpoint
        # signal the dense gated terms lack.
        cfg.rewards["recovery_success"] = RewardTermCfg(
            func=recovery_success,
            weight=0.0,  # ramped to +10 at recovery_econ_kickin_iter (see curriculum)
            params={
                "asset_cfg": _trunk_cfg(),
                "fallen_tilt_deg": s.reward_gate_tilt_deg,
                "min_fallen_s": 0.5,
                "up_tilt_deg": s.recovered_up_tilt_deg,
                "up_z": s.recovered_up_z,  # was 0.105 — unreachable, see settings.py
            },
        )

    # ── Events and terminations ───────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_prone_init(cfg)
        # Topple pushes (docstring): the velocity env's push_robot (±0.3 m/s) trains
        # stumble recovery; this one trains FALLING. Range ramped by topple_push_range.
        cfg.events["topple_push"] = EventTermCfg(
            func=push_by_setting_velocity,
            mode="interval",
            interval_range_s=self.settings.topple_push_interval_s,
            params={
                "velocity_range": self.settings.topple_push_stages[0]["velocity_range"],
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    def _add_prone_init(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # z fix (audit BUG): the function defaults were 0.20–0.25 m — a 15–20 cm
        # free-fall opening every prone episode. Face-down trunk rests at ~0.044 m;
        # spawn just above the ground instead.
        cfg.events["random_prone_init"] = EventTermCfg(
            func=maybe_set_random_prone_orientation,
            mode="reset",
            params={
                "prone_prob": 0.0,  # ramped by the prone_init_prob curriculum
                "face_down_prob": 1.0,
                "side_prob": self.settings.prone_side_prob,
                "prone_z_min": 0.05,
                "prone_z_max": 0.09,
                "crouch_prob": 0.0,  # ramped by the prone_init_prob curriculum
                **self._spawn_coverage_params(),
            },
        )

    def _spawn_coverage_params(self) -> dict:
        """Stand-up coverage spawns. Not in the curriculum stages, so
        event_param_curriculum's shallow merge leaves them as set here."""
        s = self.settings
        if s.wide_spawns:
            return {
                "joint_random_prob": s.wide_joint_random_prob,
                "joint_range_frac": s.wide_joint_range_frac,
                "so3_prob": s.wide_so3_prob,
                "sit_prob": s.wide_sit_prob,
                "sit_params": {
                    "sitting_joint_overrides": s.sit_joint_overrides,
                    "sitting_joint_noise_std": 0.15,
                    "sitting_tilt_max": math.radians(20),
                    "sitting_z_min": 0.06,
                    "sitting_z_max": 0.09,
                },
            }
        if s.random_joint_spawn_range_frac is None:
            return {}
        return {
            "joint_random_prob": s.random_joint_spawn_prob,
            "joint_range_frac": s.random_joint_spawn_range_frac,
        }

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Failed-recovery backstop (see module docstring, Phase 2).
        s = self.settings
        cfg.terminations["fallen_too_long"] = TerminationTermCfg(
            func=fallen_too_long,
            time_out=False,
            params={
                "gate_z_below": s.term_gate_z,
                "gate_tilt_above_deg": s.term_gate_tilt_deg,
                "max_duration_s": s.fallen_timeout_s,
            },
        )

    # ── Curriculum, play ──────────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # The train-only curricula are dropped again in make_play.
        s = self.settings
        if s.body_control:
            self._add_body_range_curriculum(cfg)
        self._add_phase_curricula(cfg)
        self._add_recovery_weight_curricula(cfg)

    def _add_body_range_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Replaces the inherited body_pose_range curriculum.
        cfg.curriculum.pop("body_pose_range", None)
        cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
            func=pose_command_range_curriculum,
            params={
                "command_name": "body_pose",
                "range_stages": [
                    {"step": it * NUM_STEPS_PER_ENV, "ranges": self._body_ranges(f)}
                    for it, f in zip(self.settings.body_range_stages_iters, (0.5, 1.0), strict=True)
                ],
            },
        )

    def _add_phase_curricula(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Phase 1 → 2: disable fell_over (limit 70° → 180°) so falls become
        # recovery training instead of episode ends.
        cfg.curriculum["fell_over_disable"] = CurriculumTermCfg(
            func=termination_param_curriculum,
            params={
                "term_name": "fell_over",
                "param_stages": [
                    {"step": 0, "params": {"limit_angle": math.radians(70.0)}},
                    {"step": s.fell_over_disable_iter * NUM_STEPS_PER_ENV, "params": {"limit_angle": math.pi}},
                ],
            },
        )

        # Phase 3: prone-init ramp (face-down first, face-up later, capped 45%).
        cfg.curriculum["prone_init_prob"] = CurriculumTermCfg(
            func=event_param_curriculum,
            params={
                "event_name": "random_prone_init",
                "param_stages": s.prone_ramp_stages,
            },
        )

    def _weight_curriculum(self, reward_name: str, before: float, step_iter: int, after: float) -> CurriculumTermCfg:
        return CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": reward_name,
                "weight_stages": [
                    {"step": 0, "weight": before},
                    {"step": step_iter * NUM_STEPS_PER_ENV, "weight": after},
                ],
            },
        )

    def _add_recovery_weight_curricula(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        econ = s.recovery_econ_kickin_iter
        # Recovery economics ramp: tax + bounty OFF until the walk is established
        # (see recovery_econ_kickin_iter — run-3 crouch-freeze lesson).
        cfg.curriculum["fallen_tax_weight"] = self._weight_curriculum("fallen_tax", 0.0, econ, -0.5)
        cfg.curriculum["recovery_success_weight"] = self._weight_curriculum("recovery_success", 0.0, econ, 10.0)
        cfg.curriculum["topple_push_range"] = CurriculumTermCfg(
            func=push_curriculum,
            params={"event_name": "topple_push", "push_stages": s.topple_push_stages},
        )
        for name, full in self._protection_weights():
            cfg.curriculum[f"{name}_weight"] = self._weight_curriculum(
                name, full * s.protect_stage0_frac, s.protect_full_iter, full
            )
        cfg.curriculum["com_upward_weight"] = self._weight_curriculum("com_upward_velocity", 0.0, econ, 2.0)

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # In play mode the curriculum doesn't run, so the fall-termination disable
        # never fires — just delete the termination outright.
        cfg.terminations.pop("fell_over", None)
        del cfg.curriculum["fell_over_disable"]
        if s.body_control:
            cfg.commands["body_pose"].ranges = self._body_ranges(1.0)
            del cfg.curriculum["body_pose_range"]
        # Full-strength topple pushes, more often.
        cfg.events["topple_push"].interval_range_s = (1.0, 2.0)
        cfg.events["topple_push"].params["velocity_range"] = s.topple_push_stages[-1]["velocity_range"]
        del cfg.curriculum["topple_push_range"]

    # ── PPO ───────────────────────────────────────────────────────────────────

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(
            "velstand",
            max_iterations=self.settings.max_iterations,
            algorithm_cls=PpoWithExpertBcCfg,
            bc_cfg=self._bc_cfg(),
        )

    def _bc_cfg(self) -> dict | None:
        """The distillation teachers (walk anchor + stand expert), see distill.py."""
        s = self.settings
        if not s.expert_bc:
            return None
        bc = {**default_bc_cfg(), "coef": s.expert_bc_coef, "gate_tilt_deg": s.expert_bc_gate_tilt_deg}
        if s.body_control:
            bc["body_slice"] = layout.OBS["body_pose"]
        if s.yaw_fix:
            bc["unanchor_turn_in_place"] = True
        if s.anchor_yaw_remap:
            bc["anchor_yaw_remap"] = s.anchor_yaw_remap_table
        if s.joint_masked_teacher:
            bc["expert_mask_cols"] = s.teacher_mask_cols
            bc["expert_mask_tilt_deg"] = s.teacher_mask_tilt_deg
        if s.baseline_stand_teacher:
            bc.update(
                wandb_run_path=s.stand_teacher_wandb,
                checkpoint_name=s.stand_teacher_checkpoint,
                hf_checkpoint=None,
                checkpoint_path=None,
            )
        bc["max_teacher_head_yaw"] = s.teacher_max_head_yaw
        return bc
