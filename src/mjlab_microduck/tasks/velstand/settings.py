"""Tunable numbers of the VelStand task.

Phase boundaries are PPO iterations (the env step counter scales by
num_steps_per_env=24). For `random_joint_spawn_range_frac`, None switches the
random-joint spawns off.
"""

import math
from dataclasses import dataclass, field

from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV

Range = tuple[float, float]

# Leg pose stds while a body command is active (standing). The standing stds (hip_roll
# 0.05, knee/hip_pitch 0.15, ankle 0.1) priced a 10° commanded roll at -0.85/step.
BODY_POSE_STD = {
    r".*hip_yaw.*": 0.1,
    r".*hip_roll.*": 0.25,
    r".*hip_pitch.*": 0.4,
    r".*knee.*": 0.4,
    r".*ankle.*": 0.3,
}

# Teacher-side yaw remap table, see VelStandSettings.anchor_yaw_remap. Rows = |v_xy|
# knots, columns = target |wz| knots, values = fed |wz|; "pos"/"neg" per turn direction.
ANCHOR_YAW_REMAP = {
    "lin": (0.0, 0.1, 0.2, 0.3, 0.4),
    "targets": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "pos": (
        (0.75, 0.89, 1.00, 1.06, 1.11, 1.17, 1.25, 1.38, 1.67, 1.95),
        (0.80, 0.85, 0.89, 0.94, 0.99, 1.12, 1.27, 1.39, 1.67, 1.87),
        (0.28, 0.45, 0.55, 0.68, 0.86, 1.06, 1.26, 1.44, 1.55, 1.85),
        (0.21, 0.32, 0.47, 0.68, 0.86, 1.05, 1.23, 1.39, 1.51, 1.77),
        (0.19, 0.39, 0.62, 0.72, 0.82, 0.97, 1.25, 1.37, 1.51, 1.72),
    ),
    "neg": (
        (0.90, 1.01, 1.07, 1.13, 1.19, 1.31, 1.46, 1.70, 1.94, 2.16),
        (0.71, 0.81, 0.89, 0.96, 1.08, 1.29, 1.49, 1.67, 1.88, 2.08),
        (0.25, 0.49, 0.67, 0.80, 1.04, 1.17, 1.41, 1.58, 1.81, 1.90),
        (0.23, 0.38, 0.60, 0.77, 0.92, 1.10, 1.33, 1.49, 1.62, 1.83),
        (0.17, 0.30, 0.44, 0.64, 0.85, 1.02, 1.15, 1.42, 1.60, 1.73),
    ),
}

_J = layout.JOINT_NAMES.index
# sitstand's stable SIT keyframe (servo indices, by name: the mouth shifted the right leg)
SIT_JOINT_OVERRIDES = {
    _J("left_hip_roll"): 0.0,
    _J("left_hip_pitch"): -0.4079,
    _J("left_knee"): 1.35,
    _J("left_ankle"): 0.0,
    _J("right_hip_roll"): 0.0,
    _J("right_hip_pitch"): 0.4079,
    _J("right_knee"): -1.35,
    _J("right_ankle"): 0.0,
}


@dataclass(frozen=True)
class VelStandSettings(TaskSettings):
    # ── Warm start ────────────────────────────────────────────────────────────
    # Warm start from the deployed walk (see task.py docstring). Collapses every
    # velocity-recipe curriculum to its final stage so the loaded walk is trained
    # under the conditions it was trained under. Set False to train from scratch
    # with the original from-scratch schedule (the phase boundaries scale up).
    warm_start: bool = True
    warm_start_run: str = "pollen-robotics/mjlab_microduck/441tzs6d"  # alpha_walking.onnx
    warm_start_checkpoint: str = "model_3750.pt"

    # ── Fallen gates ──────────────────────────────────────────────────────────
    # LESSON (first rebase training run): the recovery REWARDS must
    # gate on TILT ONLY. Gating them on low height too made SITTING (z≈0.07, trunk
    # upright) open the gate → the policy learned to sit and farm upright_linear
    # while bobbing for com_upward_velocity and shaking its legs through the
    # air_time window. Gating a positive reward on a bad state rewards entering
    # the state. Tilt>40° can't be farmed from a comfortable pose — you're
    # genuinely toppled. The TERMINATION keeps the z-condition so sitters and
    # stuck-low envs get recycled (terminated) rather than paid.
    reward_gate_tilt_deg: float = 40.0  # recovery rewards: fallen = tilt > 40° ONLY
    # TERM z-gate at 0.08, NOT 0.10 (run-3 lesson): a normally wobbling upright
    # robot dips to z=0.084-0.096 — 0.10 sits inside the early-learning envelope
    # and recycled crouch-walking explorers every 5 s. 0.08 still catches sitting
    # (z≈0.07) and prone (z≈0.05).
    term_gate_z: float = 0.08  # fallen_too_long: z < 0.08 OR tilt > 40°
    term_gate_tilt_deg: float = 40.0
    # Failed-recovery backstop: continuously fallen this long → terminate/reset.
    # Run-6: 5 s → 8 s. At 5 s a face-down recovery spent most of its budget
    # getting TO the deep crouch and was recycled right at the frontier — almost
    # no on-policy data for the crouch→stand last mile.
    fallen_timeout_s: float = 8.0

    # "Recovery COMPLETE" definition — shared by the recovery_success bounty and
    # the fallen_tax release (run-5 crouch-endpoint lesson). z threshold must sit
    # INSIDE the policy's real standing envelope: run 3 measured a normally
    # wobbling upright robot at z ≈ 0.084–0.096, and the full STAND keyframe
    # settles at ≈ 0.117. The old up_z=0.105 demanded standing TALLER than the
    # policy ever is in practice → the bounty never fired → recoveries converged
    # to a deep crouch just past the 40° gates (where every dense recovery term
    # stops paying) instead of finishing the stand. 0.09 is reachable every stand
    # yet still 2 cm above sitting (z ≈ 0.07) and 4 cm above prone (z ≈ 0.05).
    recovered_up_tilt_deg: float = 25.0
    recovered_up_z: float = 0.09

    # ── Expert BC (the stand teacher) ─────────────────────────────────────────
    # Run-2 fix (1bqctpkq, 0 recoveries @1085 even with the attempt tax relieved):
    # distill the deployed stand expert into the fallen frames (see distill.py).
    # The expert recovers 100% face-down/up and 95% side on this model in ~1 s.
    expert_bc: bool = True
    expert_bc_coef: float = 1.0
    expert_bc_gate_tilt_deg: float = 35.0
    # Stand teacher on the 2026-12 model. alpha_stand (69u48n8l@9750, the default teacher)
    # was trained on the old, 11 % lighter model; on the new one it gets up WORSE than the
    # baseline student it teaches (velstand_bench, 128 envs: random-joint face-up / side
    # 80 / 83 % vs 89 / 91 %, HOME face-up / side 92 / 88 % vs 100 / 100 %, p90 get-up 4.0 s
    # vs 1.4 s), and every fine-tune (VS-1 with the mouth, VS-2 without) drifted toward it:
    # -8-12 points of get-up. The baseline itself (velstand_metalgears_2999 = j3tf601c@2999,
    # robot-tested) teaches the fallen frames instead; it is a legacy 61->14 policy, extended
    # on load like any teacher. The walk anchor is unchanged.
    baseline_stand_teacher: bool = True
    stand_teacher_wandb: str = "pollen-robotics/mjlab_microduck/j3tf601c"
    stand_teacher_checkpoint: str = "model_2999.pt"
    # Both teachers saw head-yaw commands up to the old cap (1.40 rad); beyond it their labels
    # are out of distribution (the head-yaw range is now ±2.96), so those frames go to PPO.
    teacher_max_head_yaw: float = 1.40

    # ── Body control ──────────────────────────────────────────────────────────
    # Body control (2026-10, branch improve_velstand2). The deployed velstand ignores
    # body commands entirely (measured: 0 mm / 0° response — the inherited velocity
    # recipe keeps body_pose at weight 0 with ±5 mm/±0.05 alive ranges, and the walk
    # anchor pins standing to alpha_walking, which never learned it). The old pipeline's
    # alpha_stand tracks roll/pitch (9.2-9.5° for 10°) but not z (+1 cm → +3.7 mm,
    # crouch → 0). So:
    #   - command only while STANDING (StandingGatedPoseCommand: exact zero while
    #     walking = deployment), 30 % all-zero bucket so plain standing stays trained;
    #   - tilt-only frames (z == 0, body_z_zero_prob of them) → stand-expert BC;
    #     z frames → PPO only (alpha_stand cannot crouch); both off the walk anchor
    #     (distill.py body routing — separable: the command is in the obs);
    #   - standing-gated z/roll/pitch tracking reward + upright made command-relative
    #     (identical for walking / zero command).
    body_control: bool = True
    body_nominal_z: float = 0.116  # measured: standing trunk z on allcollisions (fhathosb 0.1158, alpha_stand 0.1157)
    body_cmd_max_angle: float = math.radians(12)  # ≈ alpha_stand's trained range (normalizer std 0.10 rad)
    body_cmd_z_range: Range = (-0.025, 0.010)  # crouch room below HOME, ~1 cm extension above
    body_alive_xy: float = 0.002  # x/y/yaw untracked: tiny ranges inside alpha_stand's normalizer
    body_alive_yaw: float = 0.02
    body_zero_cmd_prob: float = 0.3
    body_z_zero_prob: float = 0.5  # share of body commands that are tilt-only (→ teachable)
    body_track_weight: float = 2.0
    body_range_stages_iters: tuple[int, int] = (0, 300)  # half range → full range (warm start: iters of THIS run)
    body_pose_std: dict[str, float] = field(default_factory=lambda: BODY_POSE_STD)

    # ── Yaw ───────────────────────────────────────────────────────────────────
    # Yaw dead zone fix (2026-10-01). Robot: "still very bad at turning". j4i6yoq2@1250
    # in sim: in-place 0.3 / 0.6 rad/s → 0.00 / 0.07, 1.0 → 0.45. Counterfactual (same
    # policy fed a bigger yaw cmd so it steps + turns, reward at the TRUE cmd): standing
    # still WAS the reward optimum at 0.3 and turning won by only 4 % at 0.6 — the stock
    # yaw std 0.71 is loose at small errors and mjlab's term mixes in the roll/pitch rates
    # stepping creates. Fixes:
    #   - ADD a yaw-only fine term (std 0.35, weight 2) next to the unchanged stock term.
    #     Run sape62zb REPLACED the stock term with the sharp one instead: turning got WORSE
    #     (1.0 rad/s 0.42 → 0.16 @1500) — no gradient at the policy's 0.6 rad/s error.
    #     Additive margins: 0.6 rad/s +0.33 → +0.97/step, 1.0 +0.62 → +1.05;
    #   - turn-in-place bucket samples |wz| from 0.1 (was 0.4: in-place yaw < 0.4 never trained);
    #   - turn-in-place frames off the walk anchor (alpha_walking has this exact dead zone).
    # OFF — both runs with it LOST turning (sape62zb: replaced term; brkpcnn8: additive term;
    # in-place ±1.0 rad/s 0.39/−0.36 → ~0.2-0.3 within 250 iters, 0.3/0.6 still ≈0). Common
    # factor = the unanchored turn frames: the walk anchor is the turning floor and PPO does
    # not discover slow turning even with positive reward margins. What actually works is a
    # COMMAND REMAP: the policy turns monotonically when fed a larger yaw (fed 1.0/1.5/2.0 →
    # 0.40/0.80/1.09 rad/s in place, no falls); runtime fed = sign(c)·(0.33 + |c|/0.6) makes
    # v7 (j4i6yoq2@1250) track 0.5-1.0 rad/s in sim (see docs/velstand_policy.md). Kept OFF
    # so the recipe reproduces the published v7 one (commit 53fb7d1).
    yaw_fix: bool = False
    track_yaw_fine_std: float = 0.35  # also used by anchor_yaw_remap
    track_yaw_fine_weight: float = 2.0  # also used by anchor_yaw_remap
    yaw_fix_turn_in_place_fraction: float = 0.2  # velocity recipe: 0.15
    yaw_fix_turn_in_place_min_frac: float = 0.1  # velocity recipe: 0.4

    # Teacher-side yaw remap (2026-10-12). Robot (qz5g3bwi@1750, good stand-up): "still
    # pretty bad at yaw turning". Sim (velstand_yaw_probe.py, backlash): in place 0.3 / 0.6
    # → 0.00 / ±0.05 rad/s, 1.0 → 0.34 / −0.42; walking 0.2 m/s ≈ half the command — and the
    # WALK ANCHOR has the same curve (in place 0.6 → 0.01, 1.0 → 0.35 / −0.19), which BC
    # coef 1.0 copies. Both turn monotonically when fed a bigger yaw (no falls up to 2.4).
    # Unanchoring turn frames lost turning twice (yaw_fix runs above), so instead the
    # anchor is fed the command that makes IT turn at the student's commanded rate: inverse
    # of its measured response (claude_experiments/calibrate_walk_yaw.py --backlash, 441tzs6d
    # @3750 as distill loads it, 8 envs per cell, 0 falls; table ANCHOR_YAW_REMAP above, the
    # anchor is asymmetric). Standing and straight walking (wz = 0) are unchanged, fallen
    # frames use the stand expert → the stand-up is untouched. Plus the fine yaw-only term
    # (reward agrees with the labels; the stock term preferred standing still at 0.3 in
    # place) and a turn-in-place bucket reaching down to 0.2 rad/s.
    anchor_yaw_remap: bool = True  # 2026-11: v7 + remap only (plain resume from j4i6yoq2@1250); OFF = Hub v7/v9 recipe
    anchor_yaw_remap_table: dict[str, tuple] = field(default_factory=lambda: ANCHOR_YAW_REMAP)
    yaw_remap_turn_in_place_fraction: float = 0.2  # velocity recipe: 0.15
    yaw_remap_turn_in_place_min_frac: float = 0.2  # velocity recipe: 0.4 (in-place |wz| < 0.4 never trained)

    # ── Stand-up coverage ─────────────────────────────────────────────────────
    # Stand-up coverage (2026-10-07, branch improve_standup_velstand). Robot: get-ups
    # sometimes fail, and the robot sometimes stays stuck without trying again.
    # Measured on v7 (j4i6yoq2@1250, claude_experiments/velstand_rise_battery.py,
    # backlash, 12 s, 256 starts per family): 100 % from the ±90° HOME-joint spawns
    # training uses, but face-up with random joints 74 % (26 % STUCK = not trying),
    # side 86 %, random orientation 89 %, sitting 88 %. Every stuck v7 run on the back
    # ends in ONE attractor that the policy actively holds: tilt ~96°, head_yaw
    # commanded to −1.56 rad (always negative), left hip_roll driven into its limit.
    # A face-up start with only head_yaw at −1.0..−1.7 freezes 17 % (+yaw: 0 %).
    # alpha_stand has the same attractor (50-70 % of its own stuck runs) and the
    # student copies it at BC coef 1.0 (runs 5/6 plateaued at the teacher's ceiling
    # on post-fall spawns for the same reason). Fixes:
    #   - JOINT-MASKED TEACHER: on frames tilted beyond teacher_mask_tilt_deg the stand
    #     expert is fed the obs with EVERY joint pos / vel / last action zeroed (= "you
    #     are at HOME"), so its label only depends on ang_vel + gravity there: the
    #     HOME-pose rise sequence it does reliably, whatever the actual joints are.
    #     Gate at 75°, NOT the 35° BC gate (the expert needs its joints for the end of
    #     the rise). A pure function of the obs, so BC labels stay consistent.
    #     Emulated closed-loop on alpha_stand (backlash, 256 starts/family): ±90° HOME
    #     spawns 97-100 %, random-joint face-up 89 → 93 %, random orientation 91 → 95 %,
    #     limp power-on 91 → 96 %, sitting 87 → 95 %, AND gentler: rise peak |ω| from the
    #     back 10.7 → 6.7 rad/s, t_rec p90 4.1 → 2.3 s.
    #     HEAD-ONLY MASK FAILED (run s4jdgkux = head cols masked above 60°, resumed from
    #     j4i6@1250): its own emulation looked fine (rj face-up 90 → 95 %), but the
    #     student froze MORE (rj face-up 74 → 55 %, ±90° side 100 → 89 %) in the same
    #     leg attractor with head_yaw moved −1.66 → −0.96. The head-masked teacher
    #     agrees with the student there (label gap 0.03 rad) and, handed control,
    #     rescues nobody; the all-joint-masked teacher at 75° rescues 98-99 % of those
    #     states. The attractor lives in the teacher's response to the LEG config.
    #     FAILED FIRST TRY (local 400 iters from j4i6@1250): dropping the teacher label
    #     on envs down > 3 s (PPO alone there) made it WORSE everywhere (rj face-up
    #     74 → 62 %, even ±90° side 100 → 88 %): with no label, PPO's cheapest answer in
    #     a hard state is to lie still (the fallen tax is paid either way) and that
    #     spread to nearby states — the run-1/2 lesson again;
    #   - WIDER SPAWNS in the same 45 % prone slice: random servo joints (head
    #     included) on half of it, a quarter of it at a uniformly random orientation,
    #     plus a small sitting slice — the states where the freeze happens.
    joint_masked_teacher: bool = False  # v8 only; OFF = Hub v7/v9 recipe
    teacher_mask_tilt_deg: float = 75.0
    # Flat actor obs: ang_vel, gravity, then joint pos / vel / last action (6:51 with the mouth).
    teacher_mask_cols: tuple[int, ...] = tuple(range(*layout.JOINT_BLOCKS))
    wide_spawns: bool = False  # v8 only; OFF = Hub v7/v9 recipe
    wide_joint_random_prob: float = 0.5  # share of the prone slice with random servo joints
    wide_joint_range_frac: float = 0.9
    wide_so3_prob: float = 0.25  # share of the prone slice at a uniformly random orientation (always random joints)
    wide_sit_prob: float = 0.05  # exclusive sitting slice (of all resets)
    sit_joint_overrides: dict[int, float] = field(default_factory=lambda: SIT_JOINT_OVERRIDES)

    # Random-joint fallen spawns (2026-12, run VS-4). Training only spawned fallen robots
    # with HOME joints; the get-up from random joint positions (what a real fall leaves)
    # was generalization, and every fine-tune on the new model lost 8-12 points of it
    # (velstand_bench: 78-85 % vs the baseline's 91-93 %), whatever the teacher (VS-3).
    # Half of the prone slice now starts with every servo joint uniform over 90 % of its
    # range. Only this piece of wide_spawns (no random orientation, no sitting slice);
    # ignored when wide_spawns is on.
    random_joint_spawn_prob: float = 0.5
    random_joint_spawn_range_frac: float | None = 0.9

    # ── Smoothness while fallen ───────────────────────────────────────────────
    # Run-1 fix (1): smoothness taxes scaled down while fallen so get-up attempts
    # are affordable; full weight while upright (the walk's smoothness is untouched).
    fallen_smoothness_scale: float = 0.1

    # ── Servo protection ──────────────────────────────────────────────────────
    # Costs ramp (see task.py docstring). 25% from step 0 keeps the gradient
    # alive; full weight after the recovery economics are in place.
    protect_delay_iters: int = 400  # after the recovery economics kick in
    protect_stage0_frac: float = 0.25
    servo_impact_weight: float = -0.02  # per N above 2 N on servo housings, per step
    head_impact_weight: float = -0.01  # per N above 15 N on the head subtree
    trunk_impact_weight: float = -0.01  # per N above 20 N on the trunk shell
    servo_acc_spike_weight: float = -1e-3  # per rad/s² above 300 (summed over servos)
    servo_stall_weight: float = -0.05  # per stalled servo per step
    gentle_rise_weight: float = 0.005  # POSITIVE: trunk_vertical_accel_penalty is self-negating
    servo_impact_thresh_n: float = 2.0
    head_impact_thresh_n: float = 15.0
    trunk_impact_thresh_n: float = 20.0
    servo_acc_thresh: float = 300.0
    servo_stall_torque: float = 0.4
    servo_stall_vel: float = 0.5

    # ── Topple pushes ─────────────────────────────────────────────────────────
    # Velocity kicks big enough to knock the robot over, so falling (and therefore
    # protective landing + recovery) gets dense on-policy data.
    topple_push_interval_s: Range = (4.0, 8.0)
    # ±m/s: at step 0, once fell_over is off, then at the two late iterations.
    topple_push_magnitudes: tuple[float, float, float, float] = (0.3, 0.6, 0.9, 1.2)
    topple_push_late_iters: tuple[int, int] = (400, 800)

    # ── Prone + crouch init ramp (phase 3) ────────────────────────────────────
    # Prone capped at 45% (was 2/3 — starved the walk); face-down first (easier
    # recovery), face-up mixed in later.
    # Run-6: crouch_prob adds a REVERSE-CURRICULUM slice — envs reset directly
    # into random mid-recovery crouches (see set_random_crouch_state) so the
    # last mile gets dense data instead of only being reached at the tail of rare
    # good rollouts. Run-7: back to the run-5 prone schedule (prone AFTER econ,
    # which is AFTER a tax-free natural-fall window — see econ note below); run 6
    # started prone+econ together at 800 and prone recovery never bootstrapped.
    # Crouch slice alone starts at 800: near-upright states, tax-free until econ,
    # and it doubles as full-stand posture data (run 6 stood truly vertical).
    # Warm start: same shape, sooner (the walk needs no bootstrap window). Run-1
    # fix (2): side_prob puts that fraction of the prone slice ON A SIDE (the
    # dominant natural fall end-state, 79% in eval); the rest splits by face_down_prob.
    # Crouch slice 0.15 → 0.20 and from iter 150: it doubles as stand-tall data.
    prone_iters_warm: tuple[int, int, int, int] = (150, 700, 1000, 1400)
    prone_iters_scratch: tuple[int, int, int, int] = (800, 1500, 2000, 2500)
    prone_side_prob: float = 0.5
    # (prone_prob, face_down_prob, crouch_prob): at step 0, then at each prone iteration.
    prone_ramp: tuple[tuple[float, float, float], ...] = (
        (0.00, 1.0, 0.00),
        (0.00, 1.0, 0.20),
        (0.15, 0.80, 0.20),
        (0.30, 0.65, 0.20),
        (0.45, 0.50, 0.20),
    )

    max_iterations: int = 6_000

    # ── Phase boundaries ──────────────────────────────────────────────────────

    @property
    def fell_over_disable_iter(self) -> int:
        # Warm start: the walk exists at iter 0, so fell_over only needs a short
        # adaptation window to the all-collisions model before falls become data.
        return 100 if self.warm_start else 500

    @property
    def recovery_econ_kickin_iter(self) -> int:
        # The tax and bounty exist FOR THE RECOVERY PHASE. Run-3 lesson: fallen_tax
        # active from step 0 (dense, -0.5) taught "avoid tilt at all costs" within ~25
        # iters → crouch-freeze local optimum before walking could bootstrap (ep_len
        # pinned at the 5 s recycle, air_time never grew). Run-6 tried 800 ("walk is
        # stable by ~750") and prone recovery never bootstrapped — 1200 was never
        # about the walk; it bought a TAX-FREE window (fell_over off at 500 → econ on
        # at 1200) where natural-fall get-up attempts cost nothing and the dense
        # progress terms alone could teach them. Run-7 restores it.
        return 600 if self.warm_start else 1200

    @property
    def protect_full_iter(self) -> int:
        return self.recovery_econ_kickin_iter + self.protect_delay_iters

    # ── Curriculum stages ─────────────────────────────────────────────────────

    @property
    def topple_push_stages(self) -> list[dict]:
        # Ramp starts once fell_over is off (a topple before that is just a reset).
        iters = (0, self.fell_over_disable_iter, *self.topple_push_late_iters)
        return [
            {"step": iteration * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-v, v), "y": (-v, v)}}
            for iteration, v in zip(iters, self.topple_push_magnitudes, strict=True)
        ]

    @property
    def prone_ramp_stages(self) -> list[dict]:
        iters = (0, *(self.prone_iters_warm if self.warm_start else self.prone_iters_scratch))
        return [
            {
                "step": iteration * NUM_STEPS_PER_ENV,
                "params": {
                    "prone_prob": prone,
                    "face_down_prob": face_down,
                    "side_prob": self.prone_side_prob,
                    "crouch_prob": crouch,
                },
            }
            for iteration, (prone, face_down, crouch) in zip(iters, self.prone_ramp, strict=True)
        ]
