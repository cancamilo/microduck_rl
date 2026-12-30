"""Put the rehearsal together: options, simulator, policies, start banner, viewer."""

import math

from mjlab_microduck.deploy import simulator
from mjlab_microduck.deploy.cli import parse_args, parse_delay
from mjlab_microduck.deploy.constants import (
    BODY_CMD_MAX_ANGLE,
    BODY_CMD_MAX_Z,
    MICRODUCK_BALL_XML,
    MICRODUCK_ROLLERS_XML,
    MICRODUCK_XML,
)
from mjlab_microduck.deploy.inference import PolicyInference
from mjlab_microduck.deploy.key_bindings import print_controls
from mjlab_microduck.deploy.viewer_loop import ViewerLoop


def _scene_path(args):
    """Kick policies get a scene with a ball to kick. --scene overrides everything
    (any scene whose robot has the standard 14-servo layout works, e.g.
    scene_allcollisions.xml)."""
    if args.scene:
        return args.scene
    if args.roller:
        return MICRODUCK_ROLLERS_XML
    if args.kick_left or args.kick_right:
        return MICRODUCK_BALL_XML
    return MICRODUCK_XML


def _make_policy(args, model, data, bam_ctrl, delay_lags):
    delay_min_lag, delay_max_lag = delay_lags
    return PolicyInference(
        model, data,
        bam_ctrl=bam_ctrl,
        walking_onnx_path=args.walking,
        action_scale=args.action_scale,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        standing_onnx_path=args.standing,
        switch_threshold=args.switch_threshold,
        use_projected_gravity=not args.raw_accelerometer,
        ground_pick_onnx_path=args.ground_pick,
        ground_pick_period=args.ground_pick_period,
        sit_onnx_path=args.sit,
        new_cmd_obs=args.new_cmd_obs,
        slope_onnx_path=args.slope,
        sitstand_onnx_path=args.sitstand,
        kick_left_onnx_path=args.kick_left,
        kick_right_onnx_path=args.kick_right,
        roulade_onnx_path=args.roulade,
        mouth_owner=args.mouth_owner,
        dance_onnx_path=args.dance,
        dance_bpm=args.dance_bpm,
        kick_duration=args.kick_duration,
        roulade_duration=args.roulade_duration,
    )


def _set_velocity_limits(duck, roller: bool):
    """Per-mode velocity command limits matching training ranges."""
    if roller:
        duck.vel_step_x = 0.05      # lin_vel_x step (range -0.5..0.6)
        duck.vel_step_y = 0.0       # no lateral command for rollers
        duck.vel_step_ang = 0.1     # heading error step (range ±1.0 rad)
        duck.vel_max_x = 0.6
        duck.vel_min_x = -0.5       # negative = brake
        duck.vel_max_y = 0.0
        duck.vel_min_y = 0.0
        duck.vel_max_ang = 1.0      # ±1.0 rad heading error
    else:
        duck.vel_max_x = 0.3
        duck.vel_min_x = -0.3
        duck.vel_max_y = 0.2
        duck.vel_min_y = -0.2
        duck.vel_max_ang = 1.5


def _check_observation_size(duck):
    """Verify observation size. Returns (size, expected size)."""
    test_obs = duck.get_observations()
    cmd_dim = (13 if duck.new_cmd_obs else 3) + (1 if duck.mouth_in_policy else 0)
    expected_obs_size = 3 + 3 + duck.n_joints + duck.n_joints + duck.n_joints + cmd_dim
    breakdown = (
        f"3(ang_vel) + 3(proj_grav) + {duck.n_joints}(joint_pos) + "
        f"{duck.n_joints}(joint_vel) + {duck.n_joints}(last_action) + {cmd_dim}(command)"
    )

    if test_obs.size != expected_obs_size:
        print("\nWARNING: Observation size mismatch!")
        print(f"  Expected: {expected_obs_size}")
        print(f"  Got: {test_obs.size}")
        print(f"  Breakdown: {breakdown}")
        print()
    return test_obs.size, expected_obs_size


def _print_banner(duck, obs_size, expected_obs_size):
    modes = duck.modes
    print("\n" + "="*80)
    print("MicroDuck Policy Inference")
    print("="*80)
    print("Control frequency: 50 Hz (decimation: 4)")
    print(f"Simulation timestep: {duck.model.opt.timestep}s")
    print(f"Observation size: {obs_size} (expected: {expected_obs_size})")
    if modes["walking"].session:
        print("Walking policy: loaded")
    if modes["standing"].session:
        print(f"Standing policy: loaded  (body pose: z=±{BODY_CMD_MAX_Z*1000:.0f}mm, pitch/roll=±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
    if modes["walking"].session and modes["standing"].session:
        print(f"  Switch threshold: {duck.switch_threshold} (vel cmd magnitude)")
    if modes["ground_pick"].session:
        print("Ground pick policy: loaded  (press G)")
    if modes["sit"].session:
        kind = "Sitstand" if modes["sit"].is_sitstand else "Sit"
        print(f"{kind} policy: loaded  (press Y to toggle)")
    if modes["slope"].session:
        print("Slope policy: loaded  (press Y to toggle, passive descent)")
    for name, key in (("kick_left", "K"), ("kick_right", "L"), ("roulade", "R")):
        if modes[name].session:
            print(f"{name} policy: loaded  (press {key}, "
                  f"auto-return after {modes[name].duration:.1f}s)")
    print(f"Active policy: {duck.current_policy}")
    print("Close viewer window to exit")
    print()


def main():
    args = parse_args()

    delay_lags = parse_delay(args.delay)
    if delay_lags is None:
        print("Error: --delay accepts 0, 1, or 2 arguments")
        return

    model, data, bam_ctrl = simulator.load_simulation(_scene_path(args), args)
    simulator.override_foot_contact(model, args.foot_friction, args.foot_solref)

    duck = _make_policy(args, model, data, bam_ctrl, delay_lags)
    duck.set_vel_cmd(args.lin_vel_x, args.lin_vel_y, args.ang_vel_z)
    if args.roller:
        simulator.add_wheel_friction(model)
    _set_velocity_limits(duck, args.roller)
    simulator.reset_to_start_pose(duck, bam_ctrl, roller=args.roller, mouth=args.mouth,
                                  bam_delay=not args.no_bam_delay)

    _print_banner(duck, *_check_observation_size(duck))
    loop = ViewerLoop(args, duck, bam_ctrl)
    print_controls(roller=args.roller, new_cmd_obs=args.new_cmd_obs, push_max=simulator.PUSH_MAX)
    loop.run()
