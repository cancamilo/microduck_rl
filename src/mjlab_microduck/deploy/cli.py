"""Command-line options of scripts/infer_policy.py."""

import argparse

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.deploy.bam_sim import (
    BAM_DELAY_MAX_LAG,
    BAM_DELAY_MIN_LAG,
    BAM_KP_FW,
    BAM_VIN_DROP_GAIN_RANGE,
    BAM_VIN_RANGE,
)
from mjlab_microduck.deploy.constants import MOUTH_CLOSED


def _add_policy_args(parser):
    parser.add_argument("--roller", action="store_true", help="Use the roller skate robot (scene_rollers.xml: robot_groundcontact_rollers.xml), spawned 13.5 mm higher, wheel bearing friction and roller command ranges")
    parser.add_argument("--scene", type=str, default=None, help="Path to a scene XML, overriding the default pick (e.g. src/mjlab_microduck/robot/microduck/scene_allcollisions.xml)")
    parser.add_argument("--walking", type=str, default=None, help="Path to walking policy ONNX file")
    parser.add_argument("--standing", "-s", type=str, default=None, help="Path to standing policy ONNX file")
    parser.add_argument("--ground-pick", type=str, default=None, help="Path to ground pick policy ONNX file (press G to activate)")
    parser.add_argument("--sit", type=str, default=None, help="Path to OLD one-way sitting policy ONNX file (press Y to sit, Y again switches back to standing/walking policy)")
    parser.add_argument("--sitstand", type=str, default=None, help="Path to sitstand policy ONNX (commanded sit<->stand; press Y to sit, Y again the SAME policy stands back up). Requires --new-cmd-obs. Can run standalone.")
    parser.add_argument("--slope", type=str, default=None, help="Path to slope policy ONNX file (press Y to toggle)")
    parser.add_argument("--kick-left", type=str, default=None, help="Path to LEFT-foot ball kick policy ONNX (press K to trigger). Requires --new-cmd-obs. Loads a scene with a ball.")
    parser.add_argument("--kick-right", type=str, default=None, help="Path to RIGHT-foot ball kick policy ONNX (press L to trigger). Requires --new-cmd-obs. Loads a scene with a ball.")
    parser.add_argument("--roulade", type=str, default=None, help="Path to roulade (forward roll) policy ONNX (press R to trigger). Requires --new-cmd-obs.")
    parser.add_argument("--kick-duration", type=float, default=3.0, help="Seconds a kick policy stays active before handing back to standing/walking (default: 3.0)")
    parser.add_argument("--roulade-duration", type=float, default=2.0, help="Seconds the roulade policy stays active before handing back to standing/walking (default: 2.0, ~the roll itself; the standing/walking policy takes over for the settle)")


def _add_run_args(parser):
    parser.add_argument("--lin-vel-x", type=float, default=0.0, help="Initial linear velocity X command (m/s)")
    parser.add_argument("--lin-vel-y", type=float, default=0.0, help="Initial linear velocity Y command (m/s)")
    parser.add_argument("--ang-vel-z", type=float, default=0.0, help="Initial angular velocity Z command (rad/s)")
    parser.add_argument("--action-scale", type=float, default=1.0, help="Action scale (default: 1.0)")
    parser.add_argument("--raw-accelerometer", action="store_true", help="Use raw accelerometer instead of projected gravity")
    parser.add_argument("--delay", type=int, nargs='*', default=None, help="Enable actuator delay: --delay MIN MAX or --delay LAG")
    parser.add_argument("--debug", action="store_true", help="Print observations and actions")
    parser.add_argument("--save-csv", type=str, default=None, help="Save observations and actions to CSV file")
    parser.add_argument("--record", type=str, default=None, help="Enable recording mode: save observations to pickle file on Ctrl+C")
    parser.add_argument("--switch-threshold", type=float, default=0.05, help="Vel command magnitude threshold for walking/standing switch (default: 0.05)")
    parser.add_argument("--ground-pick-period", type=float, default=4.0, help="Ground pick phase period in seconds (default: 4.0)")
    parser.add_argument("--dance", type=str, default=None,
                        help="Path to dance policy ONNX (Mjlab-Dance task). Runs alone and dances on the spot. "
                             "Requires --new-cmd-obs.")
    parser.add_argument("--dance-bpm", type=float, default=dance.BPM,
                        help="Tempo of the beat clock fed to --dance (default: %(default)s, the trained tempo)")
    parser.add_argument("--new-cmd-obs", action="store_true",
                        help="Use the unified 13D command obs layout (twist+head_pose+body_pose). "
                             "Required for policies trained with the new pose-command-tracking setup. "
                             "Old policies (51D obs, head_offset added to ctrl) need this flag OFF.")


def _add_sim_args(parser):
    parser.add_argument("--no-bam-delay", action="store_true",
                        help=f"Disable the BAM command delay ({BAM_DELAY_MIN_LAG}-{BAM_DELAY_MAX_LAG} "
                             "physics steps, as in training). Not the same as --delay, which "
                             "buffers policy actions in 20 ms policy steps.")
    parser.add_argument("--plastic-gears", action="store_true",
                        help="Plastic-gear XL330 on every joint (policies trained with "
                             "MICRODUCK_PLASTIC_GEARS=1). Default: metal-gear XL330-M288-T on "
                             "the hip pitches, knees and neck pitch, as in training.")
    parser.add_argument("--mouth", type=float, default=MOUTH_CLOSED,
                        help="Mouth target [rad from HOME] (closed -0.087 = the daemon's idle, open 0.524): "
                             "the mouth command of a 15-action (65-D obs) policy, or the fixed target the mouth "
                             "holds under a mouthless 14-action one.")
    parser.add_argument("--mouth-owner", choices=("robot", "policy"), default=None,
                        help="Who writes the mouth servo, as on the robot: by default each network's ONNX "
                             "metadata `mouth` (robot when absent, so the policy's mouth action is replaced by "
                             "the --mouth target). 'policy' rehearses a network driving its own beak.")
    parser.add_argument("--mouth-wave", type=float, default=0.0,
                        help="Oscillate the mouth target between --mouth and fully open at this frequency [Hz] "
                             "(talking-like; 0 = off).")
    parser.add_argument("--no-bam", action="store_true",
                        help="Use the XML MuJoCo position actuators instead of the BAM M6 "
                             "voltage/friction model the policies are trained against.")
    parser.add_argument("--vin", type=float, default=7.4,
                        help="BAM battery voltage [V]. Training samples per-env in "
                             f"{BAM_VIN_RANGE}; 7.4 = nominal 2S LiPo.")
    parser.add_argument("--vin-drop-gain", type=float, default=0.1,
                        help="BAM load-dependent voltage sag gain [V/Nm], V = vin - gain*sum|tau|. "
                             f"Training samples per-env in {BAM_VIN_DROP_GAIN_RANGE}. 0 disables.")
    parser.add_argument("--kp-fw", type=float, default=BAM_KP_FW,
                        help="BAM firmware P-gain (training uses %(default)s).")
    parser.add_argument("--current-limit", type=float, default=0.0,
                        help="XL330 firmware current limit [A]. With BAM this is the duty-cycle "
                             "limiter of the voltage model (as bam models it); with --no-bam the "
                             "actuator force is clipped to +/- current_limit * kt. Training runs "
                             "WITHOUT a current limit, so the default is off (<=0).")


def _add_contact_and_odometry_args(parser):
    parser.add_argument("--foot-friction", type=float, default=None,
                        help="Override the foot sliding friction (mu) to emulate the real grippy "
                             "PU sole. Training used mu~1.0 (range 0.7-1.3); real PU is likely "
                             "~1.5-2.5. e.g. --foot-friction 2.0")
    parser.add_argument("--foot-solref", type=float, default=None,
                        help="Soften foot contact: solref time constant (s) for the foot geoms "
                             "(default sim ~0.02 = stiff/rigid). Larger = softer, to emulate the "
                             "compliant PU sole. e.g. --foot-solref 0.04")
    parser.add_argument("--odom-anchor-points", nargs="?", const="all", default=None, metavar="SETS",
                        help="Draw the odometry's candidate contact points on both feet, from "
                             "scripts/odom_anchor_sets.json: 'all' (default when given bare) or a "
                             "comma-separated subset of v15,alpha4,alpha16. Red = lowest point of a set.")
    parser.add_argument("--odom-compare", action="store_true",
                        help="Run a replica of the robot's contact odometry per anchor set on the "
                             "simulated legs (perfect IMU) and print each set's error against the "
                             "true trunk pose every second and at exit. Drives the robot around to "
                             "compare drift; combine with --odom-anchor-points to see each anchor.")


def parse_args():
    """Parse sys.argv and refuse the combinations that cannot work."""
    parser = argparse.ArgumentParser(description="Run ONNX policy in MuJoCo")
    _add_policy_args(parser)
    _add_run_args(parser)
    _add_sim_args(parser)
    _add_contact_and_odometry_args(parser)
    args = parser.parse_args()

    if not args.walking and not args.standing and not args.sitstand and not args.dance:
        parser.error("At least one of --walking, --standing, --sitstand or --dance must be provided")
    if args.dance and (args.walking or args.standing or args.sitstand):
        parser.error("--dance runs alone; drop --walking/--standing/--sitstand")
    if args.dance and not args.new_cmd_obs:
        parser.error("--dance policies use the 13D command obs; add --new-cmd-obs")
    if args.sitstand and not args.new_cmd_obs:
        parser.error("--sitstand policies use the unified 13D command obs (61D); add --new-cmd-obs")
    if (args.kick_left or args.kick_right or args.roulade) and not args.new_cmd_obs:
        parser.error("--kick-left/--kick-right/--roulade policies use the unified 13D command obs (61D); add --new-cmd-obs")
    if (args.kick_left or args.kick_right or args.roulade) and args.roller:
        parser.error("kick/roulade policies are trained on the walking robot, not the roller model")
    return args


def parse_delay(delay):
    """--delay values -> (min_lag, max_lag) in policy steps, or None if there are too many."""
    if delay is None:
        return 0, 0
    if len(delay) == 0:
        return 1, 2
    if len(delay) == 1:
        return delay[0], delay[0]
    if len(delay) == 2:
        return delay[0], delay[1]
    return None
