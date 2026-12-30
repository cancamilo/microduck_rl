"""The 50 Hz loop in the MuJoCo viewer."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from mjlab_microduck.deploy import simulator, telemetry
from mjlab_microduck.deploy.constants import MOUTH_OPEN
from mjlab_microduck.deploy.key_bindings import KeyHandler
from mjlab_microduck.deploy.keyboard import TerminalInput
from mjlab_microduck.deploy.odometry import OdomCompare, load_odom_anchor_sets
from mjlab_microduck.deploy.odometry_overlay import OdomAnchorOverlay


class ViewerLoop:
    def __init__(self, args, duck, bam_ctrl):
        self.args = args
        self.duck = duck
        self.model, self.data = duck.model, duck.data
        self.bam_ctrl = bam_ctrl
        self.control_step_count = 0
        self.control_dt = simulator.DECIMATION * self.model.opt.timestep
        self.qpos_adr, qvel_adr = simulator.trunk_addresses(self.model)
        self.velocity = telemetry.VelocityAverage(self.control_dt, self.qpos_adr, qvel_adr)

        self.csv_data = [] if args.save_csv else None
        self.recorded_observations = [] if args.record else None
        self.policy_enable_time = None
        self.original_kp = None
        if args.record:
            self.original_kp = self.model.actuator_gainprm[:, 0].copy()

        self.keys = KeyHandler(duck, roller=args.roller,
                               push=lambda: simulator.random_push(self.data, qvel_adr),
                               policy_enabled=not args.record)
        self.odom_overlay = None
        self.odom_compare = None

    def run(self):
        """Run until the window closes, Q or Ctrl+C, then save what was asked."""
        args = self.args
        with TerminalInput() as term, \
             mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False) as viewer:
            self._start(viewer)
            try:
                prev_step_time = time.time()

                while viewer.is_running() and not self.keys.quit_requested:
                    step_start = time.time()

                    for key in term.get_keys():
                        self.keys.handle(key)

                    self._end_standby(step_start)
                    actual_dt = step_start - prev_step_time
                    prev_step_time = step_start
                    self._step(viewer, actual_dt)

                    elapsed = time.time() - step_start
                    sleep_time = self.control_dt - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)

            except KeyboardInterrupt:
                print("\n\nKeyboardInterrupt received (Ctrl+C). Saving data...")

        print("\nInference stopped.")
        if self.odom_compare is not None:
            self.odom_compare.print_summary(self.data)
        if self.csv_data is not None and len(self.csv_data) > 0:
            telemetry.save_csv(args.save_csv, self.csv_data)
        if self.recorded_observations is not None and len(self.recorded_observations) > 0:
            telemetry.save_recording(args.record, self.recorded_observations)

    def _start(self, viewer):
        args = self.args
        if args.odom_anchor_points:
            self.odom_overlay = OdomAnchorOverlay(self.model, load_odom_anchor_sets(args.odom_anchor_points))
        if args.odom_compare:
            self.odom_compare = OdomCompare(self.model, load_odom_anchor_sets())
        if self.odom_overlay is not None:
            self.odom_overlay.draw(self.data, viewer.user_scn, self.odom_compare)
        viewer.sync()
        self.start_time = time.time()

        if args.record:
            self.policy_enable_time = self.start_time + 1.0
            print("Recording mode: policy will be enabled after 1 second standby")
            self._set_standby_gains(True)
            print("  Standby mode: kp set to 2.0 (XML units)")

    def _set_standby_gains(self, on: bool):
        simulator.set_standby_gains(self.model, self.bam_ctrl, on, kp_fw=self.args.kp_fw,
                                    original_kp=self.original_kp)

    def _end_standby(self, step_start):
        if self.keys.policy_enabled or self.policy_enable_time is None:
            return
        if step_start >= self.policy_enable_time:
            self.keys.policy_enabled = True
            if self.original_kp is not None:
                self._set_standby_gains(False)
                print("Policy inference enabled (after 1s standby)")
                print(f"  Restored original kp gains (range: [{self.original_kp.min():.2f}, {self.original_kp.max():.2f}])")

    def _step(self, viewer, actual_dt):
        """One control step: modes, policy, logs, physics, drawing."""
        args, duck = self.args, self.duck
        duck.update_ground_pick_phase(actual_dt)
        # Fixed 20 ms per control step, so the beat stays in step with sim time.
        duck.update_dance(self.control_dt)
        duck.update_behavior(actual_dt)
        if args.mouth_wave > 0:  # talking-like mouth motion between --mouth and fully open
            _mid = 0.5 * (args.mouth + MOUTH_OPEN)
            _amp = 0.5 * (MOUTH_OPEN - args.mouth)
            duck.set_mouth(_mid - _amp * np.cos(2 * np.pi * args.mouth_wave * self.control_step_count * 0.02))

        if self.keys.policy_enabled:
            action = duck.infer()
            duck.apply_action(action)
        else:
            # Paused: keep last ctrl, don't query the policy. Motors
            # hold position. Use a zero action just so downstream
            # logging (csv/debug) sees something consistent.
            action = np.zeros(duck.n_joints, dtype=np.float32)

        self.control_step_count += 1
        self._log(action)
        simulator.physics_control_step(self.model, self.data, self.bam_ctrl, duck.bam_delay)

        if self.odom_compare is not None:
            self.odom_compare.step(self.data)
            if self.control_step_count % 50 == 0:
                self.odom_compare.print_status(self.data)
        if self.odom_overlay is not None:
            self.odom_overlay.draw(self.data, viewer.user_scn, self.odom_compare)
        viewer.sync()

    def _log(self, action):
        duck = self.duck
        count = self.control_step_count
        self.velocity.step(count, self.data, duck.vel_cmd)

        if self.csv_data is not None:
            self.csv_data.append(telemetry.csv_row(count, self.control_dt, duck.get_observations(), action))

        if self.recorded_observations is not None:
            obs = duck.get_observations()
            timestamp = time.time() - self.start_time
            self.recorded_observations.append({'timestamp': timestamp, 'observation': obs.tolist()})

        if self.args.debug and (count <= 10 or count % 50 == 0):
            telemetry.print_debug(count, duck, self.qpos_adr, action, self.bam_ctrl)
