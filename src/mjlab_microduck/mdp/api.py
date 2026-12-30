"""Every MDP term under one name. Importing it also applies the mjlab patches."""

from mjlab_microduck.framework.patches import (
    WARM_START_ENV,
    _get_base_metadata_no_passive,
    _load_with_legacy_extension,
    _load_with_warm_start,
    _nan_safe_reward_compute,
    _orig_compute_returns,
    _orig_reward_compute,
    _orig_runner_load,
    _prev_runner_load,
    _safe_compute_returns,
)
from mjlab_microduck.mdp.commands.ground_pick import GroundPickPhaseCommand, GroundPickPhaseCommandCfg
from mjlab_microduck.mdp.commands.pose import (
    StandingGatedPoseCommand,
    StandingGatedPoseCommandCfg,
    UniformPoseCommand,
    UniformPoseCommandCfg,
)
from mjlab_microduck.mdp.commands.sitstand import SitStandCommand, SitStandCommandCfg, _posture_blend
from mjlab_microduck.mdp.commands.velocity import (
    RelativeHeadingVelocityCommand,
    RelativeHeadingVelocityCommandCfg,
    VelocityCommandCommandOnly,
    VelocityCommandCommandOnlyCfg,
)
from mjlab_microduck.mdp.common import _DEFAULT_ASSET_CFG, _env_origin_z
from mjlab_microduck.mdp.curriculums.commands import (
    pose_command_range_curriculum,
    standing_envs_curriculum,
    velocity_command_ranges_curriculum,
    velocity_tracking_std_curriculum,
)
from mjlab_microduck.mdp.curriculums.events import (
    com_range_curriculum,
    event_param_curriculum,
    face_down_prob_curriculum,
    push_curriculum,
    wheel_friction_curriculum,
)
from mjlab_microduck.mdp.curriculums.general import (
    reward_weight,
    slope_move_masks,
    termination_param_curriculum,
    terrain_levels_slope,
)
from mjlab_microduck.mdp.events.ball import reset_ball_in_front_of_foot
from mjlab_microduck.mdp.events.domain_randomization import (
    expand_bam_friction_fields,
    randomize_bam_friction,
    randomize_com,
    randomize_delayed_actuator_gains,
    randomize_dof_field_scaled,
    randomize_imu_orientation,
    randomize_mass_and_inertia,
)
from mjlab_microduck.mdp.events.mouth_payload import apply_mouth_payload_force, sample_mouth_payload
from mjlab_microduck.mdp.events.resets import reset_action_history, reset_rolling_entry, reset_with_forward_velocity
from mjlab_microduck.mdp.events.roulade import reset_roulade_state
from mjlab_microduck.mdp.events.spawn_states import (
    _CROUCH_ANCHOR_BY_NAME,
    _uniform_random_quat,
    maybe_set_random_prone_orientation,
    randomize_base_orientation,
    randomize_neck_start,
    randomize_servo_joints_uniform,
    set_face_down_orientation,
    set_random_crouch_state,
    set_random_ground_state,
    set_random_prone_orientation,
)
from mjlab_microduck.mdp.joints import (
    _NECK_JOINT_PATTERNS,
    _servo_default_joint_pos,
    _servo_joint_ids,
    _servo_joint_pos,
    _servo_joint_vel,
)
from mjlab_microduck.mdp.mouth import (
    MOUTH_CMD_RESAMPLE_S,
    MOUTH_FINE_STD,
    MOUTH_FROZEN_ENV,
    MOUTH_ZERO_PROB,
    add_mouth_command,
    mouth_tracking,
)
from mjlab_microduck.mdp.observations.backlash import (
    _backlash_encoder_ids,
    joint_pos_rel_backlash,
    joint_vel_rel_backlash,
)
from mjlab_microduck.mdp.observations.ball import ball_pos_in_base, ball_vel_in_base
from mjlab_microduck.mdp.observations.command import standing_phase, zero_command_padding
from mjlab_microduck.mdp.observations.contact import (
    _finite,
    foot_air_time_safe,
    foot_contact_forces_safe,
    foot_height_safe,
)
from mjlab_microduck.mdp.observations.imu import (
    _imu_misalignment_quat,
    base_ang_vel_imu_misaligned,
    projected_gravity,
    projected_gravity_imu_misaligned,
    raw_accelerometer,
)
from mjlab_microduck.mdp.rewards.ball_kick import (
    _ball_kick_dir,
    _kick_pose_error,
    ball_forward_velocity,
    ball_speed_overshoot_penalty,
    com_over_support_foot,
    kick_engagement,
    kick_pose_target,
    kick_pose_track,
    kick_pose_track_l1,
    single_foot_grounded_reward,
)
from mjlab_microduck.mdp.rewards.command_tracking import (
    body_pose_tracking_6d,
    body_pose_tracking_locomotion,
    head_pose_bias_penalty,
    head_pose_tracking,
)
from mjlab_microduck.mdp.rewards.dance import _dance_pose_error, dance_pose_l1, dance_pose_track
from mjlab_microduck.mdp.rewards.ground_pick import (
    _gp_phase,
    ground_pick_return_pose,
    ground_pick_return_pose_phased,
    ground_pick_return_upright,
    ground_pick_return_upright_phased,
    mouth_ground_proximity,
    mouth_ground_proximity_phased,
    mouth_perpendicular_phased,
    mouth_perpendicular_to_ground,
    neck_vel_descent_penalty,
    phase_rise_gate,
)
from mjlab_microduck.mdp.rewards.locomotion import (
    adaptive_pose_weight,
    air_time_adaptive,
    body_impact_cost,
    feet_distance_penalty,
    feet_grounded_reward,
    foot_step_penalty_when_standing,
    heading_hold_reward,
    heading_tracking_reward,
    joint_vel_l2_when_standing,
    no_stepping_penalty,
    stillness_at_zero_command,
    track_yaw_rate_fine,
    upright_body_cmd_relative,
    variable_posture_body_relaxed,
)
from mjlab_microduck.mdp.rewards.poses import (
    _multistage_target_height,
    _multistage_target_pose,
    _phase_pose_error,
    interpolated_height_l1_penalty,
    interpolated_height_target,
    interpolated_pose_l1_penalty,
    interpolated_pose_target_match,
    multistage_height_l1_penalty,
    multistage_height_target,
    multistage_pose_l1_penalty,
    multistage_pose_target_match,
    phase_height_track,
    phase_pose_blend,
    phase_pose_match,
    phase_pose_track,
    phase_pose_track_l1,
    pose_l1_penalty,
    pose_target_match,
)
from mjlab_microduck.mdp.rewards.posture import (
    body_ang_vel_at_height,
    body_upright_gaussian,
    body_upright_linear,
    com_height_target,
    descent_speed_reward,
    height_l1_penalty,
    height_target_gaussian,
    is_alive,
    seated_stillness,
    sit_grounded,
    sit_stability,
    standing_composite_score,
    standing_success_bonus,
    trunk_downward_velocity_penalty,
    trunk_upward_velocity_penalty,
    trunk_vertical_accel_penalty,
    upright_gaussian_at_height,
    upright_while_tall,
)
from mjlab_microduck.mdp.rewards.recovery import (
    _fallen_mask,
    _fallen_scale,
    action_rate_l2_fallen_scaled,
    com_upward_velocity,
    fallen_state_penalty,
    feet_air_time_upright,
    height_progress,
    joint_torque_rate_l2_fallen_scaled,
    recovery_stepping_reward,
    recovery_success,
    servo_acc_spike_penalty,
    servo_stall_penalty,
    upright_progress,
)
from mjlab_microduck.mdp.rewards.regularization import (
    _HIP_PITCH_KNEE_CFG,
    _NECK_JOINT_CFG,
    action_over_limit_penalty,
    bilateral_symmetry_penalty,
    hip_pitch_knee_vel_l2,
    joint_accelerations_l2,
    joint_deviation_l1,
    joint_pos_limit_proximity,
    joint_torque_rate_l2,
    joint_torques_l2,
    leg_action_acceleration_l2,
    leg_action_rate_l2,
    leg_joint_vel_l2,
    neck_action_acceleration_l2,
    neck_action_rate_l2,
    neck_joint_pos_l2,
    neck_joint_vel_l2,
)
from mjlab_microduck.mdp.rewards.roller_crouch import (
    _crouch_pose_error,
    crouch_forward_lean,
    crouch_glide_height_by_phase,
    crouch_glide_pose_by_phase,
    crouch_glide_pose_l1,
    crouch_glide_reward_from_values,
    crouch_height_target,
    crouch_pose_blend,
    forward_speed_reward,
)
from mjlab_microduck.mdp.rewards.rollers import (
    _ROLLER_FEET_SITE_CFG,
    _forward_progress_gate,
    braking_reward,
    coasting_reward,
    contact_frequency_penalty,
    feet_flat_penalty,
    feet_tiptoe_alignment,
    forward_lean_reward,
    gait_symmetry_penalty,
    glide_reward,
    grounded_reward,
    leg_symmetry_reward,
    single_support_reward,
    skating_air_time_reward,
    wheel_glide_reward,
    wheel_speed_reward,
)
from mjlab_microduck.mdp.rewards.roulade import (
    _FLAT_FULL,
    _FLAT_ZERO,
    _HEAD_LATCH_HI,
    _HEAD_LATCH_LO,
    _HEAD_TOP_AXIS,
    _HEAD_TOP_DOWN_MIN,
    _ROULADE_FWD_SIGN,
    _ROULADE_HEAD_SENSOR,
    _ROULADE_SUPPORT_SENSOR,
    _head_top_down,
    _lateral_axis_z,
    _roulade_completion_gate,
    _roulade_state,
    _sensor_any_contact,
    _update_roulade_accum,
    roulade_flatness_penalty,
    roulade_head_pivot,
    roulade_height_after_roll,
    roulade_landing_composite,
    roulade_landing_sharp,
    roulade_lateral_velocity_penalty,
    roulade_overspeed_penalty,
    roulade_progress,
    roulade_rise_velocity,
    roulade_sagittal_penalty,
    roulade_stand_tax,
    roulade_upright_after_roll,
)
from mjlab_microduck.mdp.rewards.sitstand import (
    _posture_height,
    _posture_targets,
    _seated_mask,
    neck_torque_when_tilted,
    posture_composite,
    posture_height_gaussian,
    posture_height_l1,
    posture_pose_l1,
    posture_pose_match,
    posture_rise_bootstrap,
    posture_stillness,
    seated_backward_tip,
    seated_head_command_jerk,
)
from mjlab_microduck.mdp.rewards.spin import (
    SPIN_ACCEL_END,
    SPIN_BRAKE_END,
    SPIN_HOLD_END,
    SPIN_LAUNCH_DRIFT_SCALE,
    SPIN_PERIOD,
    SPIN_RATE_MAX,
    SPIN_WHEEL_OMEGA_SCALE,
    _spin_gate,
    _spin_target_rate,
    leg_antisymmetry,
    spin_gate_by_phase,
    spin_grounded,
    spin_phase_from_command,
    spin_rate_by_phase,
    spin_rate_l1,
    spin_rate_reward_from_values,
    spin_rate_track,
    spin_stay_in_place,
    spin_wheel_differential,
    spin_wheel_differential_from_values,
)
from mjlab_microduck.mdp.terminations.state import fallen_too_long, robot_state_is_nan, root_height_below
