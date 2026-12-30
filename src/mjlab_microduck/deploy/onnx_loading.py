"""Load the ONNX networks and build the modes, printing what was loaded."""

import onnxruntime as ort

from mjlab_microduck.deploy.modes import (
    BehaviorMode,
    DanceMode,
    GroundPickMode,
    KickMode,
    SitMode,
    SlopeMode,
    StandMode,
    WalkMode,
)


def action_size(session) -> int:
    return int(session.get_outputs()[0].shape[-1])


def _load_verbose(label: str, path: str):
    session = ort.InferenceSession(path)
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    print(f"{label} policy input: {session.get_inputs()[0].name}, shape: {input_shape}")
    print(f"{label} policy output: {session.get_outputs()[0].name}, shape: {output_shape}")
    return session


def _load_short(label: str, path: str):
    session = ort.InferenceSession(path)
    print(f"{label} policy input shape: {session.get_inputs()[0].shape}")
    return session


def _print_gait_period(session):
    """Try to read gait period from ONNX metadata."""
    try:
        model_metadata = session.get_modelmeta()
        if hasattr(model_metadata, 'custom_metadata_map') and 'gait_period' in model_metadata.custom_metadata_map:
            gait_period = float(model_metadata.custom_metadata_map['gait_period'])
            print(f"Found gait period in ONNX metadata: {gait_period:.4f}s")
    except Exception as e:
        print(f"Could not read gait period from ONNX metadata: {e}")


def _load_locomotion(walking_path, standing_path, switch_threshold):
    walking = None
    if walking_path:
        print(f"Loading walking policy from: {walking_path}")
        walking = _load_verbose("Walking", walking_path)
        _print_gait_period(walking)

    standing = None
    if standing_path:
        print(f"\nLoading standing policy from: {standing_path}")
        standing = _load_verbose("Standing", standing_path)
        if walking:
            print(f"Policy switching threshold: {switch_threshold} (vel command magnitude)")
    return WalkMode(walking), StandMode(standing)


def _load_sit(sit_path, sitstand_path, new_cmd_obs):
    """The two sit flavours share the Y key and the "sit" mode (see SitMode)."""
    if sit_path and sitstand_path:
        raise ValueError("Provide only one of --sit / --sitstand")
    if sit_path:
        print(f"\nLoading sit policy from: {sit_path}")
        return SitMode(_load_short("Sit", sit_path))
    if sitstand_path:
        if not new_cmd_obs:
            raise ValueError(
                "--sitstand policies use the unified 13D command obs (61D); run with --new-cmd-obs"
            )
        print(f"\nLoading sitstand policy from: {sitstand_path}")
        return SitMode(_load_short("Sitstand", sitstand_path), is_sitstand=True)
    return SitMode()


def _load_behaviors(behaviors, new_cmd_obs):
    """Episodic behavior policies (kick left/right, roulade). All three use
    the unified 61D obs layout with an ALL-ZERO 13D command (twist forced
    ~0 in training, head/body slots zero-padded), so triggering one is a
    plain session swap; after `duration` seconds control hands back to
    walking/standing (the behavior policies end standing on their own).

    behaviors: (mode class, name, path, duration) tuples.
    """
    modes = []
    for mode_class, name, path, duration in behaviors:
        session = None
        if path:
            if not new_cmd_obs:
                raise ValueError(
                    f"--{name.replace('_', '-')} policies use the unified 13D "
                    "command obs (61D); run with --new-cmd-obs"
                )
            print(f"\nLoading {name} policy from: {path}")
            session = ort.InferenceSession(path)
            print(f"{name} policy input shape: {session.get_inputs()[0].shape}"
                  f"  (auto-return after {duration:.1f}s)")
        modes.append(mode_class(name, session, duration))
    return modes


def load_modes(*, walking, standing, switch_threshold, ground_pick, ground_pick_period, sit, sitstand, slope,
               kick_left, kick_right, kick_duration, roulade, roulade_duration, dance, dance_bpm, new_cmd_obs):
    """{name: Mode} for every policy; the path arguments are ONNX files or None."""
    walk_mode, stand_mode = _load_locomotion(walking, standing, switch_threshold)

    ground_pick_session = None
    if ground_pick:
        print(f"\nLoading ground pick policy from: {ground_pick}")
        ground_pick_session = _load_short("Ground pick", ground_pick)
    ground_pick_mode = GroundPickMode(ground_pick_session, ground_pick_period)

    sit_mode = _load_sit(sit, sitstand, new_cmd_obs)

    slope_session = None
    if slope:
        print(f"\nLoading slope policy from: {slope}")
        slope_session = _load_short("Slope", slope)

    behaviors = _load_behaviors(
        (
            (KickMode, "kick_left", kick_left, kick_duration),
            (KickMode, "kick_right", kick_right, kick_duration),
            (BehaviorMode, "roulade", roulade, roulade_duration),
        ),
        new_cmd_obs,
    )

    # Validate at least one policy loaded. A sitstand policy can run alone
    # (it holds the stand at flag=0), unlike the old one-way sit policy.
    if not walk_mode.session and not stand_mode.session and not sit_mode.is_sitstand and not dance:
        raise ValueError("At least one of --walking, --standing, --sitstand or --dance must be provided")

    dance_session = None
    if dance:
        print(f"\nLoading dance policy from: {dance} ({dance_bpm:.0f} BPM)")
        dance_session = ort.InferenceSession(dance)

    modes = [walk_mode, stand_mode, ground_pick_mode, sit_mode, SlopeMode(slope_session), *behaviors,
             DanceMode(dance_session, dance_bpm)]
    return {mode.name: mode for mode in modes}
