"""Contact sensors shared by several tasks.

Each call returns a fresh cfg. Task-specific sensors stay in their task.
"""

from mjlab.sensor import ContactMatch, ContactSensorCfg

FOOT_GEOM_NAMES = ("left_foot_collision", "right_foot_collision")  # LEFT first


def feet_ground_sensor() -> ContactSensorCfg:
    """Foot soles touching the terrain, one slot per foot, left first."""
    return ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )


def roller_feet_ground_sensor() -> ContactSensorCfg:
    """Same as `feet_ground_sensor` for the skates.

    2026-07 model: the roller_blade bodies were merged into the ankles (blade mesh
    is now a visual geom on ankle_{l,r}_v1); the tires hang directly off the ankles.
    Each ankle subtree's only collision geoms are its two tires, so this keeps the
    per-foot semantics: 2 slots, left first.
    """
    return ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(ankle_left|ankle_right)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )


def self_collision_sensor() -> ContactSensorCfg:
    return ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
