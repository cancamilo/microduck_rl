"""Reusable MDP building blocks, grouped by subject.

Import from the module that defines a term, e.g.
`from mjlab_microduck.mdp.rewards.posture import com_height_target`.
Code used by a single task lives in that task's folder instead.
"""

# Importing mjlab imports our tasks (as a plugin), and the tasks need this package.
# Load them first, so that a fresh `import mjlab_microduck.mdp` does not re-enter it half-built.
import mjlab_microduck.tasks  # noqa: F401
