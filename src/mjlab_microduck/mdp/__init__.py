"""Reusable MDP building blocks, grouped by subject.

`from mjlab_microduck import mdp` gives every public term; the list is in api.py.
"""

# Importing mjlab imports our tasks (as a plugin), and the tasks need this package.
# Load them first, so that a fresh `import mjlab_microduck.mdp` does not re-enter it half-built.
import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.mdp.api import *  # noqa: F403
