"""Old import path, kept while the refactor is in progress: use `mjlab_microduck.mdp`."""

from mjlab_microduck.mdp import api as _api
from mjlab_microduck.tasks.dance import rewards as _dance_rewards

for _module in (_api, _dance_rewards):
    globals().update({name: value for name, value in vars(_module).items() if not name.startswith("__")})
