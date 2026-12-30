"""Old import path, kept while the refactor is in progress: use `mjlab_microduck.mdp`."""

from mjlab_microduck.mdp import api as _api
from mjlab_microduck.tasks.ball_kick import events as _ball_kick_events
from mjlab_microduck.tasks.ball_kick import observations as _ball_kick_observations
from mjlab_microduck.tasks.ball_kick import rewards as _ball_kick_rewards
from mjlab_microduck.tasks.dance import rewards as _dance_rewards

for _module in (_api, _ball_kick_events, _ball_kick_observations, _ball_kick_rewards, _dance_rewards):
    globals().update({name: value for name, value in vars(_module).items() if not name.startswith("__")})
