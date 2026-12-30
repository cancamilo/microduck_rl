"""Old import path, kept while the refactor is in progress: use `mjlab_microduck.mdp`."""

from mjlab_microduck.mdp import api as _api

globals().update({name: value for name, value in vars(_api).items() if not name.startswith("__")})
