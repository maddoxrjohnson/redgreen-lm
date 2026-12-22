"""Settings shared by every test."""

from hypothesis import settings

# Hypothesis fails an example that takes over 200 ms by default, which a busy machine can cause
# in any test. The parent is the profile in use, so the one Hypothesis picks in CI stays in force.
settings.register_profile("no-deadline", settings(), deadline=None)
settings.load_profile("no-deadline")
