"""The shared skeleton every task is built on."""

# Importing mjlab imports our tasks (as a plugin), and the tasks need this package.
# Load them first, so that a fresh `import mjlab_microduck.framework` does not re-enter it half-built.
import mjlab_microduck.tasks  # noqa: F401
