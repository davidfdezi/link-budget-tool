"""The only module that decides where shared input data live."""

from contextlib import contextmanager


@contextmanager
def atomic_write(path):
    """Temporary path that replaces `path` only if the block completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp')
    yield temporary
    temporary.replace(path)
