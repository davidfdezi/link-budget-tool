"""The only module that decides where shared input data live.

Inputs that many runs reuse are identified by what determines them, never by the
run that first needed them, so changing a terminal or a study reuses them.
"""

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_write(path):
    """Temporary path that replaces `path` only if the block completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp')
    yield temporary
    temporary.replace(path)


class DataStore:
    """Paths of the shared inputs of one run configuration."""

    def __init__(self, config):
        self.config = config
        self.root = Path(config['paths']['data_root'])
        settings = config['settings']
        self.period = f"{settings['start_date']}_{settings['end_date']}"

    @property
    def orbital_file(self):
        return self.root / 'orbital' / str(self.config['satellite']['cat_id']) / f'{self.period}.json'
