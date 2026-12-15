"""Run directories: configuration snapshots and the code that produced them."""

from dataclasses import dataclass
from datetime import datetime, UTC
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, requires, version
import json
from pathlib import Path
import platform
import re
import subprocess

import yaml

from link_budget.core.results import MARGIN_SUFFIX, VOLUMES_SUFFIX

PACKAGE = 'link-budget-tool'
SOURCE_ROOT = Path(__file__).resolve().parents[1]
# What determines a volume from its passes and weather; figures or the CLI do not.
CALCULATION_SOURCES = ('link', 'workflow/synchronize.py', 'core/results.py', 'reporting/margin.py')


def _dependency_versions():
    """Installed versions of the package's runtime dependencies."""
    try:
        declared = [item for item in requires(PACKAGE) or [] if 'extra ==' not in item]
    except PackageNotFoundError:
        return {}
    names = sorted({re.match(r'[A-Za-z0-9_.-]+', item).group() for item in declared})
    return {name: version(name) for name in names}


def _git_state():
    """Commit of the source tree and whether it has local changes; None outside Git."""
    def git(*arguments):
        return subprocess.run(['git', '-C', str(SOURCE_ROOT), *arguments], capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    try:
        return {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain', '--', '.'))}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}


@lru_cache(maxsize=1)
def code_identity():
    """Digest of the calculation source and dependency versions that produce results."""
    digest = hashlib.sha256()
    sources = [SOURCE_ROOT / name for name in CALCULATION_SOURCES]
    for path in sorted(file for source in sources for file in (source.rglob('*.py') if source.is_dir() else [source])
                       if file.exists()):
        digest.update(path.relative_to(SOURCE_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    digest.update(json.dumps(_dependency_versions(), sort_keys=True).encode())
    return digest.hexdigest()


def provenance():
    """Code and environment of a run; code_sha256 identifies them for comparison."""
    return {'code_sha256': code_identity(), 'git': _git_state(),
            'python': platform.python_version(), 'dependencies': _dependency_versions()}


@dataclass(frozen=True)
class RunPaths:
    """Where one satellite with one site set stores its results within a study."""
    study_root: Path
    satellite: str
    site_set: str

    @property
    def root(self):
        return self.study_root / 'runs' / self.satellite / self.site_set

    @property
    def capacity(self):
        return self.root / 'capacity'

    @property
    def tables(self):
        return self.study_root / 'tables' / self.site_set

    @property
    def figures(self):
        return self.study_root / 'figures' / self.site_set

    def table(self, name):
        return self.tables / f'{name}_{self.satellite}.csv'

    def figure(self, name):
        return self.figures / f'{name}_{self.satellite}.png'

    def volumes_file(self, station_id):
        return self.capacity / f'{station_id}{VOLUMES_SUFFIX}'

    def margin_file(self, station_id):
        return self.capacity / f'{station_id}{MARGIN_SUFFIX}'

    def samples_file(self, station_id):
        return self.capacity / f'{station_id}_samples.parquet'


def configuration_digest(config):
    """Identify the simulation inputs of a resolved configuration, not where they are stored."""
    inputs = {key: value for key, value in config.items() if key not in ('paths', 'run')}
    encoded = json.dumps(inputs, sort_keys=True, separators=(',', ':'), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_paths(config):
    return RunPaths(Path(config['paths']['results_root']), config['run']['satellite'], config['sites']['name'])


def load_run(config):
    """Directories of a prepared run of this configuration."""
    paths = run_paths(config)
    metadata_file = paths.root / 'metadata.json'
    if not metadata_file.is_file():
        raise FileNotFoundError(f'Run is not prepared: {paths.root}; run the link step first')
    if json.loads(metadata_file.read_text()).get('configuration_sha256') != configuration_digest(config):
        raise ValueError(f'{paths.root} belongs to a different configuration; rename the study or remove the run')
    return paths


def prepare_run(config):
    """Create the run of this configuration, or return it if it already exists."""
    paths = run_paths(config)
    if paths.root.exists():
        load_run(config)
    else:
        paths.root.mkdir(parents=True)
        (paths.root / 'config.yml').write_text(yaml.safe_dump(config, sort_keys=False))
        metadata = {'schema_version': 3, 'configuration_sha256': configuration_digest(config),
                    'created_at_utc': datetime.now(UTC).isoformat(), 'provenance': provenance()}
        (paths.root / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    paths.capacity.mkdir(exist_ok=True)
    paths.tables.mkdir(parents=True, exist_ok=True)
    return paths
