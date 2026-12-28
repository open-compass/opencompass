from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

RUNTIME_REQUIREMENTS = (Path(__file__).resolve().parents[1] / 'requirements' /
                        'runtime.txt')


def _find_runtime_requirement(name):
    for raw_line in RUNTIME_REQUIREMENTS.read_text(
            encoding='utf-8').splitlines():
        line = raw_line.split('#', 1)[0].strip()
        if not line or line.startswith('-'):
            continue
        requirement = Requirement(line)
        if requirement.name.lower() == name:
            return requirement
    raise AssertionError(f'{name} is missing from runtime requirements')


def test_filelock_excludes_versions_that_reject_humaneval_forks():
    requirement = _find_runtime_requirement('filelock')

    assert Version('3.29.7') in requirement.specifier
    assert Version('3.30.0') not in requirement.specifier
    assert Version('4.5.3') not in requirement.specifier


def test_installed_filelock_satisfies_runtime_requirement():
    requirement = _find_runtime_requirement('filelock')
    installed = Version(version('filelock'))

    assert installed in requirement.specifier, (
        f'installed filelock {installed} does not satisfy {requirement}. '
        'reinstall the package to apply the runtime pin')
