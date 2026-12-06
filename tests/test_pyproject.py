import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("suffix", [".fatbin", ".hipfb"])
def test_every_precompiled_kernel_ships_as_package_data(suffix) -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        package_data = tomllib.load(file)["tool"]["setuptools"]["package-data"]
    images = sorted((ROOT / "jasna" / "media").glob(f"*{suffix}"))

    assert images
    for image in images:
        assert any(fnmatch(image.name, pattern) for pattern in package_data["jasna.media"])


def test_every_install_gets_the_latest_comfy_kitchen_the_ltx_code_was_written_against() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    def kitchen(requirements):
        parsed = [Requirement(requirement) for requirement in requirements]
        return [requirement for requirement in parsed if requirement.name == "comfy-kitchen"]

    (requirement,) = kitchen(project["dependencies"])
    assert [(specifier.operator, specifier.version) for specifier in requirement.specifier] == [(">=", "0.2.38")]
    assert not any(kitchen(requirements) for requirements in project["optional-dependencies"].values())
