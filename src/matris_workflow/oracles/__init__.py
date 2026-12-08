"""Reference input generation, execution handoff, and label acceptance."""

from ..manifest import require
from . import cp2k, vasp


ORACLES = {"cp2k": cp2k, "vasp": vasp}


def get_oracle(config):
    name = config.get("oracle", "cp2k")
    require(isinstance(name, str) and name in ORACLES, f"Unknown reference oracle: {name!r}")
    require(not any(other in config for other in ORACLES if other != name),
            f"Reference settings disagree with the selected {name} oracle")
    return ORACLES[name]
