"""Read-only reporting of runtime dependencies."""
from importlib import metadata, util
from pathlib import Path
import shutil
import tomllib
from typing import Any

from .backends import backend_name, get_backend
from .errors import ConfigError
from .oracles import get_oracle
from .recipes import DEFAULT, get_recipe
from .samplers import strategy


def doctor(config: str | Path) -> dict[str, Any]:
    """Report the Python packages, backend, and reference launcher for a project."""
    path = Path(config)
    try:
        if path.suffix.lower() == ".json":
            import json
            model = json.loads(path.read_text())["model"]["backend"]
            modules = () if model == "replay" else get_backend(model).modules
            return {"mode": "mlmd", "recipe": "periodic", "sampling": "mlmd", "backend": model,
                    "packages": {name: metadata.version(name) for name in ("ase", "numpy", "scipy")},
                    "backend_modules": {module: util.find_spec(module) is not None for module in modules}}
        settings = tomllib.loads(path.read_text())
        if "mode" not in settings:
            raise ValueError("missing required mode; set mode to replay or real")
        recipe = get_recipe(settings.get("recipe", DEFAULT))
        sampling = strategy(settings, recipe)
        backend = backend_name(settings)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ConfigError(f"{path}: {error}. Run mlip-tune check --config on this file.") from error

    info = {
        "mode": settings["mode"], "recipe": recipe.name, "sampling": sampling, "backend": backend,
        "packages": {name: metadata.version(name) for name in ("ase", "numpy", "scipy")},
    }
    if backend != "replay":
        modules = get_backend(backend).modules
        if sampling == "plumed":
            modules += ("plumed",)
            info["plumed_kernel_check"] = "requires authorized real sampling"
        info["backend_modules"] = {module: util.find_spec(module) is not None for module in modules}
        try:
            oracle = get_oracle(settings)
            launcher = settings.get(oracle.NAME, {}).get("executable", oracle.DEFAULT_EXECUTABLE)
            info[f"{oracle.NAME}_executable"] = shutil.which(launcher)
        except (ValueError, TypeError, AttributeError) as error:
            raise ConfigError(f"{path}: invalid reference launcher configuration ({error}). "
                              "Run mlip-tune check --config on this file.") from error
        if oracle.NAME != "cp2k":
            info["oracle"] = oracle.NAME
    return info
