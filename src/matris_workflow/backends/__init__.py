"""Model capabilities without importing optional training runtimes."""
from dataclasses import dataclass
from importlib import import_module

from ..manifest import require


@dataclass(frozen=True)
class Backend:
    adapter: str
    suffix: str
    modules: tuple[str, ...]
    profiles: tuple[str, ...]
    default_profile: str
    supports_stress: bool = False

    def load(self):
        """Load the optional backend adapter on demand."""
        return import_module(f".{self.adapter}", __name__)


BACKENDS = {
    "matris": Backend("matris", ".pth.tar", ("matris", "torch", "pymatgen"),
                      ("readout", "last_block", "last_two_blocks", "full"), "last_block", supports_stress=True),
    "mace": Backend("mace", ".model", ("mace", "torch"),
                    ("readout", "last_block", "last_two_blocks", "full"), "full", supports_stress=True),
}


def available_backends():
    return BACKENDS.copy()


def get_backend(name):
    require(isinstance(name, str) and name in BACKENDS, f"Unknown model backend: {name!r}")
    return BACKENDS[name]


def backend_name(config):
    mode = config["mode"]
    model = config.get("model", {})
    if mode == "replay":
        require("backend" not in model, "Synthetic replay does not use a model backend")
        return "replay"
    if mode == "matris":
        require(model.get("backend", "matris") == "matris", 'Use mode = "real" to choose another backend')
        return "matris"
    require(mode == "real", f"Unsupported workflow mode: {mode!r}")
    name = model.get("backend")
    get_backend(name)
    return name


def validate_model(name, settings):
    backend = get_backend(name)
    require(isinstance(settings.get("device"), str) and settings["device"],
            "Set model.device for real calculations")
    validate_task(backend, settings)
    if name == "mace" and "head" in settings:
        require(isinstance(settings.get("head"), str) and settings["head"].strip(),
                "Set model.head to the exact MACE checkpoint head")


def validate_task(backend, settings):
    task = settings.get("task", "ef")
    require(task in ("ef", "efs"), "The model task must be 'ef' or 'efs'")
    require(task != "efs" or backend.supports_stress,
            f"Stress calculations with {backend.adapter} are unavailable in MLIPTune")
