"""Model capabilities without importing optional training runtimes."""
from dataclasses import dataclass
from importlib import import_module
import re

from ..manifest import require


@dataclass(frozen=True)
class Backend:
    adapter: str
    suffix: str
    modules: tuple[str, ...]
    profiles: tuple[str, ...]
    default_profile: str
    supports_stress: bool = False
    exports: tuple[str, ...] = ("ase",)
    multi_fidelity: bool = False

    def load(self):
        """Load the optional backend adapter on demand."""
        return import_module(f".{self.adapter}", __name__)


BACKENDS = {
    "matris": Backend("matris", ".pth.tar", ("matris", "torch", "pymatgen"),
                      ("readout", "last_block", "last_two_blocks", "full"), "last_block", supports_stress=True),
    "sevennet": Backend("sevennet", ".pth", ("sevenn", "torch", "torch_geometric", "e3nn"),
                        ("readout", "last_interaction", "full"), "readout", supports_stress=True,
                        exports=("ase", "mliap", "e3gnn", "e3gnn/parallel"), multi_fidelity=True),
    "mace": Backend("mace", ".model", ("mace", "torch"),
                    ("readout", "last_block", "last_two_blocks", "full"), "full", supports_stress=True,
                    exports=("ase", "libtorch", "mliap")),
}


def available_backends():
    return BACKENDS.copy()


def backend_capabilities():
    """Describe implemented interfaces, independent of installed packages or local validation."""
    return {
        "schema_version": 1,
        "backends": {
            name: {
                "checkpoint_suffix": spec.suffix,
                "profiles": list(spec.profiles),
                "default_profile": spec.default_profile,
                "tasks": ["ef", "efs"] if spec.supports_stress else ["ef"],
                "supports_stress": spec.supports_stress,
                "multi_fidelity": spec.multi_fidelity,
                "exports": list(spec.exports),
            }
            for name, spec in BACKENDS.items()
        },
    }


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


def validate_modal(name, modal):
    require(get_backend(name).multi_fidelity and isinstance(modal, str)
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,63}", modal),
            "Set modal to an exact SevenNet fidelity identifier")


def validate_model(name, settings):
    backend = get_backend(name)
    require(isinstance(settings.get("device"), str) and settings["device"],
            "Set model.device for real calculations")
    validate_task(backend, settings)
    if "modal" in settings:
        validate_modal(name, settings["modal"])
    if name == "sevennet":
        require("head" not in settings and not settings.get("required_heads"), "MACE heads do not apply to SevenNet")
    if name == "mace" and "head" in settings:
        require(isinstance(settings.get("head"), str) and settings["head"].strip(),
                "Set model.head to the exact MACE checkpoint head")


def validate_task(backend, settings):
    task = settings.get("task", "ef")
    require(task in ("ef", "efs"), "The model task must be 'ef' or 'efs'")
    require(task != "efs" or backend.supports_stress,
            f"Stress calculations with {backend.adapter} are unavailable in MLIPTune")
