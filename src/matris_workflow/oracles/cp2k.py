"""Adapter preserving the original CP2K API and frozen bundle format."""

from pathlib import Path
import shutil

from .. import cp2k as legacy
from ..manifest import child, digest, file_map, require

NAME = "cp2k"
DEFAULT_EXECUTABLE = "cp2k.psmp"
EXECUTABLE_ENV = "MLIPTUNE_CP2K"
OUTPUT = "output.log"
RESULT_FILES = (OUTPUT, "exit-code", "input-hashes")
ASSETS = legacy.ASSETS


def read_case(result, job, bundle, atoms):
    return legacy.read_case(result, job, bundle, atoms)


def reference_protocol(settings, recipe):
    return recipe.reference_protocol(settings)


def asset_hashes(settings, atoms=None):
    return settings["sha256"]


def used_asset_hashes(job, bundle):
    return bundle["asset_hashes"]


def initialize_assets(settings, source, assets):
    for name in ASSETS:
        path = child(source, settings["asset_dir"]) / name
        require(digest(path) == settings["sha256"][name], f"CP2K asset mismatch: {name}")
        assets.mkdir(exist_ok=True)
        shutil.copyfile(path, assets / name)


def prepare_pack(settings, assets, stage, *, real):
    if real:
        shutil.copytree(assets, stage / "assets")
    shutil.copyfile(Path(__file__).parent.parent / "run_case.sh", stage / "run_case.sh")
    return file_map(stage / "assets")


def write_case(case, atoms, spec, settings, recipe):
    path = case / "input.inp"
    path.write_text(recipe.reference_input(atoms, spec))
    return {"input_sha256": digest(path)}


def check_pack(pack, jobs):
    require((pack / "run_case.sh").is_file() and (pack / "assets").is_dir()
            and all((pack / "cases" / job / "input.inp").is_file() for job in jobs),
            "Incomplete real CP2K label pack")


def carry_assets(settings, assets, dest, relative):
    settings["asset_dir"] = str(relative / "assets")
    shutil.copytree(assets, dest / "assets")


def import_assets(settings, option, source, real):
    require(real == (option is not None), "Supply --weights and --cp2k-assets together")
    directory = Path(option) if option is not None else None
    return {"directory": directory, "sha256": {name: digest(directory / name) for name in ASSETS} if real else {}}


def import_asset_hashes(assets, atoms):
    return assets["sha256"]


def configure_import(settings, boundary, elements, valence):
    settings = dict(settings)
    if "uks" not in settings and (settings.get("charge", 0), settings.get("multiplicity", 1)) == (0, 1):
        # Older neutral CP2K label receipts omit UKS entirely.
        settings.pop("charge", None)
        settings.pop("multiplicity", None)
    require(settings.get("periodic", boundary) == boundary, "Reference protocol periodicity differs")
    settings["periodic"] = boundary
    kinds = dict(settings.get("elements", {}))
    for symbol, count in valence.items():
        require(symbol in elements and type(count) is int and count > 0, f"Invalid valence for {symbol}")
        kinds[symbol] = dict(kinds.get(symbol, {}), valence=count)
    settings["elements"] = kinds
    return settings, [f"CP2K valence for {symbol} (--valence {symbol}=N)" for symbol in sorted(elements - kinds.keys())]


def export_import_settings(settings, spec, imported, stage, real):
    fields = {key: spec[key] for key in ("periodic", "cutoff", "rel_cutoff", "eps_scf", "kpoints", "gamma_centered",
              "charge", "multiplicity", "uks", "stress") if key in spec}
    if "uks" not in spec:
        fields.pop("charge")
        fields.pop("multiplicity")
    tables = {}
    if real:
        for name in ASSETS:
            target = stage / "assets" / name
            shutil.copyfile(imported["directory"] / name, target)
            require(digest(target) == imported["sha256"][name], f"CP2K asset changed during import: {name}")
        fields["asset_dir"] = "assets"
        tables["cp2k.sha256"] = imported["sha256"]
    tables.update({"cp2k.elements." + name: values for name, values in sorted(settings["elements"].items())})
    return fields, tables
