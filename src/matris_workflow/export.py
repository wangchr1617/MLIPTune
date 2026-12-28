"""Export trusted model snapshots. Engine qualification is independent of conversion."""
from contextlib import contextmanager, redirect_stdout
from itertools import chain
import math
import os
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import RLock

from ase.data import chemical_symbols

from .backends import backend_capabilities, get_backend, mace, sevennet, validate_modal
from . import parallel
from .manifest import digest, require, save
from .trust import mace_runtime, model_source, regular

_export_lock = RLock()


@contextmanager
def _conversion_dtype(dtype):
    """MACE and cuEquivariance construct buffers using PyTorch's process default."""
    import torch

    with _export_lock:
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(getattr(torch, dtype))
            yield
        finally:
            torch.set_default_dtype(previous)


def _bind_polynomial_dtype(model, dtype):
    """cuEquivariance rebuilds its constant buffers from the descriptor on unpickle.

    With math_dtype=None the naive backend reconstructs float64 coefficients even
    after Module.to(float32). Preserve its backend, descriptor and output mapping.
    """
    from cuequivariance_torch import SegmentedPolynomial

    for name, block in list(model.named_modules()):
        if not isinstance(block, SegmentedPolynomial) or not any(
                b.is_floating_point() and b.dtype != dtype for b in block.buffers()):
            continue
        constructor, args = block.__reduce__()
        require(constructor is SegmentedPolynomial and len(args) == 6,
                "Unsupported cuEquivariance polynomial serialization")
        polynomial, method, _, outputs, label, options = args
        replacement = SegmentedPolynomial(polynomial, method=method, math_dtype=dtype,
                                          output_dtype_map=outputs, name=label, options=options)
        require(replacement.method == method, "cuEquivariance changed the requested backend")
        model.set_submodule(name, replacement)


def _convert(source, directory, *, interface, dtype, head):
    import torch
    from mace.calculators import LAMMPS_MACE

    model, selected = mace.load_native(source, "cpu", head)
    expected_dtype = getattr(torch, dtype)
    model = model.to(dtype=expected_dtype).eval()
    numbers = model.atomic_numbers.tolist()
    require(numbers and all(type(z) is int and 0 < z < len(chemical_symbols) for z in numbers)
            and len(set(numbers)) == len(numbers), "Invalid MACE element table")
    elements = [chemical_symbols[z] for z in numbers]
    cutoff = float(model.r_max)
    require(math.isfinite(cutoff) and cutoff > 0, "Invalid MACE cutoff")
    if interface == "libtorch":
        from e3nn.util import jit

        wrapper = jit.compile(LAMMPS_MACE(model, head=selected).to(dtype=expected_dtype))
        artifact = directory / "mace.model-lammps.pt"
    else:
        import cuequivariance_torch  # noqa: F401  Require the real conversion dependency.
        from mace.calculators.lammps_mliap_mace import LAMMPS_MLIAP_MACE
        from mace.cli.convert_e3nn_cueq import run as convert

        converted = convert(model)
        _bind_polynomial_dtype(converted, expected_dtype)
        converted.to(dtype=expected_dtype).eval()
        converted.lammps_mliap = True
        unified = LAMMPS_MLIAP_MACE(converted, head=selected)
        require(not unified.config.force_cpu and not unified.config.allow_cpu,
                "Unset MACE_FORCE_CPU and MACE_ALLOW_CPU for Kokkos")
        require(unified.element_types == elements and unified.rcutfac * 2 == cutoff
                and unified.dtype == expected_dtype, "ML-IAP conversion changed the model metadata")
        wrapper = unified.model.to(dtype=expected_dtype)
        artifact = directory / "mace.model-mliap_lammps.pt"
    require(wrapper.atomic_numbers.tolist() == numbers and float(wrapper.r_max) == cutoff
            and int(wrapper.head.item()) == model.heads.index(selected)
            and wrapper.r_max.dtype == expected_dtype
            and all(p.dtype == expected_dtype for p in chain(wrapper.parameters(), wrapper.buffers())
                    if p.is_floating_point()),
            "LAMMPS wrapper changed the element table, cutoff, head or precision")
    if interface == "libtorch":
        wrapper.save(str(artifact))
    else:
        torch.save(unified, artifact)
    return dict(artifact=artifact.name, artifact_sha256=digest(artifact), head=selected,
                elements=elements, cutoff_A=cutoff)


def export_lammps(model: str | Path, output: str | Path, *, interface: str, accelerator: str,
                  dtype: str, head: str | None = None, trusted_model_root: str | Path | None = None,
                  trusted_model_sha256: str | None = None) -> dict:
    """Export into a new directory. Supply trust only from outside the project or uploaded files.

    'accelerator' describes the target LAMMPS runtime. Conversion is performed on CPU.
    Multi-interaction ML-IAP requires Kokkos ghost exchange. Runtime approval is separate.
    """
    require(interface in ("libtorch", "mliap"), "Unknown LAMMPS interface")
    require(accelerator in ("cpu", "kokkos"), "Unknown LAMMPS accelerator")
    require(dtype in ("float32", "float64"), "Unknown LAMMPS dtype")
    require(interface != "mliap" or accelerator == "kokkos", "ML-IAP requires Kokkos ghost exchange")
    output = Path(output)
    require(not os.path.lexists(output), "Choose a new export directory")
    source, model_sha = model_source(model, trusted_model_sha256=trusted_model_sha256,
                                     trusted_model_root=trusted_model_root, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp) / "export"
        directory.mkdir(mode=0o700)
        with _conversion_dtype(dtype), mace_runtime(), redirect_stdout(sys.stderr):
            details = _convert(source, directory, interface=interface, dtype=dtype, head=head)
        result = dict(schema_version=1, kind="mace_potential", model_sha256=model_sha,
                      interface=interface, accelerator=accelerator, dtype=dtype, **details,
                      md_validated=False, irradiation_validated=False, evidence={})
        save(directory / "export_manifest.json", result)
        directory.rename(output)
    return result


def _sevennet_artifact(path, directory, interface, details):
    modal = details.get("modal")
    if interface == parallel.INTERFACE:
        from sevenn.scripts.deploy import deploy_parallel

        deploy_parallel(str(path), str(directory), modal=modal)
        files = parallel.layer_files(directory, details["message_passing_layers"])
        return dict(files=files, artifact_sha256=parallel.bundle_id(files))
    if interface == "ase":
        artifact = directory / "sevennet.pth"
        shutil.copyfile(path, artifact)
    elif interface == "mliap":
        import torch
        from sevenn.mliap import SevenNetMLIAPWrapper

        artifact = directory / "sevennet-mliap.pt"
        wrapper = SevenNetMLIAPWrapper(model_path=str(path), modal=modal)
        require(wrapper.cutoff == details["cutoff_A"] and
                set(wrapper.element_types).difference({"X"}) == set(details["elements"]),
                "ML-IAP conversion changed the cutoff or elements")
        torch.save(wrapper, artifact)
    else:
        from sevenn.scripts.deploy import deploy

        artifact = directory / "sevennet-e3gnn.pt"
        deploy(str(path), str(artifact), modal=modal)
    require(regular(artifact).stat().st_size > 0, "Empty SevenNet export")
    return dict(artifact=artifact.name, artifact_sha256=digest(artifact))


def export_model(model: str | Path, output: str | Path, *, backend: str, interface: str = "ase",
                 head: str | None = None, modal: str | None = None, accelerator: str | None = None,
                 dtype: str | None = None,
                 trusted_model_root: str | Path | None = None, trusted_model_sha256: str | None = None) -> dict:
    """Export a model into a new directory using compute-side trust, never an embedded pin."""
    spec = get_backend(backend)
    if modal is not None:
        validate_modal(backend, modal)
    require(interface in spec.exports, f"Unsupported {backend} interface: {interface!r}")
    trust = dict(trusted_model_root=trusted_model_root, trusted_model_sha256=trusted_model_sha256)
    if backend == "mace" and interface != "ase":
        return export_lammps(model, output, interface=interface, accelerator=accelerator,
                             dtype=dtype, head=head, **trust)
    require(backend in ("sevennet", "mace"), "Use the native MatRIS checkpoint for ASE")
    require(backend == "mace" or head is None, "MACE heads do not apply to SevenNet")
    require(accelerator is None, "Choose the runtime accelerator when qualifying this export")
    output = Path(output)
    require(not os.path.lexists(output), "Choose a new export directory")
    stream, ident = model_source(model, strict=True, **trust)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, redirect_stdout(sys.stderr):
        directory = Path(temp) / "export"
        directory.mkdir(mode=0o700)
        path = Path(temp) / ("verified" + spec.suffix)
        with path.open("xb") as file:
            shutil.copyfileobj(stream, file)
        if backend == "sevennet":
            details = sevennet.inspect_checkpoint(path, modal=modal)
            artifact = _sevennet_artifact(path, directory, interface, details)
        else:
            with mace_runtime():
                native, selected = mace.load_native(path, "cpu", head)
                numbers = native.atomic_numbers.tolist()
                require(numbers and all(type(z) is int and 0 < z < len(chemical_symbols) for z in numbers)
                        and len(set(numbers)) == len(numbers), "Invalid MACE element table")
                cutoff = float(native.r_max)
                require(math.isfinite(cutoff) and cutoff > 0, "Invalid MACE cutoff")
                details = dict(head=selected, elements=[chemical_symbols[z] for z in numbers],
                               cutoff_A=cutoff, dtype=str(native.r_max.dtype).removeprefix("torch."))
                path.rename(directory / "mace.model")
                artifact = dict(artifact="mace.model", artifact_sha256=ident)
        require(dtype is None or details["dtype"] == dtype, "Requested dtype differs from the native model")
        result = dict(schema_version=2, kind="interatomic_potential", backend=backend,
                      model_sha256=ident, interface=interface, **details, **artifact,
                      capabilities=backend_capabilities()["backends"][backend], md_validated=False,
                      irradiation_validated=False, evidence={})
        save(directory / "export_manifest.json", result)
        if interface == parallel.INTERFACE:
            parallel.verify_parallel_export(directory, digest(directory / parallel.MANIFEST))
        directory.rename(output)
    return result
