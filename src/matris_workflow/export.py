"""Export native MACE weights through the two MACE 0.3.17 LAMMPS wrappers."""
from contextlib import contextmanager, redirect_stdout
from itertools import chain
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import RLock

from ase.data import chemical_symbols

from .backends import mace
from .manifest import digest, require, save
from .trust import mace_runtime, model_source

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
