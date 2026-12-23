"""Dry-run the public ML-IAP export contract. No model or torch installation."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlip_tune import export_lammps


# --8<-- [start:export]
def export(model, output, trusted_digest, head):
    return export_lammps(model, output, interface="mliap", accelerator="kokkos",
                         dtype="float64", head=head, trusted_model_sha256=trusted_digest)
# --8<-- [end:export]


def mock_conversion(source, directory, *, interface, dtype, head):
    assert source.read() == b"synthetic model input"
    assert (interface, dtype, head) == ("mliap", "float64", "default")
    artifact = directory / "placeholder.txt"
    artifact.write_bytes(b"mock output only")
    return dict(artifact=artifact.name, artifact_sha256=sha256(artifact.read_bytes()).hexdigest(),
                elements=["Si"], head=head, cutoff_A=6.0)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        model = root / "synthetic.model"
        model.write_bytes(b"synthetic model input")
        pin = sha256(b"synthetic model input").hexdigest()
        with patch("matris_workflow.export._conversion_dtype", return_value=nullcontext()), \
                patch("matris_workflow.export._convert", autospec=True, side_effect=mock_conversion):
            result = export(model, root / "output", pin, "default")
        manifest = json.loads((root / "output/export_manifest.json").read_text())
        assert manifest == result and manifest["model_sha256"] == pin
        assert manifest["artifact_sha256"] != pin
        assert manifest["md_validated"] is False and manifest["irradiation_validated"] is False
        print("Mock ML-IAP manifest checked. No model converted.")
