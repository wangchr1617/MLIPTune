"""Print SHA256SUMS for an unpacked source release (excluding local metadata)."""
from hashlib import file_digest
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    for package in ("matris_workflow", "mlip_tune"):
        base = root / "src" / package
        if base.is_symlink() or not (base / "__init__.py").is_file():
            raise ValueError(f"Missing source package: {package}")
        for path in sorted(base.rglob("*"), key=lambda entry: entry.as_posix()):
            if path.is_symlink():
                raise ValueError(f"Unexpected source link: {path.name}")
            if path.suffix in (".py", ".inp", ".sh"):
                with path.open("rb") as stream:
                    print(file_digest(stream, "sha256").hexdigest(), path.relative_to(root).as_posix(), sep="  ")


if __name__ == "__main__":
    main()
