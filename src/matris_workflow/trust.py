"""Trust comes from the compute process, never TOML, Run JSON, or a model."""
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from types import MappingProxyType

from .errors import IntegrityError
from .manifest import digest

# Only the trusted worker populates this process-local registry. A fresh worker
# reauthorizes via an external receipt or a checked restore, never Run metadata.
_verified = ContextVar("mliptune_verified", default=None)
_scope = ContextVar("mliptune_trust", default=None)


def checked(condition, message):
    if not condition:
        raise IntegrityError(message)


def sha256(value):
    checked(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value),
            "A trusted lowercase SHA-256 digest is required")
    return value


def regular(path):
    """Reject traversal, links and special files before opening any contents."""
    path = Path(path).absolute()
    checked(".." not in path.parts and not path.is_symlink(), "Unsafe path or symbolic link")
    info = path.lstat()
    checked(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Expected a single-link regular file")
    return path


@contextmanager
def open_regular(path):
    path = regular(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        checked(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "File identity changed during open")
        yield stream


def _site_path(path, root):
    root = Path(root).absolute()
    checked(root.is_dir() and not root.is_symlink() and ".." not in root.parts, "Invalid trusted model root")
    checked(path.is_relative_to(root) and path.resolve(strict=True).is_relative_to(root.resolve(strict=True)),
            "Model is outside trusted root")
    current = path
    while True:
        mode = current.lstat().st_mode
        checked(not stat.S_ISLNK(mode) and not mode & 0o022, "Untrusted model path permissions or symlink")
        if current == root:
            break
        current = current.parent


@dataclass(frozen=True)
class TrustPolicy:
    """Explicit compute-side approvals. An empty policy authorizes no models."""

    model_root: str | Path | None = None
    model_sha256: str | None = None
    artifacts: Mapping[str, str] = field(default_factory=dict)
    manifest_sha256: str | None = None

    def __post_init__(self):
        if self.model_root is not None:
            checked(isinstance(self.model_root, (str, Path)) and str(self.model_root).strip(),
                    "Empty trusted model root")
        for pin in (self.model_sha256, self.manifest_sha256):
            if pin is not None:
                sha256(pin)
        checked(isinstance(self.artifacts, Mapping), "Expected a trusted path to SHA-256 map")
        pins = {}
        for path, pin in self.artifacts.items():
            checked(isinstance(path, str) and Path(path).is_absolute() and ".." not in Path(path).parts,
                    "Expected an absolute trusted artifact path")
            pins[path] = sha256(pin)
        object.__setattr__(self, "artifacts", MappingProxyType(pins))

    @contextmanager
    def activate(self):
        """Use this policy and a fresh checkpoint registry for one local worker context."""
        checked(current_policy() is None, "Cannot replace an active trust policy")
        token = _scope.set((self, {}))
        try:
            yield self
        finally:
            _scope.reset(token)


def current_policy():
    """The legacy environment is interpreted in one place. Ordinary local research needs no policy."""
    scope = _scope.get()
    if scope is not None:
        return scope[0]
    root = os.environ.get("MLIPTUNE_TRUSTED_MODEL_ROOT")
    pin = os.environ.get("MLIPTUNE_TRUSTED_MODEL_SHA256")
    artifacts = os.environ.get("MLIPTUNE_TRUSTED_ARTIFACTS")
    manifest = os.environ.get("MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256")
    if all(value is None for value in (root, pin, artifacts, manifest)):
        return None
    return TrustPolicy(root, pin, {} if artifacts is None else json.loads(artifacts), manifest)


def _registry():
    scope = _scope.get()
    if scope is not None:
        return scope[1]
    policy = current_policy()
    state = _verified.get()
    if state is None or policy != state[0]:
        # Do not carry copies or restored models into a different worker environment.
        state = (policy, {})
        _verified.set(state)
    return state[1]


def _grant(path):
    path = Path(path).absolute()
    policy = current_policy()
    if policy is not None and str(path) in policy.artifacts:
        return policy.artifacts[str(path)]
    return _registry().get(path)


def service_mode():
    return current_policy() is not None


def manifest_pin(supplied):
    policy = current_policy()
    expected = policy.manifest_sha256 if policy else None
    checked(supplied is None or expected is None or supplied == expected, "Conflicting trusted manifest SHA-256")
    return expected if expected is not None else supplied


def _model_pins(path, trusted_model_sha256, trusted_model_root, strict):
    policy = current_policy()
    granted = _grant(path)
    site = policy.model_root if policy is not None and granted is None else None
    pin = granted or (policy.model_sha256 if policy is not None else None)
    checked(policy is None or site is not None or pin, "No compute-side approval for this model")
    roots = [root for root in (site, trusted_model_root) if root is not None]
    pins = [sha256(pin) for pin in (pin, trusted_model_sha256)
            if pin is not None]
    if not roots and not pins:
        checked(not strict, "Set a compute-side trusted model root or external SHA-256")
        return None
    path = regular(path)
    for root in roots:
        checked(str(root).strip(), "Empty trusted model root")
        _site_path(path, root)
    return roots, pins


def verify_archived_model(path, expected):
    """Check the same compute approvals against the bytes hashed while packing."""
    roots, pins = _model_pins(path, expected, None, True)
    if roots:
        checked(not path.lstat().st_mode & 0o222, "Site models must be read-only")
    actual = digest(path)
    checked(all(ident == actual for ident in pins), "Model SHA-256 differs from trusted receipt")


def model_source(path, *, trusted_model_sha256=None, trusted_model_root=None, strict=False):
    """Return exactly the checked bytes. The local legacy API accepts operator-owned paths."""
    approval = _model_pins(path, trusted_model_sha256, trusted_model_root, strict)
    if approval is None:
        return path, None
    roots, pins = approval
    with open_regular(path) as stream:
        if roots:
            checked(not os.fstat(stream.fileno()).st_mode & 0o222, "Site models must be read-only")
        payload = stream.read()
    actual = hashlib.sha256(payload).hexdigest()
    checked(all(ident == actual for ident in pins), "Model SHA-256 differs from trusted receipt")
    return io.BytesIO(payload), actual


@contextmanager
def mace_runtime():
    """MACE 0.3.x sets a process-wide unsafe torch.load default on import."""
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def copy_checkpoint(source, target):
    """Copy an already authorized checkpoint and bind this new path to the same bytes."""
    stream, ident = model_source(source)
    if ident is None:
        shutil.copyfile(source, target)
    else:
        with Path(target).open("xb") as handle:
            shutil.copyfileobj(stream, handle)
        _registry()[Path(target).absolute()] = ident


def record_candidate(source, path):
    """Called immediately after a trusted backend writes its own output."""
    if service_mode() or _grant(source):
        _registry()[regular(path)] = digest(path)


def publish_directory(stage, target):
    """Move a private staging directory and its in-memory checkpoint identities."""
    stage.rename(target)
    registry = _registry()
    for path in list(registry):
        if path.is_relative_to(stage):
            registry[target / path.relative_to(stage)] = registry.pop(path)


def authorize_restored(root, models):
    """Only register verified, declared checkpoints from the authenticated Run."""
    _registry().update({root / relative: expected for relative, expected in models.items()})


@contextmanager
def verified_path(path, **trust):
    """A path-only backend gets a private snapshot of the checked bytes."""
    source, ident = model_source(path, **trust)
    if ident is None:
        yield path
        return
    with TemporaryDirectory() as temp:
        frozen = Path(temp) / ("verified.pth" if Path(path).suffix == ".pth" else "verified.pth.tar")
        with frozen.open("xb") as handle:
            shutil.copyfileobj(source, handle)
        yield frozen


@contextmanager
def pinned_snapshot(path, pin):
    """Temporarily authorize the checked bytes for one model load."""
    with verified_path(path, strict=True, trusted_model_sha256=pin) as snapshot:
        key = Path(snapshot).absolute()
        _registry()[key] = pin
        try:
            yield snapshot
        finally:
            _registry().pop(key, None)


def worker_pin(path):
    """Pass process-local identity to a spawned MD worker without modifying its job settings."""
    if path is not None and service_mode() and _grant(path) is None:
        # Spawned processes do not inherit a ContextVar. Resolve the approval before dispatch.
        return model_source(path, strict=True)[1]
    return _grant(path) if path is not None else None


@contextmanager
def accept_worker_pin(path, expected, managed):
    """Limit a spawned job to its one approved checkpoint, including in a reused worker."""
    checked(type(managed) is bool, "Missing MD worker trust mode")
    managed = managed or service_mode()
    checked(not managed or expected is not None, "Missing managed MD checkpoint approval")
    grants = {regular(path): sha256(expected)} if expected is not None else {}
    token = _scope.set((TrustPolicy() if managed else None, grants))
    try:
        yield
    finally:
        _scope.reset(token)
