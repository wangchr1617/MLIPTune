"""Append-only observations and a checksummed full-precision restart point."""
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ase.io import write
import numpy as np

from .manifest import canonical, require
from .trust import open_regular, regular

TRACK = "trajectory.extxyz"
THERMO = "thermo.csv"
OUTLIERS = "extrapolation.extxyz"
FILES = (TRACK, THERMO, OUTLIERS)


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(canonical(data))
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def _row(values):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerow(values)
    return stream.getvalue().encode()


def _extxyz(atoms, info, unwrapped):
    frame = atoms.copy()
    frame.set_positions(atoms.get_positions(wrap=True, eps=0.))
    frame.info = {k: v for k, v in info.items() if v is not None}
    frame.set_array("id", None)
    frame.new_array("id", np.arange(1, len(atoms)+1))
    frame.set_array("unwrapped_A", None)
    frame.new_array("unwrapped_A", unwrapped)
    stream = io.StringIO()
    write(stream, frame, format="extxyz", columns=["symbols", "positions", "id", "unwrapped_A"],
          write_results=False)
    return stream.getvalue().encode()


def _hash_prefix(path, size):
    require(type(size) is int and size >= 0, "Invalid checkpoint offset")
    sha = hashlib.sha256()
    with open_regular(path) as stream:
        while size:
            buf = stream.read(min(size, 1 << 20))
            require(buf, f"Truncated trajectory output: {path.name}")
            sha.update(buf)
            size -= len(buf)
    return sha


class Journal(ExitStack):
    def __init__(self, directory):
        super().__init__()
        self.root = Path(directory)
        self.outputs = {}
        self.hashes = {}

    def start(self, protocol, resume):
        pin = protocol["identity_sha256"]
        if not resume:
            for name in FILES:
                self.outputs[name] = self.enter_context((self.root/name).open("xb"))
                self.hashes[name] = hashlib.sha256()
            return dict(identity_sha256=pin, branch=0, stage=0, last=None, continuation=None,
                        completed_steps=0, elapsed_fs=0., segments=[], outlier_count=0,
                        warnings=list(protocol["warnings"]))
        with open_regular(self.root/"checkpoint.json") as stream:
            record = json.load(stream)
        sha = record.pop("sha256")
        require(hashlib.sha256(canonical(record)).hexdigest() == sha, "Corrupt MLMD checkpoint")
        state = record["state"]
        require(state["identity_sha256"] == pin, "MLMD restart identity differs")
        require(record["status"] in ("paused", "running"), "Only paused or interrupted trajectories can resume")
        for name in FILES:
            previous = record["files"][name]
            self.hashes[name] = _hash_prefix(self.root/name, previous["size"])
            require(self.hashes[name].hexdigest() == previous["sha256"], f"Changed trajectory output: {name}")
        # Discard only incomplete trailing records written after the last committed step.
        for name in FILES:
            path = regular(self.root/name)
            fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
            f = self.enter_context(os.fdopen(fd, "wb"))
            f.seek(record["files"][name]["size"])
            f.truncate()
            self.outputs[name] = f
        return state

    def append(self, name, data):
        self.outputs[name].write(data)
        self.hashes[name].update(data)

    def observe(self, atoms, row, unwrapped, sample, outlier):
        if not (sample or outlier):
            return
        frame = _extxyz(atoms, row, unwrapped)
        if sample:
            self.append(TRACK, frame)
            if not self.outputs[THERMO].tell():
                self.append(THERMO, _row(row.keys()))
            self.append(THERMO, _row(row.values()))
        if outlier:
            self.append(OUTLIERS, frame)

    def checkpoint(self, state, status):
        files = {}
        for name, stream in self.outputs.items():
            stream.flush()
            os.fsync(stream.fileno())
            files[name] = dict(size=stream.tell(), sha256=self.hashes[name].hexdigest())
        record = dict(schema_version=1, status=status, state=state, files=files)
        atomic(self.root/"checkpoint.json", dict(record, sha256=hashlib.sha256(canonical(record)).hexdigest()))
