"""Shared Python API for one immutable, auditable MLIPTune round."""
import contextlib
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from . import acquisition, diagnostics, plots, samplers, training
from .backends import backend_name, get_backend, validate_model
from .checkpoint_policy import training_files
from .errors import ConfigError, GateNotPassedError, IntegrityError, StageOrderError
from .example import cp2k_replay, predict as replay_predict
from .file_lock import file_lock
from .manifest import (atomic_json, canonical, checked_label, child, digest, file_map, geometry, geometry_id,
                       load, paths_overlap, protected_files, require, same_path, save, token, write_geometry)
from .oracles import get_oracle
from .recipes import DEFAULT, get_recipe
from .splits import validate_groups
from .trust import copy_checkpoint, publish_directory, record_candidate

STAGES = ("diagnose", "propose", "plan", "sample", "select", "label-pack", "train", "continuation", "validate")
VERSIONS = {"schema_version": 1, "workflow_version": "0.6.1"}


class _ReplayCalculator(Calculator):
    """Evaluate the synthetic replay energy and its analytic forces."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, coefficient: float):
        super().__init__()
        self.coefficient = coefficient

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = replay_predict(self.atoms, self.coefficient)
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}


def _verify_digest(path: Path, expected: str, message: str) -> None:
    try:
        actual = digest(path)
    except OSError as error:
        raise IntegrityError(f"{message}: cannot read {path}") from error
    if actual != expected:
        raise IntegrityError(f"{message}: SHA-256 differs for {path}")


class Run:
    """Initialize or reopen a frozen MLIPTune round or iterative campaign."""

    def __init__(self, root: str | Path) -> None:
        """Open a run directory and verify the frozen input receipt."""
        self.root = Path(root).resolve()
        inputs = self.root / "inputs"
        if not self.root.is_dir():
            raise StageOrderError(f"Run directory does not exist: {self.root}. Initialize the run first.")
        self.state = self._verify(inputs)
        try:
            self.config = load(inputs / "config.json")
            self.inventory = load(inputs / "inventory.json")
        except (OSError, ValueError) as error:
            raise IntegrityError(f"Cannot read frozen inputs in {inputs}: {error}") from error
        self.recipe = get_recipe(self.config.get("recipe", DEFAULT))

    @property
    def backend(self) -> str:
        """Return the selected model backend or 'replay'."""
        return backend_name(self.config)

    @property
    def is_real(self) -> bool:
        """Return whether the run uses a real model backend."""
        return self.backend != "replay"

    @property
    def sampling_strategy(self) -> str:
        """Return the sampling strategy selected by the frozen configuration."""
        return samplers.strategy(self.config, self.recipe)

    @property
    def uses_stored_windows(self) -> bool:
        """Return whether sampling reads frozen geometries from disk."""
        return not self.is_real or self.sampling_strategy == "trajectory_pool"

    @property
    def oracle(self) -> ModuleType:
        """Return the reference calculator adapter selected by the run."""
        return get_oracle(self.config)

    @property
    def oracle_settings(self) -> dict[str, Any]:
        """Return the frozen reference protocol settings."""
        return self.config.get(self.oracle.NAME, {})

    @property
    def uses_stress(self) -> bool:
        """Return whether the reference protocol includes stress."""
        return self.oracle_settings.get("stress") is True

    @classmethod
    def initialize(cls, config_file: str | Path, root: str | Path) -> "Run":
        """Freeze the project configuration and create a new run."""
        config_file = Path(config_file).resolve()
        try:
            config = tomllib.loads(config_file.read_text())
        except (OSError, ValueError) as error:
            raise ConfigError(f"Cannot read project configuration {config_file}: {error}") from error
        for key in ("schema_version", "mode", "inventory", "label_budget", "model", "gates"):
            name = f"[{key}]" if key in ("model", "gates") else key
            if key not in config:
                raise ConfigError(f"{config_file} is missing {name}. Add {name} to the project TOML "
                                  "or run mlip-tune check --config to review all issues.")
        for key in ("model", "gates", "sampling", "training", "selection", "cp2k", "vasp"):
            if key in config and not isinstance(config[key], dict):
                raise ConfigError(f"{config_file}: [{key}] must be a TOML table. Use a [{key}] section.")
        try:
            require(config["schema_version"] == 1, "Unsupported workflow schema")
            require(not {"iteration_parent", "iteration_feedback"}.intersection(config),
                    "Iteration lineage and feedback are generated by the workflow")
            sampling = config.get("sampling", {})
            if sampling.get("strategy") == "iterative_md":
                from .iteration import configure

                configure(config)
            require(isinstance(config["inventory"], str) and bool(config["inventory"]),
                    "Set inventory to the relative path of the inventory JSON")
            inventory_file = child(config_file.parent, config["inventory"])
            inventory = load(inventory_file)
            require(isinstance(inventory, dict), f"Expected an inventory JSON object in {inventory_file}")
            require(all(not {"md_restart", "iteration_series"}.intersection(row)
                        for row in inventory.get("branches", [])),
                    "MD restart states are generated by the workflow")
            return cls._initialize(config, inventory, config_file.parent, Path(root).resolve())
        except IntegrityError:
            raise
        except KeyError as error:
            raise ConfigError(f"{config_file}: required field {error.args[0]!r} is missing from the project "
                              f"configuration or inventory ({config['inventory']}). Add the field and run "
                              "mlip-tune check --config to review the project.") from error
        except (OSError, ValueError, TypeError) as error:
            raise ConfigError(f"{config_file}: {error}") from error

    @classmethod
    def _initialize(cls, config, inventory, source, root):
        backend = backend_name(config)
        real = backend != "replay"
        if real:
            validate_model(backend, config["model"])
        recipe = get_recipe(config.setdefault("recipe", DEFAULT))
        pool = samplers.strategy(config, recipe)
        sampling = config.get("sampling", {})
        oracle = get_oracle(config)
        reference = config.get(oracle.NAME, {})
        model_training = config.get("training", {})
        if oracle.NAME != "cp2k":
            require(real, "VASP requires a real workflow")
        if oracle.NAME != "cp2k" or "stress" in reference:
            oracle.reference_protocol(reference, recipe)
        stress = reference.get("stress") is True
        if stress or sampling.get("ensemble") == "npt":
            require(recipe.name == "periodic" and real and get_backend(backend).supports_stress
                    and reference.get("periodic", "XYZ") == "XYZ",
                    "Stress-aware workflows require a stress-capable backend and XYZ periodic geometry")
        if sampling.get("ensemble") == "npt":
            require(pool in ("parallel_md", "iterative_md"), "NPT requires a molecular dynamics sampler")
        if model_training.get("stress_weight") or "stress_eV_A3" in config["gates"]:
            require(stress, f"Stress training and acceptance gates require {oracle.NAME}.stress = true")
        if pool == "phonon":
            require(real, "Phonon sampling requires a real model backend")
            samplers.phonon_settings(config["sampling"])
        seeds = acquisition.ensemble_seeds(config, backend)
        if "selection" in config or (seeds and pool == "iterative_md"):
            config["selection"] = acquisition.settings(config, backend)
        require(type(config["label_budget"]) is int and config["label_budget"] >= recipe.min_label_budget,
                f"{recipe.name} requires a label budget of at least {recipe.min_label_budget}")
        gates = config["gates"]
        directional = ("directional_eV_A",) if recipe.name == DEFAULT or "directional_eV_A" in gates else ()
        stress_gates = ("stress_eV_A3",) if "stress_eV_A3" in gates else ()
        for gate in ("pair_eV", "force_eV_A", *directional, *stress_gates):
            value = gates.get(gate)
            require(type(value) in (int, float) and np.isfinite(value) and value > 0, f"Invalid gate: {gate}")
        training_config = training.options(backend, model_training, gates=gates)
        if training_config["strategy"] == "multihead_replay":
            require(config["model"].get("head"), "Multihead replay requires an explicit target head")
        if real:
            training.validate_memory_device(training_config["memory_mode"], config["model"]["device"])
        if pool in ("parallel_md", "iterative_md"):
            require(real, "MD sampling requires a real model backend")
            samplers.md_trajectory_settings(pool, config["sampling"], inventory.get("branches", []))
        if config.get("sampling", {}).get("adaptive"):
            require(inventory.get("development"), "Adaptive iteration needs labeled development structures")
        for name in ("branches", "development", "evaluation", "replay", "protocol_exclusions"):
            inventory.setdefault(name, [])
        require(not inventory.get("missing_reference_labels"),
                "Prepare again with reference labels for every development and evaluation frame")
        rows = [row for name in ("development", "evaluation", "replay") for row in inventory[name]]
        ids = [token(row["id"]) for row in [*rows, *inventory["branches"]]]
        require(len(set(ids)) == len(ids), "Repeated path or frame identifier")
        require(inventory["branches"] and inventory["evaluation"], "Training branches and evaluation geometry required")
        validate_groups(inventory)
        groups = {}
        for name, records in (("train", inventory["branches"] + inventory["replay"]),
                              ("development", inventory["development"]), ("evaluation", inventory["evaluation"])):
            for row in records:
                if recipe.name == "periodic" and not row.get("network"):
                    row["network"] = row.get("trajectory_group") or row.get("branch") or row["id"]
                for dimension in ("network", "trajectory_group"):
                    if dimension in row:
                        value = (dimension, row[dimension])
                        require(groups.setdefault(value, name) == name, f"Cross-split {dimension}: {value[1]}")
                require(row.get("network"), "Missing split group ID")

        train_files, evaluation_files, label_files = set(), set(), set()
        for branch in inventory["branches"]:
            if not real or pool == "trajectory_pool":
                windows = branch.get("windows")
                require(isinstance(windows, list) and windows
                        and all(isinstance(path, str) and path for path in windows),
                        "Each trajectory-pool branch requires stored windows")
                train_files.update(windows)
            else:
                train_files.add(branch["seed"])
        for name in ("replay", "development"):
            for row in inventory[name]:
                (train_files if name == "replay" else evaluation_files).add(row["geometry"])
                label_files.add(row["label"])
        evaluation_files.update(r["geometry"] for r in inventory["evaluation"])
        evaluation_files.update(inventory["protocol_exclusions"])
        protected = protected_files(child(source, row["label"]) for row in inventory["evaluation"])
        opened = [child(source, name) for name in train_files | evaluation_files | label_files]
        if real:
            for model in [config["model"], *config.get("selection", {}).get("members", [])]:
                checkpoint = child(source, model["weights"])
                require((source / model["weights"]).absolute() == checkpoint, "Checkpoint path uses an alias")
                opened.append(checkpoint)
            if oracle.NAME == "cp2k":
                opened.extend(child(source, reference["asset_dir"]) / name for name in oracle.ASSETS)
            else:
                opened.extend(source / spec["path"] for spec in oracle._external_assets(reference).values())
        require(not any(protected(path) for path in opened),
                "Independent label cannot be included in a training or geometry input")
        training_geometry = [geometry(child(source, name)) for name in train_files]
        evaluation_geometry = [geometry(child(source, name)) for name in evaluation_files]
        if stress or sampling.get("ensemble") == "npt" or oracle.NAME == "vasp":
            require(all(atoms.pbc.all() for atoms in training_geometry + evaluation_geometry),
                    "This reference and sampling protocol requires XYZ periodic input geometries")
        require(all(not paths_overlap(left, right, 1e-5, ignore_ids=recipe.name == "periodic")
                    for left in training_geometry for right in evaluation_geometry),
                "Geometry overlap between training and evaluation splits")
        development_geometry = [geometry(child(source, row["geometry"])) for row in inventory["development"]]
        independent_geometry = [geometry(child(source, row["geometry"])) for row in inventory["evaluation"]]
        require(all(not paths_overlap(left, right, 1e-5, ignore_ids=recipe.name == "periodic")
                    for left in development_geometry for right in independent_geometry),
                "Geometry overlap between development and evaluation splits")
        if real:
            require(all(len(row.get("label_sha256", "")) == 64
                        for row in inventory["evaluation"]), "Independent label digests required")
        require(not root.exists(), f"Run already exists: {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "run"
            inputs = stage / "inputs"
            assets = inputs / "data"
            assets.mkdir(parents=True)
            for filename in sorted(train_files | evaluation_files | label_files):
                dest = child(assets, filename)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(child(source, filename), dest)
                expected = inventory.get("file_sha256", {}).get(filename)
                if expected is not None:
                    _verify_digest(dest, expected, f"Imported file hash mismatch: {filename}")
            model = config["model"]
            if real:
                weight = child(source, model["weights"])
                _verify_digest(weight, model["sha256"], "Starting weight digest mismatch")
                copy_checkpoint(weight, inputs / ("starting" + get_backend(backend).suffix))
                for index, member in enumerate(config.get("selection", {}).get("members", [])):
                    weights = child(source, member["weights"])
                    _verify_digest(weights, member["sha256"], f"Committee checkpoint {index + 1} digest mismatch")
                    (inputs / "committee").mkdir(exist_ok=True)
                    copy_checkpoint(weights, inputs / "committee" /
                                    (str(index + 1) + get_backend(member["backend"]).suffix))
                oracle.initialize_assets(reference, source, inputs / "assets")
            save(inputs / "config.json", config)
            save(inputs / "inventory.json", inventory)
            save(inputs / "receipt.json", dict(VERSIONS, files=file_map(inputs),
                 replay_evaluation_root=str(source) if config["mode"] == "replay" else None))
            publish_directory(stage, root)
        return cls(root)

    @staticmethod
    def _verify(path):
        try:
            receipt = load(path / "receipt.json")
            actual = file_map(path)
            if path.name == "train":
                actual = training_files(path, actual, receipt["files"])
            matches = (isinstance(receipt, dict) and receipt.get("schema_version") == 1
                       and actual == receipt.get("files"))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise IntegrityError(f"Cannot verify frozen artifacts in {path}: {error}") from error
        if not matches:
            raise IntegrityError(f"Frozen artifacts changed: {path.name} ({path})")
        return receipt

    @contextlib.contextmanager
    def _locked(self):
        with file_lock(self.root / ".lock"):
            if self._verify(self.root / "inputs") != self.state:
                raise IntegrityError(f"Run identity changed: {self.root}")
            yield

    def _report(self, stage):
        path = self.root / stage
        if not path.exists():
            raise StageOrderError(f"Stage {stage!r} has no report in {self.root}. Complete {stage} first.")
        receipt = self._verify(path)
        for dependency, sha in receipt.get("dependencies", {}).items():
            require(dependency in STAGES, "Invalid stage dependency")
            dep = self.root / dependency
            _verify_digest(dep / "receipt.json", sha, f"Stage dependency changed: {dependency}")
            self._verify(dep)
        try:
            return load(path / "report.json")
        except (OSError, ValueError) as error:
            raise IntegrityError(f"Cannot read frozen report {path / 'report.json'}: {error}") from error

    def _publish(self, name, dependencies, prepare):
        with self._locked():
            if (self.root / "validate").exists() and not (self.root / name).exists():
                raise StageOrderError("Independent validation is terminal")
            if (self.root / "train").exists() and name in ("sample", "select", "label-pack") and not (self.root / name).exists():
                raise StageOrderError("A fitted round cannot return to sampling or labeling")
            # Verify earlier published stages even when returning a cached result.
            for stage in STAGES[:STAGES.index(name)]:
                if (self.root / stage).exists():
                    self._report(stage)
            if (self.root / name).exists():
                return self._report(name)
            for dependency in dependencies:
                self._report(dependency)
            with TemporaryDirectory(dir=self.root) as tmp:
                stage = Path(tmp) / name
                stage.mkdir()
                data = prepare(stage)
                save(stage / "report.json", data)
                save(stage / "receipt.json", dict(VERSIONS, files=file_map(stage),
                     dependencies={d: digest(self.root / d / "receipt.json") for d in dependencies}))
                publish_directory(stage, self.root / name)
                return data

    def _data(self, name):
        return child(self.root / "inputs" / "data", name)

    def _structures(self, rows, stage=None):
        return {r["id"]: geometry(child(self.root / stage, r["geometry"]) if stage
                                 else self._data(r["geometry"])) for r in rows}

    @property
    def _multihead(self):
        return self.config.get("training", {}).get("strategy") == "multihead_replay"

    def _labeled(self, rows, label_root=None, *, training_history=False):
        structures = self._structures(rows)
        frames = {}
        for row in rows:
            location = child(label_root, row["label"]) if label_root else self._data(row["label"])
            raw = load(location)
            quantity = "electronic_free_energy"
            role = row.get("data_role", "replay")
            if training_history and self._multihead:
                require(role in ("target", "replay"), f"Unknown training data role: {role!r}")
            if training_history and self._multihead and role == "replay":
                require(digest(location) == row.get("label_sha256"), f"Replay label digest differs: {row['id']}")
                source = raw.get("replay_source", {})
                require(isinstance(source, dict) and source.get("kind") in ("reference", "teacher"),
                        f"Replay label source is required: {row['id']}")
                quantity = raw.get("energy_quantity")
                if source["kind"] == "teacher":
                    sha = source.get("checkpoint_sha256", "")
                    require(source.get("head") == self.config["training"]["replay_head"]
                            and isinstance(sha, str) and len(sha) == 64
                            and all(c in "0123456789abcdef" for c in sha) and quantity == "potential_energy",
                            f"Teacher label head, energy quantity, or checkpoint digest differs: {row['id']}")
                else:
                    require(isinstance(source.get("method"), str) and source["method"].strip()
                            and quantity in ("electronic_free_energy", "electronic_total_energy"),
                            f"Replay reference method or energy quantity is missing: {row['id']}")
            elif self.is_real:
                require(raw.get("backend") != "replay", "Synthetic labels cannot be used as DFT")
                require(raw.get("reference_protocol") == self.oracle.reference_protocol(self.oracle_settings, self.recipe),
                        f"Incompatible reference protocol: {row['id']}")
                require(raw.get("asset_hashes") == self.oracle.asset_hashes(self.oracle_settings, structures[row["id"]]),
                        f"Incompatible reference assets: {row['id']}")
            frames[row["id"]] = structures[row["id"]], checked_label(
                raw, structures[row["id"]], energy_quantity=quantity, require_stress=self.uses_stress)
        return frames

    def _starting(self):
        if not self.is_real:
            return self.config["model"]
        return self.root / "inputs" / ("starting" + get_backend(self.backend).suffix)

    def _evaluation(self, rows, checkpoint, label_root=None):
        if not rows:
            return {"points": [], "pairs": [], "failures": [], "passed": False}
        frames = self._labeled(rows, label_root)
        structures = {key: value[0] for key, value in frames.items()}
        for row in rows:
            self.recipe.check_state(structures[row["id"]], row)
        pairs = self.recipe.segments(rows, structures)
        if self.uses_stress:
            predict = training.predictor(self.backend, self.config["model"], checkpoint, stress=True)
        else:
            predict = training.predictor(self.backend, self.config["model"], checkpoint)
        return diagnostics.evaluate(rows, frames, pairs, predict, self.config["gates"],
                                    force_observables=self.recipe.force_observables,
                                    require_pairs=self.recipe.require_pairs)

    def diagnose(self, *, execute: bool = False) -> dict[str, Any]:
        """Measure starting-model errors on the development split."""
        def prepare(_):
            if self.is_real and self.inventory["development"] and not execute:
                raise StageOrderError("Real diagnostics requires explicit execute=True")
            return self._evaluation(self.inventory["development"], self._starting())
        return self._publish("diagnose", [], prepare)

    def propose(self) -> dict[str, Any]:
        """Propose a sampling and labeling scope for review."""
        return self._publish("propose", ["diagnose"], lambda _: self.recipe.propose(
            self._report("diagnose"), self.inventory["branches"], self.config,
            has_development=bool(self.inventory["development"])))

    def _check_budget(self, budget):
        minimum, maximum = self.recipe.min_label_budget, self.config["label_budget"]
        require(type(budget) is int and minimum <= budget <= maximum,
                f"Label budget must be between {minimum} and {maximum}")

    def draft_plan(self, budget: int, output: str | Path, *, note: str | None = None) -> dict[str, Any]:
        """Write a reviewable plan with the requested label budget."""
        with self._locked():
            self._check_budget(budget)
            proposal = self._report("propose")
            out = Path(output).resolve()
            require(not out.is_relative_to(self.root), "Write the draft plan outside the run directory")
            review = dict(proposal, budget=budget, review_note=note or f"Set label budget to {budget}")
            with out.open("xb") as handle:
                handle.write(canonical(review))
            return {"file": str(out), "budget": budget, "branches": review["branches"], "frozen": False}

    def freeze(self, plan_file: str | Path) -> dict[str, Any]:
        """Publish the reviewed plan as a frozen sampling scope."""
        try:
            reviewed = load(plan_file)
        except (OSError, ValueError) as error:
            raise ConfigError(f"Cannot read reviewed plan {plan_file}: {error}") from error
        if not (isinstance(reviewed, dict) and isinstance(reviewed.get("branches"), list)
                and all(isinstance(name, str) for name in reviewed["branches"])
                and type(reviewed.get("budget")) is int):
            raise ConfigError(f"Invalid reviewed plan {plan_file}. Use the proposal JSON with a branches list "
                              "and an integer budget.")
        def prepare(_):
            proposed = self._report("propose")
            branches = reviewed["branches"]
            require(branches and len(set(branches)) == len(branches), "Select at least one unique branch")
            require(set(branches) <= {b["id"] for b in self.inventory["branches"]}, "Unknown branch")
            budget = reviewed["budget"]
            self._check_budget(budget)
            require(branches == proposed["branches"] and budget == proposed["budget"]
                    or reviewed.get("review_note"), "Edited proposal requires review_note")
            return {"branches": branches, "budget": budget, "review_note": reviewed.get("review_note"),
                    "proposal_sha256": digest(self.root / "propose" / "report.json")}
        result = self._publish("plan", ["propose"], prepare)
        require(result["branches"] == reviewed["branches"] and result["budget"] == reviewed["budget"]
                and result["review_note"] == reviewed.get("review_note"),
                "Plan already frozen with different scope; start a new run")
        return result

    def sample(self, *, execute: bool = False) -> dict[str, Any]:
        """Publish sampled structures for the frozen plan."""
        def prepare(stage):
            plan = self._report("plan")
            stored = self.uses_stored_windows
            if not stored and not execute:
                raise StageOrderError("Real sampling requires explicit execute=True")
            strategy = self.sampling_strategy
            branches = [branch for branch in self.inventory["branches"] if branch["id"] in plan["branches"]]
            sampling = self.config.get("sampling", {})
            md = {}
            if strategy in ("parallel_md", "iterative_md"):
                require(strategy != "parallel_md" or len(branches) >= 2,
                        "Keep at least two branches in a parallel MD plan")
                jobs = [(self.backend, self._starting(), self.config["model"], self._data(branch["seed"]),
                         sampling, branch) for branch in branches]
                default_workers = 2 if strategy == "parallel_md" else 1
                workers = min(sampling.get("workers", default_workers), len(jobs))
                md = {key: (windows, state) for key, windows, state in samplers.parallel_md(jobs, workers)}
            calc = None if stored or md else training.build_calculator(
                self.backend, self._starting(), self.config["model"])
            rows = []
            for branch in branches:
                if stored:
                    windows = ((geometry(self._data(name)), {"converged": True}) for name in branch["windows"])
                elif md:
                    windows = md[branch["id"]][0]
                else:
                    seed = geometry(self._data(branch["seed"]))
                    if strategy == "phonon":
                        windows = samplers.phonon_windows(seed, calc, sampling)
                    else:
                        windows = self.recipe.sample_windows(seed, branch, calc, stage)
                for i, (atoms, metadata) in enumerate(windows):
                    key = f"{branch['id']}-{i:03d}"
                    filename = key + ".extxyz"
                    write_geometry(stage / filename, atoms)
                    rows.append({"id": key, "branch": branch["id"], "geometry": filename,
                                 "window": i, **{k: branch[k] for k in ("network", "recipe", "mapping") if k in branch},
                                 **metadata})
            report = {"frames": rows, "mode": self.config["mode"], "source": strategy if self.is_real else "replay"}
            if md:
                report["trajectories"] = {key: state for key, (_, state) in md.items()}
                report["sampling_checkpoint_sha256"] = digest(self._starting())
            return report
        return self._publish("sample", ["plan"], prepare)

    def select(self, *, execute: bool = False) -> dict[str, Any]:
        """Select label candidates from the frozen sample pool."""
        def prepare(_):
            windows = self._report("sample")["frames"]
            excluded = [geometry(self._data(r["geometry"])) for name in ("development", "evaluation")
                        for r in self.inventory[name]]
            excluded.extend(geometry(self._data(name)) for name in self.inventory["protocol_exclusions"])
            anchors = [row for row in self.inventory["replay"]
                       if not self._multihead or row.get("data_role") == "target"]
            previous = self._labeled(anchors, training_history=True)
            known = {geometry_id(atoms): (name, atoms) for name, (atoms, _) in previous.items()}
            require(len(known) == len(previous), "Repeated geometry in historical training labels")
            policy = self.config.get("selection", {})
            extra = {}
            if (self.recipe.name == "periodic" and self.sampling_strategy == "trajectory_pool"
                    and self.config.get("sampling", {}).get("allow_labeled_pool") is True):
                extra["allow_labeled_pool"] = True
            members = policy.get("members", [])
            relative = {key: policy[key] for key in ("top_k", "top_fraction") if key in policy}
            if members:
                require(execute, "Committee prediction requires explicit execute=True")
                predictors = []
                for i, member in enumerate(members, 1):
                    checkpoint = self.root / "inputs" / "committee" / (
                        str(i) + get_backend(member["backend"]).suffix)
                    predictors.append(training.predictor(member["backend"], member, checkpoint))
                focus = policy.get("focus_elements")
                global_scores, focus_counts = {}, {}

                def committee_score(atoms, row):
                    if focus:
                        indices = acquisition.focus_indices(atoms, focus, policy.get("focus_radius_A"))
                        focus_counts[row["id"]] = len(indices)
                    else:
                        indices = self.recipe.force_observables(atoms, row)[0]
                    spread = acquisition.atom_force_spread(atoms, predictors)
                    global_scores[row["id"]] = float(spread.max())
                    return float(spread[np.asarray(indices, dtype=int)].max())

                extra = {"score": committee_score, "min_score": policy["min_force_std_eV_A"]}
                if relative:
                    extra["relative"] = relative
            feedback = self.config.get("iteration_feedback")
            if feedback:
                from ase.geometry import find_mic

                target = geometry(self._data(feedback["geometry"]))

                def distance(atoms):
                    if not same_path(atoms, target):
                        return None
                    _, distances = find_mic(atoms.positions - target.positions, atoms.cell, atoms.pbc)
                    return float(np.sqrt(np.square(distances).mean()))

                extra["priority"] = distance
            report = self.recipe.select(windows, self._structures(windows, "sample"), excluded,
                                        self._report("plan")["budget"],
                                        allow_unconverged=self.config.get("allow_unconverged", False),
                                        known=known, **extra)
            report["strategy"] = "committee" if members else "pca_fps"
            if feedback:
                report["feedback"].update(feedback)
            if members:
                report["global_committee_scores_eV_A"] = global_scores
                report["committee"] = {"metric": ("max_focus_force_std_eV_A" if focus
                                                 else "max_core_force_std_eV_A"),
                                       "min_force_std_eV_A": policy["min_force_std_eV_A"],
                                       "members": [{"backend": m["backend"], "sha256": m["sha256"],
                                                    "head": m.get("head")} | {
                                                        key: m[key] for key in ("bootstrap_sha256",) if key in m
                                                    } for m in members],
                                       **relative}
                if focus:
                    report["committee"].update({key: policy[key] for key in ("focus_elements", "focus_radius_A")
                                                if key in policy})
                    report["committee_focus_atom_counts"] = focus_counts
                    report["committee_ranking_comparison"] = acquisition.compare_rankings(
                        global_scores, report["committee_scores_eV_A"],
                        {row["id"] for row in report["frames"]})
            elif policy.get("strategy") == "committee":
                report["committee_bootstrap"] = "pca_fps"
            return report
        return self._publish("select", ["sample"], prepare)

    def prepare_labels(self) -> dict[str, Any]:
        """Write an immutable portable package of reference jobs."""
        def prepare(stage):
            selected = self._report("select")["frames"]
            oracle, settings = self.oracle, self.oracle_settings
            spec = oracle.reference_protocol(settings, self.recipe)
            asset_hashes = oracle.prepare_pack(settings, self.root / "inputs" / "assets", stage, real=self.is_real)
            jobs = []
            for row in selected:
                case = stage / "cases" / row["id"]
                case.mkdir(parents=True)
                shutil.copyfile(self.root / "sample" / row["geometry"], case / "geometry.extxyz")
                atoms = geometry(case / "geometry.extxyz")
                rendered = oracle.write_case(case, atoms, spec, settings, self.recipe)
                jobs.append({"id": row["id"], "geometry_id": geometry_id(atoms),
                             "network": row["network"], "recipe": row["recipe"], **rendered})
            (stage / "case-list.txt").write_text("".join(row["id"] + "\n" for row in jobs))
            report = {"jobs": jobs, "protocol": spec, "mode": self.config["mode"], "asset_hashes": asset_hashes}
            if oracle.NAME != "cp2k":
                report["oracle"] = oracle.NAME
            return report
        return self._publish("label-pack", ["select"], prepare)

    @classmethod
    def replay_labels(cls, bundle: str | Path, output: str | Path) -> Path:
        """Generate synthetic reference outputs for a replay label package."""
        bundle, output = Path(bundle).resolve(), Path(output).resolve()
        cls._verify(bundle)
        report = load(bundle / "report.json")
        require(report["mode"] == "replay", "Synthetic results require a replay bundle")
        require(not output.exists(), f"Replay output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "replay-results"
            stage.mkdir()
            for row in report["jobs"]:
                source = bundle / "cases" / token(row["id"])
                dest = stage / row["id"]
                dest.mkdir()
                atoms = geometry(source / "geometry.extxyz")
                (dest / "output.log").write_text(cp2k_replay(atoms, report["protocol"]))
                (dest / "exit-code").write_text("0\n")
                (dest / "input-hashes").write_text(f"{row['input_sha256']}  input.inp\n")
            stage.rename(output)
        return output

    def _collected(self):
        directory = self.root / "labels"
        return {p.name: self._report_case(p) for p in sorted(directory.glob("*")) if p.is_dir()}

    @classmethod
    def _report_case(cls, path):
        cls._verify(path)
        return load(path / "label.json")

    def collect(self, results: str | Path) -> dict[str, Any]:
        """Verify and register reference outputs, leaving failed cases pending."""
        results = Path(results).resolve()
        with self._locked():
            if (self.root / "train").exists() or (self.root / "validate").exists():
                raise StageOrderError("A fitted round cannot accept additional references")
            pack = self._report("label-pack")
            oracle = self.oracle
            require(pack.get("oracle", "cp2k") == oracle.NAME, "Label pack oracle differs from the frozen run")
            directory = self.root / "labels"
            directory.mkdir(exist_ok=True)
            accepted = self._collected()
            failures = {}
            for job in pack["jobs"]:
                key = token(job["id"])
                if key in accepted:
                    require(accepted[key]["input_sha256"] == job["input_sha256"], "Stale accepted label")
                    continue
                source = child(results, key)
                try:
                    atoms = geometry(self.root / "label-pack" / "cases" / key / "geometry.extxyz")
                    label = oracle.read_case(source, job, pack, atoms)
                except (OSError, ValueError) as error:
                    failures[key] = str(error)
                    continue
                label.update(input_sha256=job["input_sha256"], reference_protocol=pack["protocol"],
                             asset_hashes=oracle.used_asset_hashes(job, pack), backend=pack["mode"])
                with TemporaryDirectory(dir=self.root) as tmp:
                    dest = Path(tmp) / key
                    dest.mkdir()
                    for name in oracle.RESULT_FILES:
                        shutil.copyfile(source / name, dest / name)
                    output_hash = digest(dest / oracle.OUTPUT)
                    require(label.get("output_sha256", output_hash) == output_hash,
                            f"{oracle.NAME.upper()} output changed during collection")
                    label["output_sha256"] = output_hash
                    save(dest / "label.json", label)
                    save(dest / "receipt.json", dict(VERSIONS, files=file_map(dest),
                         reference_protocol=pack["protocol"], input_sha256=job["input_sha256"],
                         output_sha256=output_hash))
                    dest.rename(directory / key)
                accepted[key] = label
            report = {"accepted": sorted(accepted), "pending": sorted(failures), "failures": failures}
            atomic_json(self.root / "collection.json", report)
            return report

    def _training_data(self, *, history_only=False):
        if (self.root / "train").exists():
            history_only = self._report("train").get("history_only", False)
        if history_only:
            require(self.recipe.name == "periodic" and self.sampling_strategy == "trajectory_pool"
                    and not (self.root / "sample").exists() and self.inventory["development"],
                    "Direct fitting requires a periodic trajectory pool, development labels and no sampling")
            require(set(self._report("plan")["branches"]) == {b["id"] for b in self.inventory["branches"]},
                    "Review all historical branches for direct fitting")
            pick = {"frames": [], "pairs": []}
        else:
            pick = self._report("select")
            self._report("label-pack")
        reference_rows = self.inventory["replay"]
        old_frames = self._labeled(reference_rows, training_history=True)
        new_structures = self._structures(pick["frames"], "sample")
        require(old_frames.keys().isdisjoint(new_structures), "Duplicate training ID")
        options = self.config.get("training", {})
        pairs = list(pick["pairs"])
        original = len(old_frames)
        if history_only:
            windows = {geometry_id(geometry(self._data(path))) for branch in self.inventory["branches"]
                       for path in branch["windows"]}
            targets = {geometry_id(atoms) for atoms, _ in old_frames.values()}
            require(windows and windows == targets and len(targets) == len(old_frames)
                    and all(row.get("data_role") == "target" for row in reference_rows),
                    "Every direct-fit geometry needs exactly one compatible historical target label")
            pairs = self.inventory.get("replay_pairs") or self.recipe.segments(
                reference_rows, {key: atoms for key, (atoms, _) in old_frames.items()})
        elif options.get("strategy") == "target_only":
            required_anchors = {pair[side] for pair in pairs for side in ("anchor", "target")}
            old_frames = {key: row for key, row in old_frames.items() if key in required_anchors}
        else:
            pairs.extend(self.inventory.get("replay_pairs", []))
        structures = {key: atoms for key, (atoms, _) in old_frames.items()} | new_structures
        for pair in pairs:
            anchor, target = pair["anchor"], pair["target"]
            require(anchor != target and anchor in structures and target in structures,
                    "Training energy pair has missing or repeated endpoints")
            require(same_path(structures[anchor], structures[target]),
                    "Incompatible training energy pair")
        accepted = self._collected()
        require(accepted.keys() <= new_structures.keys(), "Unexpected CP2K label IDs")
        frames = dict(old_frames)
        for key, atoms in new_structures.items():
            if key in accepted:
                frames[key] = atoms, checked_label(accepted[key], atoms, require_stress=self.uses_stress)
        metadata = training.plan(self.backend, list(structures), pairs, options, gates=self.config["gates"])
        seeds = acquisition.ensemble_seeds(self.config, self.backend)
        if seeds:
            metadata.update(ensemble_seeds=seeds, total_updates=metadata["total_updates"] * len(seeds))
            if options.get("ensemble_bootstrap"):
                metadata["ensemble_bootstrap"] = True
        if self._multihead:
            replay_ids = {row["id"] for row in reference_rows if row.get("data_role", "replay") == "replay"}
            heads = training.assign_heads(self.config["model"]["head"], metadata["replay_head"],
                                          structures.keys() - replay_ids, replay_ids, pairs)
            for pair in pairs:
                if pair["anchor"] in replay_ids:
                    left = old_frames[pair["anchor"]][1]
                    right = old_frames[pair["target"]][1]
                    require(left["replay_source"] == right["replay_source"]
                            and left["energy_quantity"] == right["energy_quantity"],
                            "Replay energy pairs require the same reference method and quantity")
            metadata["head_assignment"] = heads
        pending = sorted(new_structures.keys() - accepted.keys())
        metadata.update(new_frames=len(new_structures), replay_frames=len(old_frames),
                        excluded_replay_frames=original-len(old_frames),
                        development_frames=len(self.inventory["development"]),
                        ready=not pending, pending_labels=pending)
        return metadata, frames, pairs, accepted

    def training_plan(self) -> dict[str, Any]:
        """Describe data, missing labels and matched update budget without loading a model."""
        with self._locked():
            return self._training_data()[0]

    def estimate_training(self, epochs: int, *, profiles: list[str] | tuple[str, ...]) -> dict[str, Any]:
        """Estimate an alternative training schedule without modifying the frozen run."""
        with self._locked():
            plan, _, pairs, _ = self._training_data()
            settings = dict(self.config.get("training", {}), epochs=epochs, profiles=profiles)
            backend = self.backend if self.is_real else "matris"
            estimate = training.plan(backend, range(plan["frames"]), pairs, settings,
                                     include_schedule=False, gates=self.config["gates"])
            if "ensemble_seeds" in plan:
                seeds = plan["ensemble_seeds"]
                estimate.update(ensemble_seeds=seeds, total_updates=estimate["total_updates"] * len(seeds))
            return dict(estimate, ready=plan["ready"], pending_labels=plan["pending_labels"],
                        estimate_only=True, source_mode=self.config["mode"])

    def train(self, *, execute: bool = False, history_only: bool = False) -> dict[str, Any]:
        """Fit candidates, score development gates, and publish the selected epoch."""
        def prepare(stage):
            plan, frames, pairs, accepted = self._training_data(history_only=history_only)
            if not plan["ready"]:
                raise StageOrderError(f"Pending CP2K labels: {plan['pending_labels']}")
            real = self.is_real
            if real and not execute:
                raise StageOrderError("Real training requires explicit execute=True")
            model = self.config["model"]
            starting = self._starting()
            baseline = self._report("diagnose")
            gates = self.config["gates"]
            rows = self.inventory["development"]
            output_dir = stage / "candidates"
            output_dir.mkdir()
            def fit_member(member_plan, member_frames, member_pairs, seed=None):
                scored, trainable = [], {}
                prefix = f"seed-{seed}-" if seed is not None else ""
                for profile in member_plan["profiles"]:
                    if real:
                        suffix = get_backend(self.backend).suffix
                        checkpoints = [output_dir / f"{prefix}{profile}-{epoch:03d}{suffix}"
                                       for epoch in range(1, member_plan["epochs"] + 1)]
                        trainable[profile] = training.fit_backend(self.backend, member_frames, member_pairs,
                                                                 starting, model, member_plan, profile, checkpoints)
                    else:
                        checkpoints = [output_dir / "synthetic-001.json"]
                        save(checkpoints[0], training.fit_replay(member_frames, member_pairs))
                    for epoch, checkpoint in enumerate(checkpoints, 1):
                        if real:
                            record_candidate(starting, checkpoint)
                        score = self._evaluation(rows, checkpoint if real else load(checkpoint))
                        regression = diagnostics.regressions(baseline, score, rows, gates)
                        candidate = {
                            "profile": profile, "epoch": epoch,
                            "candidate": checkpoint.relative_to(stage).as_posix(),
                            "sha256": digest(checkpoint), "admitted": score["passed"] and not regression,
                            "worst_normalized_error": training.worst_normalized_error(score, gates),
                            "development": score, "regressions": regression,
                        }
                        if seed is not None:
                            candidate["seed"] = seed
                        scored.append(candidate)
                return scored, trainable

            seeds = plan.get("ensemble_seeds", [])
            ensemble = {}
            if seeds:
                scored, trainable, members, schedules = [], {}, [], {}
                for seed in seeds:
                    options = dict(self.config.get("training", {}), seed=seed)
                    member_ids, member_frames, member_pairs = list(frames), frames, pairs
                    bootstrap = {}
                    if plan.get("ensemble_bootstrap"):
                        member_ids, indices, sample = acquisition.bootstrap_sample(
                            frames, len(pairs) if plan["pair_weight"] else 0, seed=seed)
                        member_pairs = [pairs[index] for index in indices]
                        used = set(member_ids) | {pair[edge] for pair in member_pairs
                                                  for edge in ("anchor", "target")}
                        member_frames = {key: frames[key] for key in sorted(used)}
                        bootstrap = {"bootstrap": sample, "bootstrap_sha256": acquisition.bootstrap_digest(sample)}
                    member_plan = dict(plan, **training.plan(self.backend, member_ids, member_pairs, options,
                                                             gates=gates))
                    candidates, history = fit_member(member_plan, member_frames, member_pairs, seed)
                    winner = training.select_candidate(candidates)
                    scored.extend(candidates)
                    trainable[str(seed)] = history
                    schedules[str(seed)] = member_plan["schedule"]
                    members.append({key: winner[key] for key in ("seed", "profile", "epoch", "candidate", "sha256")}
                                   | bootstrap)
                ensemble["ensemble"] = {"members": members, "schedules": schedules}
            else:
                scored, trainable = fit_member(plan, frames, pairs)
            selected = training.select_candidate(scored)
            active = "candidate" + (get_backend(self.backend).suffix if real else ".json")
            copier = copy_checkpoint if real else shutil.copyfile
            copier(stage / selected["candidate"], stage / active)
            selected_training = trainable[str(selected["seed"])] if seeds else trainable
            selected_history = selected_training.get(selected["profile"], {}).get("epoch_history")
            if selected_history is not None:
                selected = dict(selected, epoch_history=selected_history)
                if plan["l2_strength"]:
                    selected.update(parameter_displacement_rms=selected_history[selected["epoch"] - 1][
                        "parameter_displacement_rms"],
                        warnings=sorted({warning for row in selected_history for warning in row["warnings"]}))
            return dict(selected, candidate=active, baseline=baseline, training_plan=plan,
                        starting_checkpoint_sha256=digest(starting) if real else None, candidates=scored,
                        trainable=trainable, schedule=plan["schedule"] if real else None,
                        label_receipts={key: digest(self.root / "labels" / key / "receipt.json")
                                        for key in accepted},
                        pairs=pairs, mode=self.config["mode"], backend=self.backend,
                        **({"history_only": True} if history_only else {}), **ensemble)
        return self._publish("train", ["diagnose", "plan"] if history_only else ["label-pack"], prepare)

    def validate(self, evaluation_root: str | Path | None = None, *, execute: bool = False) -> dict[str, Any]:
        """Score the admitted final checkpoint on independent evaluation labels."""
        if self._is_iteration_root:
            from .iteration import validate

            return validate(self, evaluation_root, execute=execute)
        if self.sampling_strategy == "iterative_md":
            raise StageOrderError("Validate from the iterative MD campaign root after its final interval")
        return self._validate_round(evaluation_root, execute=execute)

    def _validate_round(self, evaluation_root=None, *, execute=False, baseline_checkpoint=None):
        def prepare(_):
            fit = self._report("train")
            mode = self.config["mode"]
            if not fit["admitted"]:
                return {"passed": False, "state": "heldout_pending", "mode": mode}
            real = self.is_real
            if real and not (execute and evaluation_root):
                raise StageOrderError("Real validation requires explicit execute=True and evaluation_root")
            sealed = self.inventory.get("sealed_evaluation", False)
            if not evaluation_root and (sealed or (self.root / ".handoff.json").exists()):
                raise ConfigError("Sealed validation requires an external evaluation_root")
            candidate = self._verified_candidate(fit)
            root = Path(evaluation_root or self.state["replay_evaluation_root"])
            rows = self.inventory["evaluation"]
            hashes = {row["id"]: digest(child(root, row["label"])) for row in rows}
            if real or sealed:
                for row in rows:
                    if hashes[row["id"]] != row["label_sha256"]:
                        raise IntegrityError(f"Independent label digest differs from frozen plan: {row['label']}")
            baseline = self._evaluation(rows, baseline_checkpoint or self._starting(), root)
            score = self._evaluation(rows, candidate if real else load(candidate), root)
            for row in rows:
                _verify_digest(child(root, row["label"]), hashes[row["id"]],
                               "Evaluation references changed during scoring")
            regressions = diagnostics.regressions(baseline, score, rows, self.config["gates"])
            return {"passed": score["passed"] and not regressions, "regressions": regressions,
                    "evaluation_kind": "independent" if real else "synthetic_replay",
                    "baseline": baseline, "candidate": score, "label_hashes": hashes,
                    "checkpoint_sha256": fit["sha256"],
                    "baseline_checkpoint_sha256": digest(baseline_checkpoint or self._starting()) if real else None}
        return self._publish("validate", ["train"], prepare)

    def _verified_candidate(self, fit):
        try:
            for key, sha in fit["label_receipts"].items():
                receipt = child(self.root / "labels", key)
                _verify_digest(receipt / "receipt.json", sha, "Training labels changed")
                self._verify(receipt)
            checkpoint = child(self.root / "train", fit["candidate"])
            _verify_digest(checkpoint, fit["sha256"], "Candidate changed")
        except IntegrityError:
            raise
        except (KeyError, ValueError, TypeError) as error:
            raise IntegrityError(f"Invalid candidate record in {self.root / 'train' / 'report.json'}: {error}") from error
        return checkpoint

    def checkpoint_path(self, *, admitted_only: bool = True) -> Path:
        """Return the verified candidate of this round or final campaign round.

        Raise StageOrderError while training or campaign finalization is pending,
        GateNotPassedError for an ineligible candidate, or IntegrityError for
        unreadable or changed artifacts. Use admitted_only=False to inspect the
        active round's candidate regardless of development admission.
        """
        return self._candidate_checkout(admitted_only)[1]

    def _candidate_checkout(self, admitted_only: bool) -> tuple["Run", Path]:
        if self._is_iteration_root:
            from . import iteration

            with iteration._locked(self):
                current, index, total = iteration._current(self)
                with current._locked():
                    checkpoint = current._round_checkpoint(admitted_only)
                    if admitted_only and iteration._adaptive(current):
                        if not (current.root / "continuation").is_dir():
                            raise StageOrderError("Campaign selection is still pending. Advance the campaign "
                                                  "to evaluate exploration safety and select its final checkpoint.")
                        decision = current._report("continuation")
                        if decision["action"] == "continue":
                            raise StageOrderError("Campaign selection is still pending. Advance the next interval.")
                        if decision["stop_reason"] != "development_target_reached":
                            raise GateNotPassedError(f"Campaign stopped without an admitted final checkpoint: "
                                                     f"{decision['stop_reason']}.")
                    elif admitted_only and index < total:
                        raise StageOrderError(f"Campaign selection is still pending at round {index}/{total}. "
                                              "Advance the campaign through its final interval.")
                    return current, checkpoint
        with self._locked():
            return self, self._round_checkpoint(admitted_only)

    def _round_checkpoint(self, admitted_only: bool) -> Path:
        fit = self._report("train")
        checkpoint = self._verified_candidate(fit)
        if admitted_only and not fit["admitted"]:
            raise GateNotPassedError(f"The candidate in {self.root} did not pass development admission. "
                                     "Use admitted_only=False to inspect the candidate.")
        return checkpoint

    def calculator(self, *, device: str | None = None, admitted_only: bool = True) -> Calculator:
        """Load the verified candidate as an ASE calculator.

        By default the candidate must pass development admission. The device
        overrides model.device for real backends. Synthetic replay runs on CPU.
        """
        run, checkpoint = self._candidate_checkout(admitted_only)
        if not run.is_real:
            try:
                coefficient = load(checkpoint)["coefficient"]
                if type(coefficient) not in (int, float) or not np.isfinite(coefficient):
                    raise ValueError("coefficient must be a finite number")
            except (KeyError, OSError, TypeError, ValueError) as error:
                raise IntegrityError(f"Invalid replay checkpoint {checkpoint}: {error}") from error
            return _ReplayCalculator(coefficient)
        model = dict(run.config["model"])
        if device is not None:
            if not isinstance(device, str) or not device.strip():
                raise ConfigError("Choose a nonempty model device such as 'cpu' or 'cuda:0'.")
            model["device"] = device
        if run.uses_stress:
            model["task"] = "efs"
        return training.build_calculator(run.backend, checkpoint, model)

    def _plot_output(self, output):
        output = Path(output).resolve()
        require(not output.is_relative_to(self.root), "Write plots outside the frozen run directory")
        require(not output.exists(), f"Plot output already exists: {output}")
        return output

    def plot_pca(self, output: str | Path, *, layer: str | None = None) -> dict[str, Any]:
        """Export PCA selection plots and their source data."""
        output = self._plot_output(output)
        with self._locked():
            selection = self._report("select")
            require("projection" in selection, "This selection predates PCA exports; select in a new run")
            source_mode = self._report("sample").get("source")
            source = ("replay_windows" if not self.is_real else
                      "sampled_windows" if source_mode in (None, "plumed") else source_mode)
            return plots.pca(selection["projection"], output, source=source, recipe=self.recipe.name,
                             layer=layer,
                             provenance={"selection_sha256": digest(self.root / "select" / "report.json")})

    def plot_forces(self, dataset: str, output: str | Path, *, execute: bool = False,
                    evaluation_root: str | Path | None = None) -> dict[str, Any]:
        """Export matched force comparisons against the requested label split."""
        output = self._plot_output(output)
        require(dataset in ("training", "development", "independent"), "Unknown force-plot dataset")
        with self._locked():
            fit = self._report("train")
            real = self.is_real
            root = None
            independent_hashes = None
            baseline = self._starting()
            if dataset == "independent":
                require((self.root / "validate").is_dir() and fit["admitted"],
                        "Complete independent validation before plotting independent labels")
                validation = self._report("validate")
                require(validation.get("checkpoint_sha256") == fit["sha256"],
                        "Independent scoring has not been completed for this checkpoint")
                require(not real or evaluation_root, "Real independent plots require --evaluation-root")
                if not evaluation_root and (self.inventory.get("sealed_evaluation")
                                            or (self.root / ".handoff.json").exists()):
                    raise ConfigError("Sealed independent plots require --evaluation-root")
                root = Path(evaluation_root or self.state["replay_evaluation_root"])
                independent_hashes = validation["label_hashes"]
                if self.sampling_strategy == "iterative_md":
                    if "iteration_parent" in self.config:
                        baseline = type(self)(self.root.parent.parent)._starting()
                    require(digest(baseline) == validation["baseline_checkpoint_sha256"],
                            "Initial campaign checkpoint differs from independent validation")

            require(not real or execute, "Real force prediction requires explicit --execute")
            checkpoint = self._verified_candidate(fit)
            assignment = {}
            if dataset == "training":
                plan, frames, _, _ = self._training_data()
                assignment = plan.get("head_assignment", {}).get("frames", {})
            else:
                rows = self.inventory["evaluation" if dataset == "independent" else dataset]
                if independent_hashes is not None:
                    require({r["id"]: digest(child(root, r["label"])) for r in rows} == independent_hashes,
                            "Independent label digest differs from completed validation")
                frames = self._labeled(rows, root)
                if independent_hashes is not None:
                    require({r["id"]: digest(child(root, r["label"])) for r in rows} == independent_hashes,
                            "Independent labels changed while loading the plot data")
            require(frames, f"No labeled frames in {dataset}")

            model = self.config["model"]
            mode = self.backend
            models = {model.get("head"): model}
            models.update({head: dict(model, head=head) for head in set(assignment.values())})
            after = checkpoint if real else load(checkpoint)
            predictors = {head: [training.predictor(mode, settings, path) for path in (baseline, after)]
                          for head, settings in models.items()}
            values = []
            for key, (atoms, label) in frames.items():
                head = assignment.get(key, model.get("head"))
                predicted = [np.asarray(predict(atoms)[1]) for predict in predictors[head]]
                values.extend(plots.force_components(key, atoms, label, *predicted))
            provenance = {"inputs_receipt_sha256": digest(self.root / "inputs" / "receipt.json"),
                          "training_report_sha256": digest(self.root / "train" / "report.json"),
                          "checkpoint_sha256": fit["sha256"], "reference_labels": independent_hashes,
                          "passed_development": fit["admitted"]}
            source = f"{self.oracle.NAME}_{mode}" if real else "synthetic_replay"
            if assignment:
                provenance["model_heads_by_frame"] = assignment
                source = "multihead_mace"
            return plots.forces(values, output, dataset=dataset, provenance=provenance, source=source)

    @property
    def _is_iteration_root(self):
        return self.sampling_strategy == "iterative_md" and "iteration_parent" not in self.config

    def execute_stage(self, stage: str, *, execute: bool = False, reviewed_plan: str | Path | None = None,
                      results: str | Path | None = None, evaluation_root: str | Path | None = None) -> dict[str, Any]:
        """Execute one prepare, sample_select, dft_label, finetune or validate_export handoff."""
        from .stages import execute_stage

        return execute_stage(self, stage, execute=execute, reviewed_plan=reviewed_plan,
                             results=results, evaluation_root=evaluation_root)

    def advance(self, *, execute: bool = False, reviewed_plan: str | Path | None = None,
                results: str | Path | None = None) -> dict[str, Any]:
        """Advance through available stages and stop at human handoffs."""
        if self._is_iteration_root:
            from .iteration import advance

            return advance(self, execute=execute, reviewed_plan=reviewed_plan, results=results)
        return self._advance_round(execute=execute, reviewed_plan=reviewed_plan, results=results)

    def _advance_round(self, *, execute=False, reviewed_plan=None, results=None):
        if (self.root / "validate").exists():
            with self._locked():
                report = self._report("validate")
                return {"next": "complete", "validation_passed": report["passed"],
                        "report": str(self.root / "validate" / "report.json")}
        if (self.root / "train").is_dir() and self._report("train").get("history_only"):
            fit = self._report("train")
            return {"next": "review_validation" if fit["admitted"] else "no_admitted_candidate",
                    "report": str(self.root / "train" / "report.json"), "backend": self.backend}
        if not (self.root / "diagnose").exists() and self.is_real and not execute and self.inventory["development"]:
            return {"next": "enable_execution", "stage": "diagnose"}
        self.diagnose(execute=execute)
        self.propose()
        if reviewed_plan is not None:
            self.freeze(reviewed_plan)
        elif not (self.root / "plan").exists():
            return {"next": "review_plan", "proposal": str(self.root / "propose" / "report.json")}
        if not (self.root / "sample").exists() and not self.uses_stored_windows and not execute:
            return {"next": "enable_execution", "stage": "sample"}
        self.sample(execute=execute)
        if (not (self.root / "select").exists() and not execute
                and self.config.get("selection", {}).get("members")):
            return {"next": "enable_execution", "stage": "select"}
        self.select(execute=execute)
        self.prepare_labels()
        if results is not None:
            self.collect(results)
        plan = self.training_plan()
        if not plan["ready"] and not self.is_real and results is None:
            replay = self.root / "replay-results"
            if not replay.exists():
                self.replay_labels(self.root / "label-pack", replay)
            self.collect(replay)
            plan = self.training_plan()
        if not plan["ready"]:
            return {"next": "run_reference_jobs", "job_package": str(self.root / "label-pack"),
                    "missing_labels": plan["pending_labels"]}
        if not (self.root / "train").exists() and self.is_real and not execute:
            return {"next": "enable_execution", "stage": "train", "total_updates": plan["total_updates"]}
        fit = self.train(execute=execute)
        return {"next": "review_validation" if fit["admitted"] else "no_admitted_candidate",
                "report": str(self.root / "train" / "report.json"), "backend": self.backend}

    def summary(self) -> dict[str, Any]:
        """Summarize stages, gate metrics, warnings, and the next workflow handoff."""
        from .summary import summarize

        return summarize(self)

    def status(self) -> dict[str, Any]:
        """Return the detailed stage and label status used by existing scripts."""
        if self._is_iteration_root:
            from .iteration import status

            return status(self)
        return self._round_status()

    def _round_status(self):
        with self._locked():
            return {"mode": self.config["mode"], "backend": self.backend, "recipe": self.recipe.name, "stages": {
                name: bool(self._report(name)) if (self.root / name).exists() else False for name in STAGES},
                    "labels": load(self.root / "collection.json") if (self.root / "collection.json").exists() else None}
