# Python API

Import from `mlip_tune` in Python 3.11 or later. Install the
[backend dependencies](workflow-guide.md#real-runs) for real model calculations.
The bundled replay examples use ASE and synthetic references.

| Public symbol | Purpose |
| --- | --- |
| `__version__` | Installed MLIPTune release version |
| `Run` | Initialize, resume, and inspect an auditable workflow |
| `make_example(directory, *, recipe=...)` | Create a runnable offline example and return its project TOML path |
| `prepare_project(output, trajectories, **options)` | Import periodic EXTXYZ files and references and return artifact paths |
| `check_config(config)` | Return a static preflight report with `passed` and `issues` |
| `doctor(config)` | Report runtime dependencies, backend availability, and the reference launcher |
| `write_scheduler_script(bundle, scheduler, output, **options)` | Write a PBS, Torque, or Slurm script for a frozen reference package |
| `available_backends()` | Map backend names to capability records, including `.profiles` and `.supports_stress` |
| `available_oracles()` | Return the supported reference-oracle names |
| `available_recipes()` | Return the supported scientific recipe names |

## Import and train

Start in a clean working directory. The steps below use periodic synthetic
replay and a guided handoff for plan review.

```python
from mlip_tune import Run, check_config, make_example

config = make_example("demo", recipe="periodic")
preflight = check_config(config)
if not preflight["passed"]:
    raise ValueError(preflight["issues"])

run = Run.initialize(config, "run")
proposal = run.advance()
reviewed = run.advance(reviewed_plan=proposal["proposal"])
assert reviewed["next"] == "review_validation"
assert run.validate()["passed"]

summary = run.summary()
print(summary["stages"])
print(summary["development"]["metrics"])
```

For your own structures, pass separate training, development, and independent
EXTXYZ files. `trajectories`, `development`, and `evaluation` each accept
a sequence of filenames. Provide open reference labels and follow the
[sealed-evaluation instructions](prepare.md#register-independent-labels-outside-the-project)
for independent references.

```python
from mlip_tune import prepare_project

project = prepare_project(
    "silicon-project",
    ["training.extxyz"],
    development=["development.extxyz"],
    evaluation=["independent.extxyz"],
    labels="references",
    valence={"Si": 4},
    sealed_evaluation=True,
)
print(project["config"])
```

With real weights, pass `execute=True` to operations that run the model. Freeze
the plan and collect accepted references before training. Use
`run.validate(evaluation_root="independent-references", execute=True)` when
the admitted real candidate is ready for independent evaluation. Sealed
replay also requires an external `evaluation_root`.

## Consume a trained checkpoint in ASE

`run.checkpoint_path()` verifies the published checkpoint against the
training receipt and returns its `Path`. `run.calculator()` returns a
standard ASE `Calculator`. Both default to `admitted_only=True`. An explicit
`admitted_only=False` allows diagnostic access to a rejected checkpoint and
still checks integrity. For real models, the calculator defaults to the
device frozen in the project's model settings. Override it with
`run.calculator(device="cpu")` or an available CUDA device.

Attach the calculator to an ASE structure in its supported chemical domain.
The following continues the periodic example with a published sampled frame.

```python
from ase.io import read

checkpoint = run.checkpoint_path()
sample = run.sample()["frames"][0]
atoms = read(run.root / "sample" / sample["geometry"])
atoms.calc = run.calculator()
print(checkpoint, atoms.get_potential_energy(), atoms.get_forces().shape)
```

Replay supplies a synthetic potential for offline interface tests. A real
calculator loads the selected weights for subsequent ASE force, relaxation,
or molecular dynamics calls. The short replay is a software test.

## Status and errors

`run.summary()` uses checked stage receipts, reporting completed stages,
the active campaign round, development and independent metrics when available,
warnings, and the next workflow action. The lower-level `run.status()`
retains the detailed status format used by existing callers.

| Exception | When to catch it |
| --- | --- |
| `MLIPTuneError` | Base class for MLIPTune workflow errors |
| `ConfigError` | Malformed configuration or invalid project inputs |
| `StageOrderError` | Missing a prerequisite workflow stage |
| `IntegrityError` | A frozen receipt, artifact, or digest fails verification |
| `GateNotPassedError` | A checkpoint exists and failed admission, or a campaign has no admitted final candidate |

All of these classes inherit from `ValueError`. `check_config()` returns
structured issues for project errors so callers can show them together.
