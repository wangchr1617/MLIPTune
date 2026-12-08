"""Write offline array scripts for frozen reference label packs."""

import os
from pathlib import Path
import re
from shlex import quote
from string import Template

from .manifest import load, require, token
from .oracles import get_oracle


SCRIPT = Template("""#!/bin/sh
$directives
set -eu

submit_dir=$submit_dir
case_index=$array_index
case "$$case_index" in
    ''|0*|*[!0-9]*)
        echo 'A positive scheduler array index is required.' >&2
        exit 2
        ;;
esac
if ! [ "$$case_index" -le $count ] 2>/dev/null; then
    echo "Array index $$case_index is outside the label pack." >&2
    exit 2
fi

bundle=$bundle_default
bundle=$${MLIPTUNE_LABEL_PACK:-$$bundle}
results=$results_default
results=$${MLIPTUNE_RESULTS:-$$results}
${program}=$executable
${program}=$${${override}:-$$${program}}
case "$$bundle" in /*) ;; *) bundle="$$submit_dir/$$bundle";; esac
case "$$results" in /*) ;; *) results="$$submit_dir/$$results";; esac
test -f "$$bundle/case-list.txt" || {
    echo "Missing case-list.txt in $$bundle" >&2
    exit 2
}
case_id=$$(sed -n "$${case_index}p" "$$bundle/case-list.txt")
test -n "$$case_id" || {
    echo "Array index $$case_index is outside the label pack." >&2
    exit 2
}
export OMP_NUM_THREADS=$cpus
exec sh "$$bundle/run_case.sh" "$$case_id" "$$results" "$$${program}"
""")


def write_script(bundle, scheduler, output, *, job_name="mliptune-labels",
                 walltime="01:00:00", cpus=1, executable=None, results="labels"):
    """Render an array script that delegates each frozen case to run_case.sh."""
    require(scheduler in {"pbs", "torque", "slurm"}, "Choose the pbs, torque, or slurm scheduler")
    require(isinstance(job_name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", job_name)
            and (scheduler == "slurm" or len(job_name) <= 15), "Invalid scheduler job name")
    require(isinstance(walltime, str) and re.fullmatch(r"\d{1,4}:[0-5]\d:[0-5]\d", walltime)
            and any(int(field) for field in walltime.split(":")), "Invalid scheduler walltime (H:MM:SS)")
    require(type(cpus) is int and cpus > 0, "CPUs must be a positive integer")
    results = str(results)
    require(results and "\0" not in results, "Provide a results directory")

    bundle = Path(bundle).resolve()
    output = Path(output).absolute()
    require(not output.resolve().is_relative_to(bundle), "Write the script outside the frozen label pack")
    require(not (output.parent / results).resolve().is_relative_to(bundle),
            "Write results outside the frozen label pack")

    from .run import Run

    Run._verify(bundle)
    report = load(bundle / "report.json")
    oracle = get_oracle(report)
    require(report.get("mode") == "real", f"Scheduler scripts require a real {oracle.NAME.upper()} label pack")
    executable = oracle.DEFAULT_EXECUTABLE if executable is None else str(executable)
    require(executable and "\0" not in executable, "Provide a reference executable")
    jobs = [token(row["id"]) for row in report["jobs"]]
    require(jobs and len(set(jobs)) == len(jobs)
            and (bundle / "case-list.txt").read_text().splitlines() == jobs,
            "Label pack case list does not match its report")
    oracle.check_pack(bundle, jobs)

    if scheduler == "pbs":
        directives = [f"#PBS -N {job_name}", f"#PBS -l walltime={walltime}",
                      f"#PBS -l select=1:ncpus={cpus}"]
        array_directive = "#PBS -J"
        submit_dir = '"${PBS_O_WORKDIR:-$PWD}"'
        array_index = '${PBS_ARRAY_INDEX:-}'
    elif scheduler == "torque":
        directives = [f"#PBS -N {job_name}", f"#PBS -l walltime={walltime}",
                      f"#PBS -l nodes=1:ppn={cpus}"]
        array_directive = "#PBS -t"
        submit_dir = '"${PBS_O_WORKDIR:-$PWD}"'
        array_index = '${PBS_ARRAYID:-}'
    else:
        directives = [f"#SBATCH --job-name={job_name}", f"#SBATCH --time={walltime}",
                      "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpus}"]
        array_directive = "#SBATCH --array"
        submit_dir = '"${SLURM_SUBMIT_DIR:-$PWD}"'
        array_index = '${SLURM_ARRAY_TASK_ID:-}'
    if len(jobs) > 1:
        separator = "=" if scheduler == "slurm" else " "
        directives.append(f"{array_directive}{separator}1-{len(jobs)}")
    else:
        array_index = "1"
    script = SCRIPT.substitute(
        directives="\n".join(directives),
        submit_dir=submit_dir,
        array_index=array_index,
        count=len(jobs),
        bundle_default=quote(os.path.relpath(bundle, output.parent.resolve())),
        results_default=quote(results),
        executable=quote(executable),
        program=oracle.NAME,
        override=oracle.EXECUTABLE_ENV,
        cpus=cpus,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x") as handle:
            handle.write(script)
    except FileExistsError as exc:
        raise ValueError(f"Scheduler script already exists: {output}") from exc
    return output
