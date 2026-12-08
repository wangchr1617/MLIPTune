"""Export figures and the exact plotted values from workflow records."""
import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .manifest import require, save

BLUE = "#28618d"
ORANGE = "#ba5823"
GRAY = "#c4ccd3"
SOURCE_LABELS = {
    "archived_cp2k_matris": "Archived CP2K and MatRIS data",
    "archived_windows": "Coverage preview on already labeled windows",
    "cp2k_matris": "CP2K and MatRIS",
    "cp2k_mace": "CP2K and MACE",
    "multihead_mace": "MACE predictions for each training head",
    "phonon": "Phonon-displaced structures",
    "parallel_md": "Parallel MD trajectories",
    "iterative_md": "Fixed-interval MD",
    "trajectory_pool": "Stored trajectory pool",
    "replay_windows": "Replay windows",
    "sampled_windows": "Sampled windows",
    "synthetic_replay": "Synthetic replay",
}


@contextmanager
def _output(folder):
    output = Path(folder).resolve()
    require(not output.exists(), f"Plot output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "plots"
        stage.mkdir()
        yield stage
        stage.rename(output)


def _csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(figure, stage, stem):
    figure.savefig(stage / f"{stem}.png", dpi=300)
    figure.savefig(stage / f"{stem}.pdf")
    figure.clear()


def _figure(*args, **kwargs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(*args, layout="constrained", **kwargs)
    FigureCanvasAgg(figure)
    return figure


def pca(projection, output, *, source, recipe, layer=None, provenance=None, selected_label="New label"):
    from matplotlib.ticker import MaxNLocator

    names = [layer] if layer is not None else sorted(projection)
    require(names and all(name in projection for name in names),
            f"Unknown PCA layer. Available layers: {', '.join(sorted(projection))}")
    styles = {
        "candidate": ("o", GRAY, "Candidate", 16),
        "below_threshold": ("x", GRAY, "Below committee threshold", 24),
        "below_rank": ("x", GRAY, "Outside committee rank", 24),
        "duplicate": ("x", "#7d8993", "Duplicate", 24),
        "reused": ("s", ORANGE, "Reused label", 48),
        "selected": ("D", BLUE, selected_label, 48),
    }
    columns = min(3, len(names))
    rows = (len(names) + columns - 1) // columns
    figure = _figure(figsize=(4.1 * columns, 3.5 * rows))
    axes = list(figure.subplots(rows, columns, squeeze=False).flat)
    data, handles = [], {}
    for ax, name in zip(axes[:len(names)], names, strict=True):
        payload = projection[name]
        points = payload["points"]
        for status, (marker, color, label, size) in styles.items():
            members = [row for row in points if row["status"] == status]
            if members:
                handles[label] = ax.scatter([r["pc1"] for r in members], [r["pc2"] for r in members],
                                            marker=marker, color=color, s=size, label=label)
        pc1, pc2 = payload["variance_2d"]
        ax.set(xlabel=f"PC1 ({pc1:.0%})", ylabel=f"PC2 ({pc2:.0%})", title=name)
        ax.set_aspect("equal", adjustable="datalim")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(alpha=.2)
        data.extend({"layer": name, "id": row["id"], "pc1": row["pc1"], "pc2": row["pc2"],
                     "status": row["status"], "force_std_eV_A": row.get("force_std_eV_A")}
                    for row in points)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    figure.suptitle(f"PCA + FPS · {recipe}\n{SOURCE_LABELS[source]}",
                   fontsize=10)
    # One legend for all layers, keeping layer limits independent.
    if handles:
        axes[0].legend(handles=list(handles.values()), loc="best", fontsize=8)
    report = {"source": source, "recipe": recipe, "layers": names, "points": len(data),
              "provenance": provenance or {}}
    with _output(output) as stage:
        _csv(stage / "pca-fps.csv", data)
        _save_figure(figure, stage, "pca-fps")
        save(stage / "report.json", report)
    return dict(report, output=str(Path(output).resolve()))


def force_components(key, atoms, label, before, after):
    reference = np.asarray(label["forces"])
    require(np.shape(before) == np.shape(after) == reference.shape,
            f"Force array shape differs for {key}")
    return [
        dict(id=key, atom_id=atom_id, element=atoms[index].symbol, component=component,
             reference=reference[index, axis], before=before[index, axis], after=after[index, axis])
        for index, atom_id in enumerate(label["atom_ids"])
        for axis, component in enumerate("xyz")
    ]


def forces(data, output, *, source, dataset, provenance):
    require(data, "No force components to plot")
    values = np.array([[row[k] for row in data] for k in ("reference", "before", "after")])
    require(np.isfinite(values).all(), "Nonfinite force components")
    reference, before, after = values
    limit = max(float(np.abs(values).max()) * 1.05, .01)
    figure = _figure(figsize=(8.5, 4.4))
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    assignment = provenance.get("model_heads_by_frame", {})
    head_indices = {}
    if assignment:
        data = [dict(row, head=assignment[row["id"]]) for row in data]
        labels = np.array([row["head"] for row in data])
        head_indices = {head: labels == head for head in sorted(set(labels))}
    mae = {}
    head_mae = {head: {} for head in head_indices}
    for ax, predicted, model, color in zip(axes, (before, after), ("Before", "After"), (BLUE, ORANGE), strict=True):
        error = float(np.abs(predicted - reference).mean())
        mae[model.lower()] = error
        ax.plot([-limit, limit], [-limit, limit], color="#6f7780", ls="--", lw=1)
        if head_indices:
            for (head, indices), marker, dye in zip(head_indices.items(), ("s", "o"), (BLUE, ORANGE), strict=True):
                ax.scatter(reference[indices], predicted[indices], color=dye, marker=marker,
                           s=18, alpha=.7, rasterized=True, label=head)
                head_mae[head][model.lower()] = float(np.abs(predicted[indices] - reference[indices]).mean())
        else:
            ax.scatter(reference, predicted, color=color, s=7, alpha=.38, rasterized=True)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Reference force component (eV/Å)",
               title=f"{model} fine-tuning · MAE {error:.3f} eV/Å", aspect="equal")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Predicted force component (eV/Å)")
    if head_indices:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), fontsize=8)
    figure.suptitle(f"Force comparison · {dataset}\n{SOURCE_LABELS[source]}")
    report = {"source": source, "dataset": dataset, "components": len(data),
              "frames": len({row["id"] for row in data}), "component_mae_eV_A": mae,
              "provenance": provenance}
    if head_indices:
        report["component_mae_by_head_eV_A"] = head_mae
    with _output(output) as stage:
        _csv(stage / "force-components.csv", data)
        _save_figure(figure, stage, "force-parity")
        save(stage / "report.json", report)
    return dict(report, output=str(Path(output).resolve()))


def _diagnostic(figure, rows, output, kind, provenance):
    stem = kind.replace("_", "-")
    report = {"kind": kind, "rows": len(rows), "provenance": provenance}
    with _output(output) as stage:
        _csv(stage / f"{stem}.csv", rows)
        _save_figure(figure, stage, stem)
        save(stage / "report.json", report)
    return dict(report, output=str(output))


def phonon_diagnostic(rows, output, provenance):
    from matplotlib.ticker import MaxNLocator

    figure = _figure(figsize=(7.4, 6))
    top, bottom = figure.subplots(2, 1, sharex=True)
    modes = [row["mode"] for row in rows]
    ref = np.array([row["cp2k_cm-1"] for row in rows])
    top.scatter(modes, ref, marker="D", color="#4d5660", label="CP2K")
    for key, marker, color, offset in (("before", "o", BLUE, -.13), ("after", "s", ORANGE, .13)):
        values = np.array([row[f"{key}_cm-1"] for row in rows])
        # Separate series within each discrete mode so near-identical values remain visible.
        x = np.asarray(modes) + offset
        top.scatter(x, values, marker=marker, edgecolors=color, facecolors="white", label=key.capitalize())
        bottom.scatter(x, values - ref, marker=marker, edgecolors=color, facecolors="white")
    top.legend(loc="best", ncols=3, fontsize=8)
    bottom.axhline(0, color="#6f7780", ls="--", lw=1)
    top.set(ylabel="Frequency (cm⁻¹)")
    bottom.set(xlabel="CP2K Γ-mode index", ylabel="Model − CP2K (cm⁻¹)")
    bottom.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True, min_n_ticks=2))
    figure.suptitle(f"Γ-point phonon frequencies · {provenance['branch']}")
    for axis in (top, bottom):
        axis.grid(alpha=.2)
    return _diagnostic(figure, rows, output, "phonon", provenance)


def parallel_md_diagnostic(rows, output, provenance):
    has_pair = provenance["atom_ids"] is not None
    figure = _figure(figsize=(7.3, 6 if has_pair else 4))
    axes = figure.subplots(2 if has_pair else 1, 1, sharex=True, squeeze=False).ravel()
    groups = sorted({row["trajectory"] for row in rows})
    for name in groups:
        trajectory = [r for r in rows if r["trajectory"] == name]
        time = [r["time_fs"] for r in trajectory]
        displacement = [r["rms_displacement_A"] for r in trajectory]
        line, = axes[0].plot(time, displacement, "o-", ms=3.5, label=name)
        picked = [r for r in trajectory if r["status"] in ("selected", "reused")]
        if picked:
            axes[0].scatter([r["time_fs"] for r in picked], [r["rms_displacement_A"] for r in picked],
                            marker="D", s=32, color=line.get_color())
        if has_pair:
            axes[1].plot(time, [r["pair_distance_A"] for r in trajectory],
                         "o-", ms=3.5, color=line.get_color())
    axes[0].legend(fontsize=8, loc="best", ncols=2 if len(groups) > 1 else 1)
    axes[0].set(ylabel="RMS displacement (Å)", ylim=(0, None))
    axes[-1].set_xlabel("MD time (fs)")
    if has_pair:
        atom_a, atom_b = provenance["atom_ids"]
        axes[1].set_ylabel(f"Distance {atom_a}–{atom_b} (Å)")
    for axis in axes:
        axis.grid(alpha=.2)
    figure.suptitle("Parallel MD trajectories" + (" · diamonds mark reference selections"
                    if any(r["status"] in ("selected", "reused") for r in rows) else ""))
    return _diagnostic(figure, rows, output, "parallel_md", provenance)


def iterative_md_diagnostic(rows, output, provenance):
    from matplotlib.ticker import MaxNLocator

    metrics = [("force_mae_eV_A", "Force vector MAE (eV/Å)")]
    if any(row["pair_mae_eV"] is not None for row in rows):
        metrics.append(("pair_mae_eV", "Energy-difference MAE (eV)"))
    figure = _figure(figsize=(7.2, 5.8 if len(metrics) > 1 else 4))
    axes = figure.subplots(len(metrics), 1, sharex=True, squeeze=False).ravel()
    for axis, (key, label) in zip(axes, metrics, strict=True):
        x = [row["round"] for row in rows]
        y = [row[key] for row in rows]
        axis.plot(x, y, "o-", color=BLUE)
        failures = [row for row in rows if row["admitted"] is False and row[key] is not None]
        if failures:
            axis.scatter([r["round"] for r in failures], [r[key] for r in failures], color=ORANGE,
                         marker="x", s=55, label="Failed development gate", zorder=3)
            axis.legend(fontsize=8)
        axis.set_ylabel(label)
        axis.ticklabel_format(axis="y", useOffset=False)
        axis.margins(y=.2)
        axis.grid(alpha=.2)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_xlabel("Fine-tuning round (0 = starting model)")
    figure.suptitle("Iterative MD · development error by round")
    return _diagnostic(figure, rows, output, "iterative_md", provenance)


def multihead_diagnostic(rows, output, provenance):
    heads = sorted({(r["role"], r["head"]) for r in rows}, reverse=True)
    metrics = [("force_component_mae_eV_A", "Force component MAE (eV/Å)")]
    if any(row["pair_mae_eV"] is not None for row in rows):
        metrics.append(("pair_mae_eV", "Energy-difference MAE (eV)"))
    figure = _figure(figsize=(7.3 if len(metrics) > 1 else 4.5, 4.5))
    axes = figure.subplots(1, len(metrics), squeeze=False).ravel()
    for axis, (key, label) in zip(axes, metrics, strict=True):
        for phase, offset, color in (("before", -.18, BLUE), ("after", .18, ORANGE)):
            values = {r["head"]: r[key] for r in rows if r["phase"] == phase}
            positions = [i + offset for i, (_, head) in enumerate(heads) if values[head] is not None]
            heights = [values[head] for _, head in heads if values[head] is not None]
            bars = axis.bar(positions, heights, width=.32, color=color, label=phase.capitalize())
            axis.bar_label(bars, fmt="%.3g", padding=2, fontsize=8)
        axis.set_xticks(range(len(heads)), [f"{role.capitalize()}\n{head}" for role, head in heads], fontsize=8)
        axis.set_ylabel(label)
        axis.margins(y=.2)
        axis.grid(axis="y", alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=8,
                  title="Multihead replay · training error", title_fontsize=10)
    return _diagnostic(figure, rows, output, "multihead", provenance)
