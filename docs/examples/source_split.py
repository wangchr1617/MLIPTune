# --8<-- [start:imports]
import matplotlib.pyplot as plt
import mlip_tune as mt
# --8<-- [end:imports]


# --8<-- [start:compute]
sizes = [8, 6, 7, 4, 6, 5, 8, 5, 4, 7]
records = [
    dict(id=f"t{i}-{j}", trajectory_id=i, initial_structure_id=max(i, 1))
    for i, size in enumerate(sizes)
    for j in range(size)
]
# Recorded for these ten trajectories with seed 7.
saved = {"train": [0, 1, 2, 5, 6, 9], "development": [4, 8], "evaluation": [3, 7]}
saved_parts = {
    name: sorted(r["id"] for r in records if r["trajectory_id"] in ids)
    for name, ids in saved.items()
}
if hasattr(mt, "grouped_split"):
    parts = mt.grouped_split(records, seed=7)
    assert parts == saved_parts
    print("Verified with grouped_split")
else:
    parts = saved_parts
    print("Plotting saved assignments")
owner = {key: name for name, keys in parts.items() for key in keys}
assert len(owner) == sum(map(len, parts.values())) == len(records)
for field in ("trajectory_id", "initial_structure_id"):
    groups = {}
    for row in records:
        group = row[field]
        name = owner[row["id"]]
        assert groups.setdefault(group, name) == name
print({name: len(keys) for name, keys in parts.items()})
# --8<-- [end:compute]

# --8<-- [start:plot]
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for name, color in zip(("train", "development", "evaluation"),
                       ("#47469b", "#00786c", "#b94814")):
    heights = [size if owner[f"t{i}-0"] == name else 0
               for i, size in enumerate(sizes)]
    ax.bar(range(len(sizes)), heights, label=name, color=color)
ax.set(xticks=range(len(sizes)), xlabel="Trajectory ID", ylabel="Frames",
       ylim=(0, 11))
ax.spines[["right", "top"]].set_visible(False)
ax.legend(ncol=3, frameon=False, loc="upper center")
fig.savefig("source_split.png", dpi=200)
# --8<-- [end:plot]
