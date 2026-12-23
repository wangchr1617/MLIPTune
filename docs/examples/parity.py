"""Archived Si64 MACE vs LAMMPS ML-IAP/Kokkos, float64. No model inference."""
import matplotlib.pyplot as plt
import numpy as np

# --8<-- [start:compute]
# Rows: ideal diamond at 5.43 Å, then a perturbed crystal.
# Columns: |ΔE|/N (eV/atom), max atom ||ΔF|| (eV/Å), max |Δσ| (eV/Å³).
errors = np.array([[3.553e-15, 1.0275e-14, 8.736e-10],
                   [8.882e-16, 1.9725e-14, 9.788e-10]])
limits = np.array([1e-5, 1e-4, 1e-4])
ratio = errors / limits
assert np.all((ratio >= 0) & (ratio < 1))
print("Largest error / tolerance:", ratio.max())
# --8<-- [end:compute]

fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
y = np.arange(3)
for values, offset, color, label in zip(ratio, [0.11, -0.11], ["#47469b", "#00786c"],
                                         ["Ideal Si64", "Perturbed Si64"]):
    ax.scatter(values, y + offset, s=48, color=color, label=label)
ax.axvline(1, color="#ba4219", ls="--", label="Acceptance limit")
ax.set(xscale="log", xlim=(1e-11, 3), ylim=(-0.9, 2.5), yticks=y,
       yticklabels=["Energy per atom", "Max force norm", "Max stress component"],
       xlabel="Absolute discrepancy / tolerance (dimensionless)",
       title="Archived Si64 comparison  ·  native MACE and ML-IAP")
ax.grid(axis="x", color="#dce4ea")
ax.set_axisbelow(True)
ax.spines[["right", "top"]].set_visible(False)
ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=8.5)
fig.savefig("parity.png", dpi=200)
