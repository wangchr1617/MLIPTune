"""Isolated Si dimers. Endpoints from archived float64 calculations.
Reference energies adapted from Nordlund, Hobler & Lehtola, v4, energies.14.14
https://zenodo.org/records/22092149 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
Changes: three distances selected, energy differences converted to mean forces.
"""
import matplotlib.pyplot as plt
import numpy as np

# --8<-- [start:compute]
# Compression goes from left to right. Positive radial forces repel.
r = np.array([1.2, 1.0])  # Å
base = np.array([59.651315, 20.100416])  # eV/Å
tuned = np.array([59.648942, 20.096373])
zbl = np.array([85.01, 189.80])  # archived universal ZBL, no switch
drop = 100 * (1 - tuned[1] / tuned[0])
assert round(drop, 2) == 66.31
# Interval averages from energy changes, distinct from point forces.
dmol = np.array([20.6432, 32.0722, 48.3469])  # eV at 1.2, 1.1, 1.0 Å
means = np.array([8.131454, dmol[-1] - dmol[0]]) / (r[0] - r[1])
np.testing.assert_allclose(means, [40.66, 138.52], atol=0.005)
print(f"Drop: {drop:.2f}%, mean forces (eV/Å):", means)
# --8<-- [end:compute]

ink, teal, red = "#1b3657", "#00776d", "#ba4219"
fig, (ax, side) = plt.subplots(1, 2, figsize=(8.5, 4.2),
                              width_ratios=[1.65, 1], layout="constrained")
fig.suptitle("Isolated Si₂   /   compression from 1.2 to 1.0 Å",
             fontsize=14, color=ink, fontweight="bold")
for panel in (ax, side):
    panel.set_axisbelow(True)
    panel.grid(axis="y", color="#dce4ea")
    panel.spines[["top", "right"]].set_visible(False)
    panel.set(ylim=(0, 212), yticks=[0, 50, 100, 150, 200])
ax.set_title("A   Radial force at each endpoint", loc="left", color=ink)
ax.plot(r, zbl, "--s", lw=1.6, color=teal, label="Universal ZBL")
ax.plot(r, base, "o", ms=12, mfc="none", mew=1.6, color=ink, label="MACE-MPA-0")
ax.plot(r, tuned, "o-", lw=2, color=red, label="Fine-tuned")
ax.text(1.10, 14, f"−{drop:.1f}%", ha="center", color=red, weight="bold")
for distances, color in [(zbl, teal), (tuned, red)]:
    for x, value in zip(r, distances):
        ax.annotate(f"{value:.2f}", (x, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=color)
ax.set(xlabel="Separation (Å)", ylabel="Force (eV/Å)", xlim=(1.235, 0.965), xticks=r)
ax.legend(frameon=False, fontsize=9, loc="upper left")
side.set_title("B   Mean force over 0.2 Å", loc="left", color=ink)
bars = side.bar(["Fine-tuned", "DMol97"], means, width=0.59, color=[red, ink])
side.bar_label(bars, fmt="%.2f", padding=4)
side.set(xlabel="Energy rise / compression", ylabel="Mean force (eV/Å)")
fig.savefig("si2.png", dpi=210)
