"""Shared deterministic PCA and farthest-point ranking."""
import numpy as np


def fps(rows, *, local_features=None, eligible=None):
    ordered = sorted(rows, key=lambda row: row["id"])
    x = np.array([row["features"] for row in ordered])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .05)
    z = (x - center) / scale
    if local_features is not None:
        z[:, :local_features] *= 1.4
    _, s, axes = np.linalg.svd(z, full_matrices=False)
    variance = np.cumsum(s ** 2) / sum(s ** 2) if np.any(s) else np.ones(len(s))
    k = min(12, len(s), int(np.searchsorted(variance, .96) + 1))
    projected = z @ axes[:k].T
    indices = [i for i, row in enumerate(ordered) if eligible is None or row["id"] in eligible]
    ranking = []
    if indices:
        candidates = projected[indices]
        nearest = np.full(len(indices), np.inf)
        index = int(np.argmin(np.linalg.norm(candidates, axis=1).round(12)))
        for rank in range(len(indices)):
            ranking.append(dict(ordered[indices[index]], fps_rank=rank + 1,
                                fps_distance=None if rank == 0 else float(nearest[index])))
            np.minimum(nearest, np.linalg.norm(candidates - candidates[index], axis=1), out=nearest)
            nearest[index] = -1
            index = int(np.argmax(nearest.round(12)))
    xy = z @ axes[:2].T
    xy = np.pad(xy, ((0, 0), (0, 2 - xy.shape[1])))
    points = [{"id": row["id"], "pc1": float(pc1), "pc2": float(pc2)}
              for row, (pc1, pc2) in zip(ordered, xy, strict=True)]
    return ranking, {"center": center.tolist(), "scale": scale.tolist(), "axes": axes[:k].tolist(),
                     "components": k, "explained_variance": float(variance[k - 1]),
                     "variance_2d": (np.pad(s[:2] ** 2 / sum(s ** 2), (0, max(0, 2 - len(s))))
                                     if np.any(s) else np.zeros(2)).tolist(), "points": points}
