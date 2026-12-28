"""Tracer transport, v1. Pure NumPy, Å, fs and SI. See docs/mlmd.md for the gates."""
from __future__ import annotations

import math

import numpy as np

MSD_METHOD = "multi_origin_msd_v1"
INSUFFICIENT = "insufficient_sampling"
ESTIMABLE = "estimable"
CONVERGED = "converged"
TO_SI = 1.e-5 / 6  # 3D Einstein slope in Å²/fs -> m²/s


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _coordinates(positions_A):
    positions = np.asarray(positions_A, dtype=float)
    _check(positions.ndim == 3 and positions.shape[-1] == 3 and positions.shape[0] > 1
           and positions.shape[1] and np.isfinite(positions).all(), "Expected finite frames × atoms × 3 positions")
    return positions


def _boxes(cells_A, n):
    cells = np.asarray(cells_A, dtype=float)
    if cells.shape == (3, 3):
        cells = np.broadcast_to(cells, (n, 3, 3))
    _check(cells.shape == (n, 3, 3) and np.isfinite(cells).all() and (np.linalg.det(cells) > 1.e-8).all(),
           "Expected right-handed periodic cells with positive volume")
    return cells


def unwrap_periodic(positions_A, cells_A):
    """Toroidal unwrapping of whole carriers (doi:10.1021/acs.jctc.3c00308, eq. 2).

    Image counters multiplied by a changing cell amplify noise over long trajectories.
    Require a unique displacement inside the inscribed sphere of the reduced image.
    The producer must still sample frequently enough to resolve boundary crossings.
    """
    wrapped = _coordinates(positions_A)
    cells = _boxes(cells_A, len(wrapped))
    inv = np.linalg.inv(cells[1:])
    delta = np.diff(wrapped, axis=0)
    delta -= np.rint(delta @ inv) @ cells[1:]
    span = 1 / np.linalg.norm(inv, axis=1).max(axis=1)
    _check(np.all(np.linalg.norm(delta, axis=2) < .45 * span[:, None]),
           "Periodic displacement is ambiguous. Save frames more frequently")
    _check(np.all(np.linalg.norm(np.eye(3) - cells[:-1] @ inv, axis=(1, 2)) < .2),
           "Cell discontinuity between consecutive frames")
    return np.concatenate((wrapped[:1], wrapped[0] + delta.cumsum(axis=0)))


def _indices(values, n, label):
    items = np.asarray(values)
    _check(items.ndim == 1 and items.size and items.dtype.kind in "iu"
           and items.min() >= 0 and items.max() < n and len(np.unique(items)) == len(items),
           f"Invalid {label} indices")
    return items


def _msd(x, stop):
    """Average over all valid origins. Zero padding prevents cyclic correlation."""
    n, count = x.shape[:2]
    result = np.zeros(stop + 1)
    pad = 1 << (2*n - 1).bit_length()
    for start in range(0, count, 16):
        chunk = x[:, start:start+16] - x[:1, start:start+16]
        squares = np.einsum("tij,tij->t", chunk, chunk)
        prefix = np.concatenate(([0.], squares.cumsum()))
        fft = np.fft.rfft(chunk, n=pad, axis=0)
        corr = np.fft.irfft(np.einsum("tij,tij->t", fft.conj(), fft).real, n=pad)
        lag = np.arange(stop + 1)
        result += prefix[n-lag] + prefix[n] - prefix[lag] - 2*corr[:stop+1]
    result /= count * (n - np.arange(stop + 1))
    result[0] = 0.
    return np.maximum(result, 0.)


def _slope(y, dt):
    x = np.arange(len(y), dtype=float)*dt
    x -= x.mean()
    return float(x @ (y - y.mean()) / (x @ x))


def _nonoverlap_samples(x, lag):
    # Conservative effective count of nonoverlapping time segments, independent of ion count.
    delta = np.diff(x[::lag], axis=0)
    values = np.einsum("tij,tij->t", delta, delta)
    centered = values - values.mean()
    power = float(centered @ centered)
    if power <= 0:
        return 0.
    total = 1.
    for offset in range(1, min(len(values)//2, 128)):
        correlation = float(centered[:-offset] @ centered[offset:]) / power
        if correlation <= 0:
            break
        total += 2*correlation
    return len(values) / total


def _block_estimates(x, dt, start, end):
    estimates = []
    for block in np.array_split(x, min(8, (len(x) - 1) // (end+1))):
        y = _msd(block, end)
        estimates.append(_slope(y[start:], dt)*TO_SI)
    return np.asarray(estimates)


def analyze_transport(time_fs, positions_A, carrier_indices, *, reference_indices=None, masses=None,
                      cells_A=None, coordinates="continuous", equilibrated=False, discard_fs=0.,
                      ballistic_fs=0., fit_start_fs=None, fit_stop_fs=None, components=False):
    """COM-corrected 3D tracer MSD. Never publish D for an insufficient series."""
    time = np.asarray(time_fs, dtype=float)
    xyz = _coordinates(positions_A)
    _check(time.shape == (len(xyz),) and np.isfinite(time).all(), "Invalid time axis")
    dt = float(time[1] - time[0])
    _check(dt > 0 and np.allclose(np.diff(time), dt, rtol=1.e-6, atol=1.e-8),
           "Expected consecutive, uniformly spaced frames in fs")
    _check(type(equilibrated) is bool and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                                              for v in (discard_fs, ballistic_fs)), "Invalid equilibration window")
    _check(coordinates in ("continuous", "wrapped"), "Unknown trajectory coordinates")
    if coordinates == "wrapped":
        xyz = unwrap_periodic(xyz, cells_A)
    elif cells_A is not None:
        boxes = _boxes(cells_A, len(time))
        _check(np.allclose(boxes, boxes[0], rtol=1.e-8, atol=1.e-8),
               "For variable cells, supply wrapped positions and cells for incremental unwrapping")
    xyz = xyz[time - time[0] >= discard_fs]
    n, count, _ = xyz.shape
    _check(n >= 2, "At least two production frames are required")
    ions = _indices(carrier_indices, count, "carrier")
    ref = np.arange(count) if reference_indices is None else _indices(reference_indices, count, "reference")
    weights = np.ones(count) if masses is None else np.asarray(masses, dtype=float)
    _check(weights.shape == (count,) and np.isfinite(weights).all() and (weights > 0).all(), "Invalid masses")
    com = np.average(xyz[:, ref], axis=1, weights=weights[ref])
    corrected = xyz[:, ions] - com[:, None]
    # Fit lags short enough to permit independent blocks. Retain the longer curve for inspection.
    stop = max(1, n//4)
    axes = None
    if components:
        axes = [_msd(corrected[:, :, i:i+1], stop) for i in range(3)]
        y = sum(axes)
    else:
        y = _msd(corrected, stop)
    sample = np.unique(np.r_[0, 1, np.linspace(1, stop, min(stop, 255)).astype(int)])
    reasons = []
    diagnostics = {"reasons": reasons, "production_frames": n, "discard_fs": discard_fs,
                   "reference": "system_com" if reference_indices is None else "reference_com",
                   "mass_weighted": masses is not None, "carrier_count": int(len(ions)),
                   "com_shift_A": float(np.linalg.norm(com[-1]-com[0]))}
    result = {"method": MSD_METHOD, "status": INSUFFICIENT, "lag_fs": (sample * dt).tolist(),
              "msd_A2": y[sample].tolist(), "diagnostics": diagnostics}
    if axes is not None:
        result["msd_components_A2"] = {key: axis[sample].tolist() for key, axis in zip("xyz", axes)}
    if not equilibrated:
        reasons.append("equilibration_unconfirmed")
    lo = max(3, int(math.ceil(ballistic_fs / dt)), n//100)
    hi = n//20
    if fit_start_fs is not None or fit_stop_fs is not None:
        _check(all(type(v) in (int, float) and math.isfinite(v) for v in (fit_start_fs, fit_stop_fs))
               and 0 <= fit_start_fs < fit_stop_fs <= stop*dt, "Invalid MSD lag window")
        lo = max(lo, int(math.ceil(fit_start_fs/dt)))
        hi = int(math.floor(fit_stop_fs/dt))
    if hi - lo < 8 or n < 128:
        reasons.append("too_few_lags")
        return result
    diagnostics.update(fit_start_fs=lo*dt, fit_stop_fs=hi*dt)
    if y[hi] < 1.e-6 or np.min(y[lo:hi+1]) <= 0:
        reasons.append("immobile")
        return result
    drift = _msd(com[:, None], hi)[-1] / y[hi]
    lag = np.arange(lo, hi+1)
    exponent = float(np.polyfit(np.log(lag), np.log(y[lag]), 1)[0])
    slope = _slope(y[lag], dt)
    fit = slope*dt*(lag - lag.mean()) + y[lag].mean()
    variance = ((y[lag] - y[lag].mean())**2).sum()
    r2 = float(1 - ((y[lag] - fit)**2).sum()/variance) if variance else 0.
    effective = _nonoverlap_samples(corrected, hi)
    diagnostics.update(log_slope=exponent, r_squared=r2, effective_samples=effective, com_msd_ratio=float(drift))
    if drift > .5:
        reasons.append("dominant_com_drift")
    if not .65 <= exponent <= 1.35 or slope <= 0. or r2 < .85:
        reasons.append("ballistic_or_nondiffusive")
    if effective < 3:
        reasons.append("few_independent_segments")
    if reasons:
        return result
    k = (hi-lo)//4
    windows = np.array([_slope(y[lo+i*k:lo+(i+2)*k+1], dt)*TO_SI for i in range(3)])
    blocks = _block_estimates(corrected, dt, lo, hi)
    estimate = float(slope*TO_SI)
    if (windows <= 0).any() or np.mean(blocks <= 0) > .25:
        reasons.append("inconsistent_slopes")
        return result
    scatter = float(blocks.std(ddof=1) / math.sqrt(min(len(blocks), effective)))
    uncertainty = max(float(np.max(np.abs(windows - estimate))), scatter, abs(float(blocks.mean()) - estimate))
    diagnostics.update(window_D_m2_s=windows.tolist(), block_D_m2_s=blocks.tolist(),
                       block_sem_m2_s=scatter)
    if effective < 8 or len(blocks) < 5:
        reasons.append("limited_independent_segments")
    if uncertainty > .25 * estimate or not .85 <= exponent <= 1.15 or r2 < .98 or drift > .15:
        reasons.append("unstable_fit")
    if y[hi] < 1.:
        reasons.append("short_displacement")
    if uncertainty >= estimate:
        diagnostics.pop("block_D_m2_s")
        diagnostics.pop("window_D_m2_s")
        reasons.append("unresolved_slope")
        return result
    result.update(status=ESTIMABLE if reasons else CONVERGED, D_m2_s=estimate,
                  uncertainty_m2_s=uncertainty)
    return result


def pool_diffusion(records):
    """Equal weight per independent seed. A failed replicate always stays visible."""
    _check(len(records) > 0, "No independent trajectories")
    if any(r["status"] == INSUFFICIENT for r in records):
        return {"status": INSUFFICIENT, "replicates": len(records), "reasons": ["insufficient_replicate"]}
    values = np.asarray([r["D_m2_s"] for r in records])
    errors = np.asarray([r["uncertainty_m2_s"] for r in records])
    _check(all(r["status"] in (CONVERGED, ESTIMABLE) for r in records) and np.isfinite(values).all()
           and np.isfinite(errors).all() and (values > 0).all() and (errors >= 0).all(), "Invalid seed estimates")
    sem = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.
    error = max(sem, float(np.linalg.norm(errors) / len(values)))
    stable = float(np.ptp(values)) <= .5*values.mean() and error <= .25*values.mean()
    return {"replicates": len(values), "D_m2_s": float(values.mean()), "uncertainty_m2_s": error,
            "status": CONVERGED if stable and all(r["status"] == CONVERGED for r in records) else ESTIMABLE,
            "reasons": [] if stable else ["seed_disagreement"]}
