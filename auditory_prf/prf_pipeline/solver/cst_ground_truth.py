"""Ground-truth synthesis of the CST recovery, Kim style (decided 2026-12-15).

Every synthetic voxel gets parameters drawn UNIFORMLY at random inside their ranges (not placed on grid levels, so the
stage-1 grid has an error that stage 2 has to close), and its noiseless BOLD is the plain SUM of the two channel
regressors: true ``b_sus = b_tran = 1``, as in Kim's simulator (``pmTemporal.m``: ``sum(predBOLD, 3)``). No noise here
(see the noise step), no rounding of the drawn values (Kim rounds to 2 decimals; not copied).

Ranges (defaults, all parameters of the functions):
    tau 4-100 ms and n 0.1-1: Kim's ``randomTemporalparam.m``.
    alpha 1-4: the user's "for now" range (2026-12-07), provisional.
    cf_index: the rows the caller passes. The recovery script passes ALL CF rows, uniform (user, 2026-12-15); Kim's
        own centres are bell-shaped (normal, SD = field of view / 4), not hard-bounded. ``supported_cf_indices``
        (rows inside the 450-1600 Hz stimulus band) is kept for a band-restricted or bell-shaped draw later.
The bank (``cst_grid_bank``) is not used: a continuous voxel needs its own forward-model run for all 24 runs.
"""
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline.cst_forward_model import cst_forward_runs
from auditory_prf.prf_pipeline.cst_run_assembly import build_cst_trains

DEFAULT_ALPHA_RANGE = (1.0, 4.0)
DEFAULT_TAU_RANGE_MS = (4.0, 100.0)
DEFAULT_N_RANGE = (0.1, 1.0)
DEFAULT_SUPPORTED_BAND_HZ = (450.0, 1600.0)
TRUE_BETAS = (1.0, 1.0)                       # (b_sus, b_tran), Kim: plain sum of the channels


def supported_cf_indices(
    cf_list_hz: np.ndarray,
    low_hz: float = DEFAULT_SUPPORTED_BAND_HZ[0],
    high_hz: float = DEFAULT_SUPPORTED_BAND_HZ[1],
) -> np.ndarray:
    """Zero-based CF rows whose centre frequency lies in [low_hz, high_hz] (the stimulus-supported band).

    Returns
    -------
    np.ndarray of int, shape (n_supported,)
    """
    cf_list_hz = np.asarray(cf_list_hz, dtype=float)
    return np.flatnonzero((cf_list_hz >= low_hz) & (cf_list_hz <= high_hz))


def draw_ground_truth_params(
    n_voxels: int,
    seed: int,
    cf_index_choices: Sequence[int],
    alpha_range: tuple = DEFAULT_ALPHA_RANGE,
    tau_range_ms: tuple = DEFAULT_TAU_RANGE_MS,
    n_range: tuple = DEFAULT_N_RANGE,
) -> dict:
    """Draw ``n_voxels`` parameter sets: alpha, tau, n uniform in their ranges, cf_index uniform over the given rows.

    Parameters
    ----------
    n_voxels : int
    seed : int
        The same seed gives the same voxels.
    cf_index_choices : sequence of int
        Allowed CF rows (``supported_cf_indices``); drawn with equal probability.
    alpha_range, tau_range_ms, n_range : tuple of float
        (low, high) of each continuous parameter.

    Returns
    -------
    dict of arrays, each shape (n_voxels,): ``cf_index`` (int), ``alpha``, ``tau_ms``, ``n``
    """
    rng = np.random.default_rng(seed)
    return {"cf_index": rng.choice(np.asarray(cf_index_choices, dtype=int), size=n_voxels),
            "alpha": rng.uniform(*alpha_range, size=n_voxels),
            "tau_ms": rng.uniform(*tau_range_ms, size=n_voxels),
            "n": rng.uniform(*n_range, size=n_voxels)}


def synthesize_voxel(
    context: dict,
    cf_index: int,
    alpha: float,
    tau_ms: float,
    n: float,
    true_betas: Sequence[float] = TRUE_BETAS,
    drive_scale: float = 1.0,
) -> np.ndarray:
    """Noiseless BOLD of one voxel for all runs: ``b_sus * sustained + b_tran * transient`` at the TR.

    Parameters
    ----------
    context : dict
        ``cst_grid_bank.make_context`` (PSTHs, run designs, HRF kernel), the same one the bank was built with.
    cf_index, alpha, tau_ms, n
        The voxel's parameters.
    true_betas : sequence of float
        (b_sus, b_tran), default (1, 1).
    drive_scale : float
        K: the drive is divided by it (Kim's 0-1 drive scale, ``cst_drive_scale``). Every CST output then scales by
        exactly K**(-n), applied here instead of re-running the forward model on a divided drive (tested to agree).
        Default 1.0 = the drive in spikes/s as before.

    Returns
    -------
    np.ndarray, shape (n_runs, n_tr), float64
    """
    per_seq, _ = build_cst_trains(context["raw_psth_by_seq"], context["cf_list_hz"], cf_index, alpha,
                                  context["silence_seq_id"], context["chunk_margin_ms"])
    regressors = cst_forward_runs(per_seq, context["run_designs"], context["total_run_dur_s"], tau_ms, n,
                                  context["hrf_kernel"], context["tr_s"], context["silence_seq_id"])
    assert regressors.shape[0] == context["n_runs"] and regressors.shape[2] == len(true_betas), regressors.shape
    return (regressors @ np.asarray(true_betas, dtype=float)) * drive_scale ** (-n)


_WORKER_CONTEXT: dict = {}


def _worker_init(context: dict) -> None:
    _WORKER_CONTEXT.update(context)


def _worker_task(voxel_params: tuple) -> np.ndarray:
    cf_index, alpha, tau_ms, n, drive_scale = voxel_params
    return synthesize_voxel(_WORKER_CONTEXT, cf_index, alpha, tau_ms, n, drive_scale=drive_scale)


def synthesize_voxels(context: dict, params: dict, out_path: Optional[Path] = None, workers: int = 1,
                      drive_scales: Optional[np.ndarray] = None) -> np.ndarray:
    """Noiseless BOLD of every drawn voxel; saved with its parameters when ``out_path`` is given.

    Parameters
    ----------
    context : dict
    params : dict
        ``draw_ground_truth_params`` output, arrays of shape (n_voxels,).
    out_path : Path, optional
        ``.npz`` with ``data`` (n_voxels, n_runs, n_tr) and the four parameter arrays.
    workers : int
        Processes (one voxel at a time each); the result does not depend on it.
    drive_scales : np.ndarray, shape (n_voxels,), optional
        K per voxel (``cst_drive_scale``); None = 1 for every voxel.

    Returns
    -------
    np.ndarray, shape (n_voxels, n_runs, n_tr)
    """
    n_voxels = len(params["cf_index"])
    scales = np.ones(n_voxels) if drive_scales is None else np.asarray(drive_scales, dtype=float)
    assert scales.shape == (n_voxels,), scales.shape
    voxel_params = [(int(params["cf_index"][voxel]), float(params["alpha"][voxel]), float(params["tau_ms"][voxel]),
                     float(params["n"][voxel]), float(scales[voxel])) for voxel in range(n_voxels)]
    if workers <= 1:
        data = np.array([synthesize_voxel(context, cf, alpha, tau, n, drive_scale=scale)
                         for cf, alpha, tau, n, scale in voxel_params])
    else:
        with Pool(workers, initializer=_worker_init, initargs=(context,)) as pool:
            data = np.array(pool.map(_worker_task, voxel_params, chunksize=1))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic: jobs of the same seed (e.g. two noise levels at once) write this identical file at the same time,
        # so write a temporary file with a unique name and rename it onto the final name.
        tmp_path = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp_path, data=data, **params)
        os.replace(tmp_path, out_path)
    return data
