"""Stage-1 scorer of the CST recovery: every candidate of the bank against one voxel's data.

The bank (``cst_grid_bank.combine_bank``) holds the BOLD regressors of every grid candidate for all runs. Scoring a
voxel means fitting the channel weights ``b_sus, b_tran`` of each candidate and reading off the fit quality, exactly
what ``cst_bold_stage.fit_runs`` does for one candidate, but here for all candidates in one batched pass.

Two steps, because the expensive part does not depend on the voxel:
    ``prepare_bank``  (once per bank): drop the opening TRs, high-pass every candidate's regressors, and store the per-
                      candidate sums that every voxel needs (2x2 Gram matrices, regressor means, their pseudo-inverses).
    ``score_prepared`` (once per voxel): one pass over the filtered bank for the cross terms ``X'y``; weights, R2 and
                      Pearson r then follow from the stored sums (normal equations), no per-voxel filtering or
                      prediction.
``score_bank`` does both in one call (the one-voxel form; the tests compare it with ``fit_runs``).

The scorer returns the scores of ALL candidates; picking the winner (argmax of Pearson r or of Kim's R2) is the caller's
choice, so no criterion is fixed here. ``weights_mode`` has no default (open with the supervisor, see
``cst_bold_stage.fit_runs``).
"""
from typing import Optional

import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import WEIGHTS_MODES

DEFAULT_CANDIDATE_CHUNK_SIZE = 256        # candidates filtered at once while preparing (float64 working copy ~ 50 MB)


def _prepare_data(data_by_run: np.ndarray, projection: Optional[np.ndarray], n_discard_tr: int) -> np.ndarray:
    """Drop the opening TRs, then filter: (n_runs, n_tr) -> (n_runs, n_tr - n_discard_tr) float64."""
    data = np.asarray(data_by_run, dtype=float)[:, n_discard_tr:]
    return data if projection is None else data @ projection.T


def prepare_bank(
    regressors: np.ndarray,
    *,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
    candidate_chunk_size: int = DEFAULT_CANDIDATE_CHUNK_SIZE,
) -> dict:
    """Filter the bank once and store what every voxel's scoring needs.

    Parameters
    ----------
    regressors : np.ndarray, shape (n_cand, n_runs, n_tr, K)
        Bank regressors (``combine_bank()["regressors"]``), K = 2 channels (sustained, transient).
    projection : np.ndarray, optional
        Square filter matrix with one row per analysed TR (``n_tr - n_discard_tr``), e.g.
        ``highpass.highpass_projection``; applied to the regressors here and to every voxel's data later.
    n_discard_tr : int
        Opening TRs left out of every run (4 for the CST design).
    candidate_chunk_size : int
        Candidates filtered at a time (memory only).

    Returns
    -------
    dict
        ``x_by_run`` (n_runs, n_cand, K, n_tr') float64 filtered regressors (n_tr' = n_tr - n_discard_tr); ``gram``
        (n_cand, n_runs, K, K) = X'X; ``x_mean`` (n_cand, n_runs, K); ``gram_centered`` = X'X with the column means
        removed; ``pinv_shared`` (n_cand, K, K) and ``pinv_per_run`` (n_cand, n_runs, K, K) pseudo-inverses of the
        Gram sums; the settings (``projection``, ``n_discard_tr``, ``n_runs``, ``n_tr``).
    """
    if regressors.ndim != 4:
        raise ValueError(f"regressors must have shape (n_cand, n_runs, n_tr, K), got {regressors.shape}")
    n_cand, n_runs, n_tr, n_channels = regressors.shape
    if not 0 <= n_discard_tr < n_tr:
        raise ValueError(f"n_discard_tr must be in [0, {n_tr}), got {n_discard_tr}")
    n_tr_analysed = n_tr - n_discard_tr
    if projection is not None and projection.shape != (n_tr_analysed, n_tr_analysed):
        raise ValueError(f"projection must be ({n_tr_analysed}, {n_tr_analysed}), got {projection.shape}")

    x_by_run = np.empty((n_runs, n_cand, n_channels, n_tr_analysed))
    for start in range(0, n_cand, candidate_chunk_size):
        chunk = np.asarray(regressors[start:start + candidate_chunk_size], dtype=float)[:, :, n_discard_tr:, :]
        if projection is not None:
            chunk = np.matmul(projection, chunk)                                   # (c, n_runs, n_tr', K)
        x_by_run[:, start:start + chunk.shape[0]] = chunk.transpose(1, 0, 3, 2)

    x_cand_first = x_by_run.transpose(1, 0, 2, 3)                                  # (n_cand, n_runs, K, n_tr') view
    gram = np.einsum("crkt,crlt->crkl", x_cand_first, x_cand_first, optimize=True)
    x_mean = x_cand_first.mean(axis=3)
    gram_centered = gram - n_tr_analysed * np.einsum("crk,crl->crkl", x_mean, x_mean)
    return {"x_by_run": x_by_run, "gram": gram, "x_mean": x_mean, "gram_centered": gram_centered,
            "pinv_shared": np.linalg.pinv(gram.sum(axis=1)), "pinv_per_run": np.linalg.pinv(gram),
            "projection": projection, "n_discard_tr": n_discard_tr, "n_runs": n_runs, "n_tr": n_tr}


def score_prepared(prepared: dict, data_by_run: np.ndarray, *, weights_mode: str) -> dict:
    """Fit every candidate's channel weights to one voxel using a bank made by ``prepare_bank``.

    Parameters
    ----------
    prepared : dict
        ``prepare_bank`` output.
    data_by_run : np.ndarray, shape (n_runs, n_tr)
        The voxel's measured or simulated BOLD of every run (all TRs; the opening ones are dropped here).
    weights_mode : {"shared", "per_run"}
        "shared": one weight pair over all runs stacked; "per_run": one pair per run (as ``fit_runs``).

    Returns
    -------
    dict
        ``mean_pearson_r`` (n_cand,) and ``mean_r2_cod`` (n_cand,): per-run Pearson r and Kim's R2 averaged over
        runs, on the filtered series; ``betas`` (n_cand, K) for "shared" or (n_cand, n_runs, K) for "per_run";
        ``weights_mode``.
    """
    if weights_mode not in WEIGHTS_MODES:
        raise ValueError(f"weights_mode must be one of {WEIGHTS_MODES}, got {weights_mode!r}")
    if data_by_run.shape != (prepared["n_runs"], prepared["n_tr"]):
        raise ValueError(f"data must be (n_runs, n_tr) = ({prepared['n_runs']}, {prepared['n_tr']}), "
                         f"got {data_by_run.shape}")

    x_by_run = prepared["x_by_run"]
    n_runs, n_cand, n_channels, n_tr = x_by_run.shape
    data = _prepare_data(data_by_run, prepared["projection"], prepared["n_discard_tr"])         # (n_runs, n_tr')
    data_sum = data.sum(axis=1)                                                                  # (n_runs,)
    total_sum_sq = np.sum(data ** 2, axis=1) - data_sum ** 2 / n_tr                              # around the run mean

    cross = np.stack([(x_by_run[run].reshape(n_cand * n_channels, n_tr) @ data[run]).reshape(n_cand, n_channels)
                      for run in range(n_runs)], axis=1)                                         # (n_cand, n_runs, K) X'y
    if weights_mode == "shared":
        betas = np.einsum("ckl,cl->ck", prepared["pinv_shared"], cross.sum(axis=1))              # (n_cand, K)
        run_betas = np.broadcast_to(betas[:, None, :], cross.shape)
    else:
        betas = np.einsum("crkl,crl->crk", prepared["pinv_per_run"], cross)                      # (n_cand, n_runs, K)
        run_betas = betas

    residual_sum_sq = (np.sum(data ** 2, axis=1)[None] - 2.0 * np.einsum("crk,crk->cr", run_betas, cross)
                       + np.einsum("crk,crkl,crl->cr", run_betas, prepared["gram"], run_betas))
    covariance = np.einsum("crk,crk->cr", run_betas, cross - prepared["x_mean"] * data_sum[None, :, None])
    prediction_sum_sq = np.maximum(
        np.einsum("crk,crkl,crl->cr", run_betas, prepared["gram_centered"], run_betas), 0.0)     # around the mean
    with np.errstate(invalid="ignore", divide="ignore"):                                         # a flat prediction gives nan
        pearson = covariance / np.sqrt(prediction_sum_sq * total_sum_sq[None])
    return {"mean_pearson_r": pearson.mean(axis=1), "mean_r2_cod": (1.0 - residual_sum_sq / total_sum_sq[None]).mean(axis=1),
            "betas": betas, "weights_mode": weights_mode}


def score_bank(
    regressors: np.ndarray,
    data_by_run: np.ndarray,
    *,
    weights_mode: str,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
    candidate_chunk_size: int = DEFAULT_CANDIDATE_CHUNK_SIZE,
) -> dict:
    """One-voxel form: ``prepare_bank`` then ``score_prepared``. For many voxels call those two separately.

    Parameters and returns as in :func:`prepare_bank` and :func:`score_prepared`; ``regressors`` is
    (n_cand, n_runs, n_tr, K) and ``data_by_run`` (n_runs, n_tr).
    """
    if weights_mode not in WEIGHTS_MODES:
        raise ValueError(f"weights_mode must be one of {WEIGHTS_MODES}, got {weights_mode!r}")
    if regressors.ndim != 4 or data_by_run.ndim != 2 or regressors.shape[1:3] != data_by_run.shape:
        raise ValueError(f"need regressors (n_cand, n_runs, n_tr, K) and data (n_runs, n_tr) with matching n_runs and "
                         f"n_tr, got {regressors.shape} and {data_by_run.shape}")
    prepared = prepare_bank(regressors, projection=projection, n_discard_tr=n_discard_tr,
                            candidate_chunk_size=candidate_chunk_size)
    return score_prepared(prepared, data_by_run, weights_mode=weights_mode)
