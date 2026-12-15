"""Stage-1 scorer of the CST recovery: every candidate of the bank against one voxel's data.

The bank (``cst_grid_bank.combine_bank``) holds the BOLD regressors of every grid candidate for all runs. Scoring a
voxel means fitting the channel weights ``b_sus, b_tran`` of each candidate and reading off the fit quality, exactly
what ``cst_bold_stage.fit_runs`` does for one candidate, but here for all candidates in one batched pass (normal
equations over the candidate axis). The same discarding of the opening TRs and the same high-pass projection are
applied to data and regressors.

The scorer returns the scores of ALL candidates; picking the winner (argmax of Pearson r or of Kim's R2) is the caller's
choice, so no criterion is fixed here. ``weights_mode`` has no default (open with the supervisor, see
``cst_bold_stage.fit_runs``).
"""
from typing import Optional

import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import WEIGHTS_MODES

DEFAULT_CANDIDATE_CHUNK_SIZE = 256        # candidates filtered / fitted at once (float64 working copy ~ 50 MB per 256)


def _prepare_data(data_by_run: np.ndarray, projection: Optional[np.ndarray], n_discard_tr: int) -> np.ndarray:
    """Drop the opening TRs, then filter: (n_runs, n_tr) -> (n_runs, n_tr - n_discard_tr) float64."""
    data = np.asarray(data_by_run, dtype=float)[:, n_discard_tr:]
    return data if projection is None else data @ projection.T


def _prepare_regressors(regressors: np.ndarray, projection: Optional[np.ndarray], n_discard_tr: int) -> np.ndarray:
    """(n_cand, n_runs, n_tr, K) -> (n_cand, n_runs, n_tr - n_discard_tr, K) float64, dropped then filtered."""
    regressors = np.asarray(regressors, dtype=float)[:, :, n_discard_tr:, :]
    return regressors if projection is None else np.einsum("ij,crjk->crik", projection, regressors)


def score_bank(
    regressors: np.ndarray,
    data_by_run: np.ndarray,
    *,
    weights_mode: str,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
    candidate_chunk_size: int = DEFAULT_CANDIDATE_CHUNK_SIZE,
) -> dict:
    """Fit every candidate's channel weights to one voxel and return the fit quality of each candidate.

    Parameters
    ----------
    regressors : np.ndarray, shape (n_cand, n_runs, n_tr, K)
        Bank regressors (``combine_bank()["regressors"]``), K = 2 channels (sustained, transient).
    data_by_run : np.ndarray, shape (n_runs, n_tr)
        The voxel's measured or simulated BOLD of every run.
    weights_mode : {"shared", "per_run"}
        "shared": one weight pair over all runs stacked; "per_run": one pair per run (as ``fit_runs``).
    projection : np.ndarray, optional
        Square filter matrix with one row per analysed TR (``n_tr - n_discard_tr``), e.g.
        ``highpass.highpass_projection``; applied to data and regressors.
    n_discard_tr : int
        Opening TRs left out of every run (4 for the CST design).
    candidate_chunk_size : int
        Candidates processed at a time (memory only; the scores do not depend on it).

    Returns
    -------
    dict
        ``mean_pearson_r`` (n_cand,) and ``mean_r2_cod`` (n_cand,): per-run Pearson r and Kim's R2 averaged over
        runs, on the filtered series when ``projection`` is given; ``betas`` (n_cand, K) for "shared" or
        (n_cand, n_runs, K) for "per_run"; ``weights_mode``.
    """
    if weights_mode not in WEIGHTS_MODES:
        raise ValueError(f"weights_mode must be one of {WEIGHTS_MODES}, got {weights_mode!r}")
    if regressors.ndim != 4 or data_by_run.ndim != 2 or regressors.shape[1:3] != data_by_run.shape:
        raise ValueError(f"need regressors (n_cand, n_runs, n_tr, K) and data (n_runs, n_tr) with matching n_runs and "
                         f"n_tr, got {regressors.shape} and {data_by_run.shape}")
    n_tr = data_by_run.shape[1]
    if not 0 <= n_discard_tr < n_tr:
        raise ValueError(f"n_discard_tr must be in [0, {n_tr}), got {n_discard_tr}")
    if projection is not None and projection.shape != (n_tr - n_discard_tr,) * 2:
        raise ValueError(f"projection must be ({n_tr - n_discard_tr}, {n_tr - n_discard_tr}), got {projection.shape}")

    data = _prepare_data(data_by_run, projection, n_discard_tr)                      # (n_runs, n_tr')
    data_centered = data - data.mean(axis=1, keepdims=True)
    total_sum_sq = np.sum(data_centered ** 2, axis=1)                                # (n_runs,)

    n_cand = regressors.shape[0]
    pearson_parts, r2_parts, beta_parts = [], [], []
    for start in range(0, n_cand, candidate_chunk_size):
        x = _prepare_regressors(regressors[start:start + candidate_chunk_size], projection, n_discard_tr)
        gram = np.einsum("crtk,crtl->crkl", x, x)                                    # (c, n_runs, K, K)
        cross = np.einsum("crtk,rt->crk", x, data)                                   # (c, n_runs, K)
        if weights_mode == "shared":
            betas = np.einsum("ckl,cl->ck", np.linalg.pinv(gram.sum(axis=1)), cross.sum(axis=1))      # (c, K)
            run_betas = betas[:, None, :]
        else:
            betas = np.einsum("crkl,crl->crk", np.linalg.pinv(gram), cross)          # (c, n_runs, K)
            run_betas = betas
        prediction = np.einsum("crtk,crk->crt", x, run_betas)                        # (c, n_runs, n_tr')
        residual_sum_sq = np.sum((data[None] - prediction) ** 2, axis=2)             # (c, n_runs)
        prediction_centered = prediction - prediction.mean(axis=2, keepdims=True)
        covariance = np.einsum("crt,rt->cr", prediction_centered, data_centered)
        prediction_norm = np.sqrt(np.sum(prediction_centered ** 2, axis=2))
        with np.errstate(invalid="ignore", divide="ignore"):                         # a flat prediction gives nan
            pearson = covariance / (prediction_norm * np.sqrt(total_sum_sq)[None])
        pearson_parts.append(pearson.mean(axis=1))
        r2_parts.append((1.0 - residual_sum_sq / total_sum_sq[None]).mean(axis=1))
        beta_parts.append(betas)

    return {"mean_pearson_r": np.concatenate(pearson_parts), "mean_r2_cod": np.concatenate(r2_parts),
            "betas": np.concatenate(beta_parts), "weights_mode": weights_mode}
