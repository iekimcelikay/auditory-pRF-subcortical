"""CST BOLD stage: neural response -> HRF-convolved regressors at the TR.

Takes the 1 ms neural response of the CST model (``cst_temporal_block.cst_neural_response`` or
``cst_run_assembly.cst_run_neural_response``, one column per channel group) and returns one regressor per column:
``p_i * HRF`` sampled at the TR. The prediction is then ``BOLD = b_sus (p1 * HRF) + b_tran (p2 * HRF)`` with the
weights ``b`` estimated separately (least squares, as in Kim et al. 2024).

HRF convolution and TR sampling are the repo's existing ``hrf.convolve_hrf`` (FFT convolution at the signal rate,
then every ``round(TR / dt)``-th sample, so scan k reads the value at k * TR), unchanged.
"""
from typing import Optional

import numpy as np

from auditory_prf.prf_pipeline.hrf import convolve_hrf


def cst_bold_regressors(
    neural_response: np.ndarray,
    hrf_kernel: np.ndarray,
    tr_s: float,
    signal_dt_s: float = 1e-3,
) -> np.ndarray:
    """Convolve each neural channel with the HRF and sample at the TR.

    Parameters
    ----------
    neural_response : np.ndarray
        Neural response, shape (n_samples, K), one column per channel group (default: sustained, transient),
        at ``signal_dt_s`` resolution.
    hrf_kernel : np.ndarray
        HRF kernel at ``signal_dt_s`` resolution, shape (n_kernel_samples,), e.g. from ``hrf.build_hrf_kernel``.
    tr_s : float
        Repetition time in seconds (1.3 for the new run design).
    signal_dt_s : float
        Time step of ``neural_response`` and ``hrf_kernel`` in seconds (1 ms).

    Returns
    -------
    np.ndarray
        Shape (n_TR, K) with n_TR = ceil(n_samples / round(tr_s / signal_dt_s)), one regressor per channel group.
    """
    if neural_response.ndim != 2:
        raise ValueError(f"neural_response must have shape (n_samples, K), got {neural_response.shape}")
    return np.stack(
        [convolve_hrf(neural_response[:, channel], hrf_kernel, signal_dt=signal_dt_s,
                      kernel_dt=signal_dt_s, output_dt=tr_s)
         for channel in range(neural_response.shape[1])],
        axis=1)


def _discard_and_filter(
    regressors: np.ndarray,
    data: np.ndarray,
    projection: Optional[np.ndarray],
    n_discard_tr: int,
) -> tuple:
    """Drop the opening TRs, then (optionally) filter data and regressors with the same projection.

    Parameters
    ----------
    regressors : np.ndarray, shape (n_tr, K)
    data : np.ndarray, shape (n_tr,)
    projection : np.ndarray or None
        Square, one row per analysed TR (``n_tr - n_discard_tr``).
    n_discard_tr : int
        Opening TRs to leave out, in [0, n_tr).

    Returns
    -------
    regressors : np.ndarray, shape (n_tr - n_discard_tr, K)
    data : np.ndarray, shape (n_tr - n_discard_tr,)
    """
    if not 0 <= n_discard_tr < data.shape[0]:
        raise ValueError(f"n_discard_tr must be in [0, {data.shape[0]}), got {n_discard_tr}")
    regressors, data = regressors[n_discard_tr:], data[n_discard_tr:]
    if projection is not None:
        if projection.shape != (data.shape[0], data.shape[0]):
            raise ValueError(f"projection must be ({data.shape[0]}, {data.shape[0]}) (one row per analysed TR), "
                             f"got {projection.shape}")
        regressors, data = projection @ regressors, projection @ data
    return regressors, data


def _fit_statistics(prediction: np.ndarray, data: np.ndarray) -> tuple:
    """(Kim's R2 = 1 - SS_residual / SS_total around the data mean, Pearson r) of a prediction against the data."""
    residual_sum_sq = np.sum((data - prediction) ** 2)
    total_sum_sq = np.sum((data - np.mean(data)) ** 2)
    return 1.0 - residual_sum_sq / total_sum_sq, np.corrcoef(prediction, data)[0, 1]


WEIGHTS_MODES = ("shared", "per_run")


def fit_runs(
    regressors_by_run: np.ndarray,
    data_by_run: np.ndarray,
    *,
    weights_mode: str,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
) -> dict:
    """Fit the channel weights over several runs, either shared across runs or one pair per run.

    Which of the two is right is open (supervisor), so both are built and ``weights_mode`` has no default. Both
    modes discard the opening TRs and filter each run with the same projection first, and both report the same
    per-run statistics so that they can be compared.

    Parameters
    ----------
    regressors_by_run : np.ndarray, shape (n_runs, n_tr, K)
        Channel regressors at the TR of every run (``cst_forward_runs``).
    data_by_run : np.ndarray, shape (n_runs, n_tr)
        Measured (or simulated) BOLD of every run.
    weights_mode : {"shared", "per_run"}
        "shared": the runs are stacked (after discarding / filtering) and ONE weight pair is fitted.
        "per_run": one weight pair per run.
    projection : np.ndarray, optional
        Square filter matrix, one row per analysed TR (``n_tr - n_discard_tr``), applied to every run.
    n_discard_tr : int
        Opening TRs left out of every run (4 for the CST design).

    Returns
    -------
    dict
        ``betas`` (K,) for "shared" or (n_runs, K) for "per_run"; ``predictions`` (n_runs, n_tr - n_discard_tr);
        ``r2_cod_per_run`` and ``pearson_r_per_run`` (n_runs,); ``mean_r2_cod`` and ``mean_pearson_r`` (means over
        runs); ``weights_mode``. Statistics refer to the filtered series when ``projection`` is given.
    """
    if weights_mode not in WEIGHTS_MODES:
        raise ValueError(f"weights_mode must be one of {WEIGHTS_MODES}, got {weights_mode!r}")
    if regressors_by_run.ndim != 3 or data_by_run.ndim != 2 or regressors_by_run.shape[:2] != data_by_run.shape:
        raise ValueError(f"need regressors (n_runs, n_tr, K) and data (n_runs, n_tr) with matching runs and rows, got "
                         f"{regressors_by_run.shape} and {data_by_run.shape}")

    prepared = [_discard_and_filter(run_regressors, run_data, projection, n_discard_tr)
                for run_regressors, run_data in zip(regressors_by_run, data_by_run)]
    if weights_mode == "shared":
        stacked_regressors = np.vstack([run_regressors for run_regressors, _ in prepared])
        stacked_data = np.concatenate([run_data for _, run_data in prepared])
        betas, *_ = np.linalg.lstsq(stacked_regressors, stacked_data, rcond=None)
        run_betas = [betas] * len(prepared)
    else:
        run_betas = [np.linalg.lstsq(run_regressors, run_data, rcond=None)[0] for run_regressors, run_data in prepared]
        betas = np.array(run_betas)

    predictions = np.array([run_regressors @ b for (run_regressors, _), b in zip(prepared, run_betas)])
    statistics = [_fit_statistics(prediction, run_data) for prediction, (_, run_data) in zip(predictions, prepared)]
    r2_cod_per_run = np.array([r2 for r2, _ in statistics])
    pearson_r_per_run = np.array([r for _, r in statistics])
    return {"betas": betas, "predictions": predictions, "r2_cod_per_run": r2_cod_per_run,
            "pearson_r_per_run": pearson_r_per_run, "mean_r2_cod": float(np.mean(r2_cod_per_run)),
            "mean_pearson_r": float(np.mean(pearson_r_per_run)), "weights_mode": weights_mode}


def fit_channel_weights(
    regressors: np.ndarray,
    data: np.ndarray,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
) -> dict:
    """Least-squares weights ``b`` of the channel regressors: ``data ~ regressors @ b``.

    Default (``projection=None``) is Kim et al. (2024)'s fit (``tch_glm.m``, ``X \\ Y``): the regressors are the
    only columns (no intercept column) and the weights are unconstrained; R2 is Kim's ``computeCoD``.
    With ``projection`` (the repo's own procedure) the data and the regressors are first filtered with the same
    projection, as the recovery scripts do with ``solver.highpass.highpass_projection``; the fit is then on the
    filtered series and ``pearson_r`` is the gain-free match the recovery scores with.

    Parameters
    ----------
    regressors : np.ndarray
        HRF-convolved channel regressors at the TR, shape (n_tr, K), from :func:`cst_bold_regressors`.
        For several runs, concatenate the (already filtered, if filtering) runs along the rows first.
    data : np.ndarray
        Measured (or simulated) BOLD time course, shape (n_tr,).
    projection : np.ndarray, optional
        Filter matrix applied to ``data`` and to every regressor column; square, with one row per ANALYSED TR
        (``n_tr - n_discard_tr``), i.e. built after the opening TRs are dropped.
    n_discard_tr : int
        Opening TRs left out of the analysis (the CST run's 4 TR opening blank is not analysed, so pass 4 there;
        default 0 = keep all). Dropped from ``data`` and from the regressors BEFORE any filtering. The regressors
        themselves are still computed from the whole run, so the HRF carry-over into later TRs is kept.

    Returns
    -------
    dict
        ``betas`` (K,), ``prediction`` (n_tr - n_discard_tr,) = filtered regressors @ betas, ``r2_cod`` (Kim's
        ``1 - SS_residual / SS_total``, SS_total around the data mean) and ``pearson_r`` (prediction vs data);
        the last three refer to the filtered series when ``projection`` is given.
    """
    if data.ndim != 1:
        raise ValueError(f"data must be 1-D (n_tr,), got shape {data.shape}")
    if regressors.ndim != 2 or regressors.shape[0] != data.shape[0]:
        raise ValueError(f"regressors must be (n_tr, K) with the same number of rows as data ({data.shape[0]}), "
                         f"got shape {regressors.shape}")
    regressors, data = _discard_and_filter(regressors, data, projection, n_discard_tr)

    betas, *_ = np.linalg.lstsq(regressors, data, rcond=None)
    prediction = regressors @ betas
    r2_cod, pearson_r = _fit_statistics(prediction, data)
    return {"betas": betas, "prediction": prediction, "r2_cod": r2_cod, "pearson_r": pearson_r}
