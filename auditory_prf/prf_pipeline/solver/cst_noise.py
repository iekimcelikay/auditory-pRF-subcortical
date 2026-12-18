"""tSNR-defined noise for the CST recovery (spec 4.4), in the repo's additive-noise convention.

    measurement = signal_scale * bold + noise,        baseline (temporal mean) = 1, noise in fractions of the mean

    * ``signal_scale = BEST_CASE_FRACTION / best_case_peak_to_peak`` (``additive_noise``: 10 % peak to peak for the best
      case), ONE global constant, computed on the CST bank, so a voxel's response size is not renormalised per voxel.
    * noise: the ``PmNoise`` composition of a preset (white + cardiac + respiratory + drift), rescaled so that its
      temporal SD (before any high-pass, per run) is ``1 / tSNR``. tSNR = temporal mean / temporal SD (assistant's call (a)
      of spec 4.4). The rescale uses the preset's average SD over many draws, so single draws still vary around the target.
    * independent noise for every voxel and every run (seeded per voxel and run).

Open calls (assistant's, to confirm): preset composition (default 'mid', PmNoise's default), tSNR 20 per run as the main
level, 15 optional; the ~98 level is the 24-run average, not a separate noise setting.
"""
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline.solver.additive_noise import BEST_CASE_FRACTION
from prf_models.pm_noise import PmAdapter, PmNoise

DEFAULT_NOISE_JITTER = (0.0, 0.0, 0.0)           # as sweep_recovery.NOISE_JITTER
DEFAULT_PRESET = "mid"
N_CALIBRATION_DRAWS = 400


def cst_best_case_peak_to_peak(
    bank_regressors: np.ndarray,
    true_betas: Sequence[float] = (1.0, 1.0),
    n_discard_tr: int = 0,
    candidate_chunk_size: int = 512,
    candidate_scale: Optional[np.ndarray] = None,
) -> float:
    """Largest peak-to-peak (max - min over the analysed TRs of one run) of any candidate's voxel, in model units.

    Parameters
    ----------
    bank_regressors : np.ndarray, shape (n_cand, n_runs, n_tr, K)
    true_betas : sequence of float, length K
        Channel weights that turn regressors into a voxel (Kim: 1, 1).
    n_discard_tr : int
        Opening TRs left out (the start-up transient would inflate the range).
    candidate_chunk_size : int
        Candidates handled at a time (memory only).
    candidate_scale : np.ndarray, shape (n_cand,), optional
        A factor per candidate applied before the range is taken (the drive normalisation K(alpha)**(-n),
        ``cst_drive_scale``); None = no factor.

    Returns
    -------
    float
    """
    betas = np.asarray(true_betas, dtype=float)
    best = 0.0
    for start in range(0, bank_regressors.shape[0], candidate_chunk_size):
        voxels = np.asarray(bank_regressors[start:start + candidate_chunk_size], dtype=float)[:, :, n_discard_tr:] @ betas
        if candidate_scale is not None:
            voxels = voxels * np.asarray(candidate_scale[start:start + candidate_chunk_size], dtype=float)[:, None, None]
        best = max(best, float((voxels.max(axis=2) - voxels.min(axis=2)).max()))
    return best


def signal_scale_for_best_case(best_case_peak_to_peak: float) -> float:
    """Fraction of the mean per model unit: the best case gets ``BEST_CASE_FRACTION`` peak to peak."""
    return BEST_CASE_FRACTION / best_case_peak_to_peak


def _pm_noise_values(preset: str, n_tr: int, tr_s: float, jitter: Sequence[float], seed: int) -> np.ndarray:
    adapter = PmAdapter(TR=tr_s, time_points_n=n_tr, time_points_series=np.arange(n_tr) * tr_s)
    model = PmNoise(pm=adapter, seed=int(seed), jitter=list(jitter), voxel=preset)
    model.compute()
    return model.values_array


@lru_cache(maxsize=None)
def _preset_rms(preset: str, n_tr: int, tr_s: float, jitter: tuple) -> float:
    """Average temporal SD (RMS over draws of the SD within a draw) of the unscaled preset noise."""
    variances = [np.var(_pm_noise_values(preset, n_tr, tr_s, jitter, seed)) for seed in range(N_CALIBRATION_DRAWS)]
    return float(np.sqrt(np.mean(variances)))


def draw_noise(
    n_voxels: int,
    n_runs: int,
    n_tr: int,
    tr_s: float,
    *,
    preset: str,
    tsnr: float,
    seed: int,
    jitter: Sequence[float] = DEFAULT_NOISE_JITTER,
) -> np.ndarray:
    """Independent noise for every voxel and run, rescaled to a temporal SD of ``1 / tsnr`` (fractions of the mean).

    Returns
    -------
    np.ndarray, shape (n_voxels, n_runs, n_tr)
    """
    factor = (1.0 / tsnr) / _preset_rms(preset, n_tr, float(tr_s), tuple(jitter))
    draws = np.empty((n_voxels, n_runs, n_tr))
    for voxel in range(n_voxels):
        for run in range(n_runs):
            draw_seed = np.random.SeedSequence([seed, voxel, run]).generate_state(1)[0]
            draws[voxel, run] = factor * _pm_noise_values(preset, n_tr, tr_s, jitter, draw_seed)
    return draws


def draw_voxel_noise_repeats(
    voxel: int,
    n_repeats: int,
    n_runs: int,
    n_tr: int,
    tr_s: float,
    *,
    preset: str,
    tsnr: float,
    seed: int,
    jitter: Sequence[float] = DEFAULT_NOISE_JITTER,
) -> np.ndarray:
    """``n_repeats`` independent noise realisations of one voxel (all its runs), scaled to a temporal SD of 1 / tsnr.

    Repeat 0 uses the same seeds as ``draw_noise`` (so a one-repeat run reproduces the older single-draw runs);
    repeats 1, 2, ... add the repeat number to the seed, so every (voxel, run, repeat) is an independent draw.

    Returns
    -------
    np.ndarray, shape (n_repeats, n_runs, n_tr)
    """
    factor = (1.0 / tsnr) / _preset_rms(preset, n_tr, float(tr_s), tuple(jitter))
    draws = np.empty((n_repeats, n_runs, n_tr))
    for repeat in range(n_repeats):
        for run in range(n_runs):
            entropy = [seed, voxel, run] if repeat == 0 else [seed, voxel, run, repeat]
            draw_seed = np.random.SeedSequence(entropy).generate_state(1)[0]
            draws[repeat, run] = factor * _pm_noise_values(preset, n_tr, tr_s, jitter, draw_seed)
    return draws


def add_noise(
    clean_data: np.ndarray,
    signal_scale: float,
    *,
    preset: str,
    tsnr: float,
    tr_s: float,
    seed: int,
    jitter: Sequence[float] = DEFAULT_NOISE_JITTER,
) -> tuple:
    """Scale the noiseless BOLD to fractions of the mean and add the tSNR noise.

    Parameters
    ----------
    clean_data : np.ndarray, shape (n_voxels, n_runs, n_tr)
        Noiseless BOLD in model units (``cst_ground_truth.synthesize_voxels``).
    signal_scale : float
        Fraction of the mean per model unit (``signal_scale_for_best_case``).

    Returns
    -------
    noisy_data, scaled_clean_data : np.ndarray, each (n_voxels, n_runs, n_tr)
    """
    n_voxels, n_runs, n_tr = clean_data.shape
    scaled_clean = signal_scale * clean_data
    noisy = scaled_clean + draw_noise(n_voxels, n_runs, n_tr, tr_s, preset=preset, tsnr=tsnr, seed=seed, jitter=jitter)
    return noisy, scaled_clean


def ground_truth_r2(
    scaled_clean_data: np.ndarray,
    noisy_data: np.ndarray,
    *,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
) -> float:
    """Mean R2 (Kim: 1 - SS_residual / SS_total around the data mean) of the TRUE signal against the noisy data.

    This is the calibration read-out of a noise level: how much variance the noiseless signal explains, averaged
    over voxels and runs, after the same discarding and filtering the fit uses.
    """
    clean, noisy = scaled_clean_data[..., n_discard_tr:], noisy_data[..., n_discard_tr:]
    if projection is not None:
        clean, noisy = clean @ projection.T, noisy @ projection.T
    residual_sum_sq = np.sum((noisy - clean) ** 2, axis=-1)
    total_sum_sq = np.sum((noisy - noisy.mean(axis=-1, keepdims=True)) ** 2, axis=-1)
    return float(np.mean(1.0 - residual_sum_sq / total_sum_sq))
