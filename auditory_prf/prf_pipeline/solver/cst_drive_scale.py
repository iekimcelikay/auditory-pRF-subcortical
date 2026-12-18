"""Drive normalisation of the CST recovery (decided 2026-12-18, "use that"): put the drive on Kim's 0-1 scale.

Kim's drive is a binary stimulus times a unit-height Gaussian, so it lies in [0, 1]; ours is the cochlear rate in
spikes/s (tens to hundreds). The CST power law is not scale-free, (c x)^n = c^n x^n, so with a rate-scaled drive the
exponent ``n`` also changes the OVERALL HEIGHT of a voxel's response (100^n: 1.6 at n = 0.1, 100 at n = 1) and, with the
true weights fixed at 1 (Kim), the small-n voxels drown in the noise.

Normalisation: divide the drive by K(alpha), the largest drive value (tone boxcars, ISI boxcars and silence level) over
ALL CF rows and ALL stimuli at that alpha. The strongest drive then equals 1, outer CF rows stay weak, and the relative
amplitudes between tones are unchanged.

Because the linear filters and the ReLU are positively homogeneous and the power law gives c**n, dividing the drive by K
multiplies every CST output (both channels, the regressors after the HRF) by exactly K**(-n). So the existing bank
needs no re-run: the scores of the stage-1 fit are unchanged (a constant per candidate is absorbed by the free weights),
and only the SIMULATED data and the best-case amplitude (the global signal scale) are rescaled by this factor.
"""
from typing import Sequence

import numpy as np

from auditory_prf.prf_pipeline.cst_run_assembly import build_cst_trains


def drive_peak(per_seq: dict) -> float:
    """Largest drive value of a set of per-sequence trains (``build_cst_trains`` output), in spikes/s."""
    return max(float(np.max(seq["train"])) for seq in per_seq.values())


def drive_peak_by_alpha(
    raw_psth_by_seq: dict,
    cf_list_hz: np.ndarray,
    alphas: Sequence[float],
    silence_seq_id: str,
    chunk_margin_ms: float = 20.0,
) -> np.ndarray:
    """K(alpha): for each alpha the largest drive value over every CF row and every stimulus (spikes/s).

    Parameters
    ----------
    raw_psth_by_seq : dict
        ``{seq_id: (n_cf, n_bins) spikes/s}`` (``run_assembly_sweeps.load_raw_psths``).
    cf_list_hz : np.ndarray, shape (n_cf,)
    alphas : sequence of float
        Sharpening exponents to evaluate.
    silence_seq_id : str
    chunk_margin_ms : float
        Tone-chunk margin of the drive (the same value as the bank).

    Returns
    -------
    np.ndarray, shape (n_alpha,)
    """
    return np.array([max(drive_peak(build_cst_trains(raw_psth_by_seq, cf_list_hz, cf_index, alpha, silence_seq_id,
                                                      chunk_margin_ms)[0]) for cf_index in range(len(cf_list_hz)))
                     for alpha in alphas])


def interpolate_drive_peak(alpha: np.ndarray, alpha_grid: np.ndarray, peak_grid: np.ndarray) -> np.ndarray:
    """K at arbitrary alpha: linear interpolation of log K between the grid points (exact on the grid).

    Parameters
    ----------
    alpha : np.ndarray, shape (n,)
    alpha_grid : np.ndarray, shape (n_grid,), ascending
    peak_grid : np.ndarray, shape (n_grid,), positive
    """
    return np.exp(np.interp(alpha, alpha_grid, np.log(peak_grid)))
