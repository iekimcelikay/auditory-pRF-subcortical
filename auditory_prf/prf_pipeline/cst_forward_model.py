"""CST forward model over several runs: one candidate parameter set -> BOLD regressors of every run.

The candidate's per-sequence drive trains (``cst_run_assembly.build_cst_trains``: cf_index and alpha) are placed into
each run's design, the CST neural stage (tau, n) is applied once per run, and the HRF is applied at the TR
(``cst_bold_stage``). The regressors do not depend on the voxel, so one candidate's regressors can be reused for every
ground-truth voxel and the weight fit is done separately (``cst_bold_stage.fit_runs``).
"""
import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import cst_bold_regressors
from auditory_prf.prf_pipeline.cst_run_assembly import cst_run_neural_response, silence_level
from auditory_prf.prf_pipeline.cst_temporal_block import DEFAULT_CHANNEL_GROUPS


def cst_forward_runs(
    per_seq: dict,
    run_designs: list,
    total_run_dur_s: float,
    tau_ms: float,
    exponent: float,
    hrf_kernel: np.ndarray,
    tr_s: float,
    silence_seq_id: str,
    channel_groups: tuple = DEFAULT_CHANNEL_GROUPS,
    signal_dt_s: float = 1e-3,
) -> np.ndarray:
    """BOLD regressors of one candidate for every run.

    Parameters
    ----------
    per_seq : dict
        ``{seq_id: {"train": (n_samples,)}}`` of this candidate's cf_index and alpha (``build_cst_trains``).
    run_designs : list of list of (str, float)
        One ``(seq_id, onset_s)`` schedule per run (``cst_run_design.generate_cst_run_design``).
    total_run_dur_s : float
        Run length in seconds (the same for every run).
    tau_ms, exponent : float
        CST time constant (ms) and compressive exponent n.
    hrf_kernel : np.ndarray
        HRF sampled at ``signal_dt_s``.
    tr_s : float
        Repetition time in seconds.
    silence_seq_id : str
        Key of the silence sequence; its mean level fills the blank margins.
    channel_groups : tuple of int
        Channel grouping of the CST stage (default sustained, transient).
    signal_dt_s : float
        Drive resolution in seconds (1 ms).

    Returns
    -------
    np.ndarray, shape (n_runs, n_tr, K)
        K = number of channel groups; n_tr = 504 for a 655.2 s run at TR 1.3 s.
    """
    margin_level = silence_level(per_seq, silence_seq_id)
    regressors_by_run = []
    for run_design in run_designs:
        neural = cst_run_neural_response(per_seq, run_design, total_run_dur_s, tau_ms, exponent,
                                         channel_groups=channel_groups, signal_dt_s=signal_dt_s,
                                         spont_rate=margin_level)
        regressors_by_run.append(cst_bold_regressors(neural, hrf_kernel, tr_s=tr_s, signal_dt_s=signal_dt_s))
    return np.array(regressors_by_run)
