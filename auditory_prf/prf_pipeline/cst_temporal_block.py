"""CST temporal block (Kim et al. 2024, J Neurosci): sustained / on-transient / off-transient channels.

Port of Kim's ``tch_irfs.m`` (Watson 1986 formulation) and the normalisation in
``createTemporalIRFs_sustained_transient.m``, checked sample by sample against Kim's MATLAB
output (tests/test_cst_temporal_block.py, reference files from tests/matlab_verify_cst_irfs.m).

The block works on a 1 ms grid (author's decision 2026-12-02; Kim's own default in his
``getTemporalParams.m`` is also 1000 Hz).
"""
import numpy as np
from scipy.special import gamma

CHANNEL_NAMES = ("sustained", "on_transient", "off_transient")
SUPPORTED_FS_HZ = 1000.0
CLIP_FRACTION_OF_PEAK = 1.0 / 1000.0   # Kim clips trailing samples below max|irf| / 1000
TRANSIENT_LOBE_AREA = 0.5              # Kim's ``scf``: area of each positive / negative transient lobe
DEFAULT_CHANNEL_GROUPS = (1, 2, 2)     # Kim's combineNeuralChan: sustained alone; on + off summed


def _gamma_filter_ms(time_ms: np.ndarray, tau_ms: float, n_stages: int) -> np.ndarray:
    """Gamma impulse response ``(t/tau)^(n-1) exp(-t/tau) / (tau Gamma(n))`` of an n-stage filter.

    Parameters
    ----------
    time_ms : np.ndarray
        Sample times in ms, shape (n_samples,).
    tau_ms : float
        Time constant of each stage, in ms.
    n_stages : int
        Number of stages (Kim: 9 excitatory, 10 inhibitory).

    Returns
    -------
    np.ndarray
        Filter values, shape (n_samples,).
    """
    return (1.0 / (tau_ms * gamma(n_stages))) * (time_ms / tau_ms) ** (n_stages - 1) * np.exp(-time_ms / tau_ms)


def _clip_trailing_near_zero(irf: np.ndarray) -> np.ndarray:
    """Drop trailing samples whose magnitude is below ``max|irf| / 1000`` (Kim, for efficiency).

    Parameters
    ----------
    irf : np.ndarray
        Impulse response, shape (n_samples,).

    Returns
    -------
    np.ndarray
        Clipped impulse response, shape (n_clipped,), ending at the last sample at or above the threshold.
    """
    threshold = np.max(np.abs(irf)) * CLIP_FRACTION_OF_PEAK
    last_kept_index = np.nonzero(np.abs(irf) >= threshold)[0][-1]
    return irf[: last_kept_index + 1]


def build_cst_irfs(
    tau_ms: float = 4.93,
    n1: int = 9,
    n2: int = 10,
    kappa: float = 1.33,
    fs_hz: float = SUPPORTED_FS_HZ,
) -> np.ndarray:
    """Sustained, on-transient and off-transient IRFs of the CST model, sharing one ``tau``.

    Sustained is the n1-stage gamma ``f1`` (area 1). The transient IRF is ``f1 - f2`` with ``f2``
    an n2-stage gamma of time constant ``kappa * tau``; its positive and negative lobes are each
    scaled to area 0.5, and the off-transient is the negative of the on-transient.

    Parameters
    ----------
    tau_ms : float
        Time constant of the excitatory stages, in ms (Kim's search range: 4-100; default 4.93).
    n1, n2 : int
        Number of excitatory / inhibitory stages (Kim: 9, 10).
    kappa : float
        Ratio of inhibitory to excitatory time constant (Kim: 1.33).
    fs_hz : float
        Sampling rate of the IRFs. Only 1000 Hz (1 ms) is supported.

    Returns
    -------
    np.ndarray
        Shape (n_samples, 3), columns = (sustained, on_transient, off_transient), 1 sample = 1 ms,
        zero-padded to the longest channel.
    """
    if fs_hz != SUPPORTED_FS_HZ:
        raise ValueError(f"only fs_hz={SUPPORTED_FS_HZ:g} (1 ms grid) is ported; got {fs_hz:g}")

    # Kim builds each IRF on 0 .. tau * 1000 ms (a long grid), then clips the near-zero tail.
    n_grid_samples = int(np.floor(tau_ms * 1000.0 + 1e-9)) + 1
    time_ms = np.arange(n_grid_samples, dtype=float)
    excitatory = _gamma_filter_ms(time_ms, tau_ms, n1)
    inhibitory = _gamma_filter_ms(time_ms, kappa * tau_ms, n2)

    sustained_irf = _clip_trailing_near_zero(excitatory)
    transient_irf = _clip_trailing_near_zero(excitatory - inhibitory)

    sustained_irf = sustained_irf / np.sum(sustained_irf)
    positive_lobe = transient_irf >= 0
    on_transient_irf = np.empty_like(transient_irf)
    on_transient_irf[positive_lobe] = (
        TRANSIENT_LOBE_AREA * transient_irf[positive_lobe] / np.sum(transient_irf[positive_lobe]))
    on_transient_irf[~positive_lobe] = (
        TRANSIENT_LOBE_AREA * transient_irf[~positive_lobe] / np.sum(np.abs(transient_irf[~positive_lobe])))

    irfs = np.zeros((max(sustained_irf.size, on_transient_irf.size), len(CHANNEL_NAMES)))
    irfs[: sustained_irf.size, 0] = sustained_irf
    irfs[: on_transient_irf.size, 1] = on_transient_irf
    irfs[: on_transient_irf.size, 2] = -on_transient_irf
    return irfs


def cst_channel_responses(drive: np.ndarray, irfs: np.ndarray) -> np.ndarray:
    """Linear response of each CST channel to a drive: causal convolution cut to the drive length.

    Same as Kim's ``convCutn``: full convolution, first ``n_samples`` samples kept, no delay
    compensation (the response at sample k depends on drive samples 0..k only).

    Parameters
    ----------
    drive : np.ndarray
        Input signal on the 1 ms grid, shape (n_samples,).
    irfs : np.ndarray
        Channel impulse responses from :func:`build_cst_irfs`, shape (n_irf_samples, 3).

    Returns
    -------
    np.ndarray
        Shape (n_samples, 3), columns = (sustained, on_transient, off_transient), same units as ``drive``.
    """
    assert drive.ndim == 1, f"drive must be 1-D (n_samples,), got shape {drive.shape}"
    assert irfs.ndim == 2 and irfs.shape[1] == len(CHANNEL_NAMES), f"irfs must be (n, 3), got {irfs.shape}"
    n_samples = drive.size
    return np.stack([np.convolve(drive, irfs[:, channel])[:n_samples] for channel in range(irfs.shape[1])], axis=1)


def apply_relu(channel_responses: np.ndarray) -> np.ndarray:
    """Rectify: keep values above zero, set everything else to zero (Kim's ``relu``, slope 1, threshold 0).

    Parameters
    ----------
    channel_responses : np.ndarray
        Linear channel responses, shape (n_samples, 3).

    Returns
    -------
    np.ndarray
        Same shape and units, with all values <= 0 replaced by 0.
    """
    return np.where(channel_responses > 0.0, channel_responses, 0.0)


def apply_exponent(rectified_responses: np.ndarray, exponent: float) -> np.ndarray:
    """Compressive power law ``x ** exponent`` (Kim's ``staticExpComp``), applied after the ReLU.

    Parameters
    ----------
    rectified_responses : np.ndarray
        Non-negative channel responses from :func:`apply_relu`, shape (n_samples, 3).
    exponent : float
        Compressive exponent n, positive (Kim: 0.1 <= n <= 1; n < 1 compresses, n = 1 is linear).

    Returns
    -------
    np.ndarray
        Same shape as the input, same channel order.
    """
    if np.any(rectified_responses < 0.0):
        raise ValueError("rectified_responses must be non-negative: apply the ReLU before the exponent")
    if exponent <= 0.0:
        raise ValueError(f"exponent must be positive, got {exponent:g}")
    return rectified_responses ** exponent


def combine_channels(
    compressed_responses: np.ndarray,
    channel_groups: tuple = DEFAULT_CHANNEL_GROUPS,
) -> np.ndarray:
    """Sum the channels that share a group number (Kim's ``combineNeuralChan``).

    The default ``(1, 2, 2)`` keeps the sustained channel and sums the on- and off-transient
    channels into one transient channel. ``(1, 2, 3)`` keeps all three channels separate.

    Parameters
    ----------
    compressed_responses : np.ndarray
        Channel responses after the ReLU and the exponent, shape (n_samples, 3), columns =
        (sustained, on_transient, off_transient).
    channel_groups : tuple of int
        One group number per channel, numbered 1..K without gaps, e.g. ``(1, 2, 2)``.

    Returns
    -------
    np.ndarray
        Shape (n_samples, K), one column per group in group order (group 1 first).
    """
    n_channels = compressed_responses.shape[1]
    group_numbers = np.asarray(channel_groups)
    n_groups = len(set(channel_groups))
    if group_numbers.size != n_channels or set(channel_groups) != set(range(1, n_groups + 1)):
        raise ValueError(
            f"channel_groups must give one group number per channel ({n_channels}), numbered 1..K "
            f"without gaps, got {tuple(channel_groups)}")
    return np.stack(
        [compressed_responses[:, group_numbers == group].sum(axis=1) for group in range(1, n_groups + 1)], axis=1)


def cst_neural_response(
    drive: np.ndarray,
    tau_ms: float,
    exponent: float,
    channel_groups: tuple = DEFAULT_CHANNEL_GROUPS,
) -> np.ndarray:
    """Neural stage of the CST model: drive -> channel filters -> ReLU -> x**n -> channel grouping.

    Stops before the BOLD stage: no HRF, no sampling at the TR and no linear weights (``b_sus``,
    ``b_tran``); those are applied to this output separately.

    Parameters
    ----------
    drive : np.ndarray
        Input signal on the 1 ms grid, shape (n_samples,).
    tau_ms : float
        Shared time constant of the channels, in ms (Kim's range: 4-100).
    exponent : float
        Compressive exponent n (Kim: 0.1 <= n <= 1).
    channel_groups : tuple of int
        Grouping of (sustained, on_transient, off_transient), see :func:`combine_channels`.
        Default ``(1, 2, 2)``: sustained and (on + off) transient.

    Returns
    -------
    np.ndarray
        Shape (n_samples, K), 1 sample = 1 ms, one column per channel group in group order.
        Default grouping: columns = (sustained, transient). Same units as ``drive`` raised to ``exponent``.
    """
    channel_responses = cst_channel_responses(drive, build_cst_irfs(tau_ms=tau_ms))
    compressed_responses = apply_exponent(apply_relu(channel_responses), exponent)
    return combine_channels(compressed_responses, channel_groups)
