"""CST drive adapter: per-sequence boxcar trains -> full-run drive -> CST neural response.

Mirrors the structure of ``run_assembly.assemble_run_bold``, whose neural stage (AdapTrans) is applied once to
the whole assembled run so that carry-over between back-to-back trials is modelled. Here the CST neural stage
(``cst_temporal_block.cst_neural_response``) is applied once to the whole run for the same reason: the channel
filters ring for up to ~3.4 s (tau = 100 ms) and the ReLU and ``x ** n`` are nonlinear, so the run has to be
filtered as one signal.

Stops at the neural stage: no HRF, TR sampling or weights (a separate BOLD stage).

The per-sequence trains come from ``solver.forward_model.build_per_seq_trains`` (power-law sharpening ``alpha``,
CF row ``cf_index``, chunk margin, boxcar at 1 ms), unchanged.
"""
import logging
from typing import Optional

import numpy as np

from auditory_prf.prf_pipeline.chunk_timecourse import compute_tone_onsets_offsets, parse_tone_timing
from auditory_prf.prf_pipeline.cst_temporal_block import DEFAULT_CHANNEL_GROUPS, cst_neural_response
from auditory_prf.prf_pipeline.run_assembly_sweeps import sharpen_cf_rows
from auditory_prf.prf_pipeline.solver.forward_model import build_per_seq_trains

logger = logging.getLogger(__name__)


def isi_windows_ms(seq_id: str, time_axis_s: np.ndarray, chunk_margin_ms: float) -> list:
    """Bin ranges over which each in-trial ISI's response is averaged: the exact complement of the tone chunks.

    A tone chunk (``chunk_timecourse``) is [onset, offset + margin); the ISI window of that tone is what remains up to
    the next onset: [offset + margin, next onset), the last one running to the end of the trial. Both use the same
    half-bin tolerance, so every bin is in exactly one tone chunk or one ISI window and the tail of the tone response
    (the first ``margin`` ms after offset) is never counted in an ISI.

    Parameters
    ----------
    seq_id : str
        Sequence id with ``dur<N>ms`` / ``isi<N>ms`` tokens (decimals allowed, e.g. dur133.333ms).
    time_axis_s : np.ndarray, shape (n_bins,)
        PSTH time axis in seconds (1 ms bins).
    chunk_margin_ms : float
        The margin used for the tone chunks (ms).

    Returns
    -------
    list of (int, int)
        ``(start_bin, stop_bin)`` per tone, stop exclusive, indexing the PSTH row.

    Raises
    ------
    ValueError
        If the seq_id has no timing tokens, or a margin leaves some ISI window empty.
    """
    timing = parse_tone_timing(seq_id)
    if timing is None:
        raise ValueError(f"could not parse tone timing from {seq_id!r}")
    tone_dur_ms, isi_ms = timing
    dt_ms = (time_axis_s[1] - time_axis_s[0]) * 1000.0
    assert abs(dt_ms - 1.0) < 1e-6, f"the CST drive is at 1 ms, got a PSTH bin of {dt_ms} ms"
    time_axis_ms = time_axis_s * 1000.0
    total_dur_ms = time_axis_ms[-1] + dt_ms
    atol_ms = 0.5 * dt_ms
    onsets_ms, offsets_ms = compute_tone_onsets_offsets(tone_dur_ms, isi_ms, total_dur_ms)
    next_onsets_ms = onsets_ms + tone_dur_ms + isi_ms

    windows = []
    for offset_ms, next_onset_ms in zip(offsets_ms, next_onsets_ms):
        start_bin = int(np.searchsorted(time_axis_ms, offset_ms + chunk_margin_ms + atol_ms, side="left"))
        stop_bin = int(np.searchsorted(time_axis_ms, next_onset_ms - atol_ms, side="left"))
        if stop_bin <= start_bin:
            raise ValueError(f"chunk margin {chunk_margin_ms} ms leaves no ISI window in {seq_id!r} "
                             f"(ISI {isi_ms} ms): the margin must be shorter than the ISI")
        windows.append((start_bin, stop_bin))
    return windows


def fill_isi_boxcars(
    per_seq: dict,
    sharpened_row_by_seq: dict,
    silence_seq_id: str,
    chunk_margin_ms: float = 20.0,
) -> dict:
    """Give every in-trial ISI a boxcar at the mean sharpened rate of the response there (instead of 0).

    ``build_per_seq_trains`` makes one boxcar per tone (its mean rate) and leaves the ISIs at 0, but the cochlear
    response in an ISI is not zero (adaptation, onset/offset tails, spontaneous activity). Each ISI [offset, next
    onset) is filled with the mean of the CF row over its window (:func:`isi_windows_ms`), mirroring the tones.

    Parameters
    ----------
    per_seq : dict
        ``{seq_id: {"train": (n_samples,)}}`` from ``build_per_seq_trains`` (ISIs at 0). Not modified.
    sharpened_row_by_seq : dict
        ``{seq_id: (n_bins,)}`` sharpened rate of the chosen CF at 1 ms bins from t = 0 (``sharpen_cf_rows``);
        the same alpha and CF as ``per_seq``.
    silence_seq_id : str
        The silence sequence; its flat train is copied unchanged.
    chunk_margin_ms : float
        The tone-chunk margin used for ``per_seq`` (ms); the ISI window starts after it.

    Returns
    -------
    dict
        New ``{seq_id: {"train": (n_samples,)}}``; the tone samples are identical to ``per_seq``.
    """
    filled: dict = {}
    for seq_id, entry in per_seq.items():
        train = entry["train"].copy()
        if seq_id != silence_seq_id:
            sharpened_row = sharpened_row_by_seq[seq_id]
            time_axis_s = np.arange(sharpened_row.size) * 1e-3
            tone_dur_ms, isi_ms = parse_tone_timing(seq_id)
            onsets_ms, offsets_ms = compute_tone_onsets_offsets(tone_dur_ms, isi_ms, sharpened_row.size * 1.0)
            windows = isi_windows_ms(seq_id, time_axis_s, chunk_margin_ms)
            for offset_ms, onset_ms, (start_bin, stop_bin) in zip(offsets_ms, onsets_ms, windows):
                first_sample = max(0, min(round(offset_ms), train.size))
                last_sample = max(0, min(round(onset_ms + tone_dur_ms + isi_ms), train.size))   # same rounding as the tone boxcars
                train[first_sample:last_sample] = float(np.mean(sharpened_row[start_bin:stop_bin]))
        filled[seq_id] = {"train": train}
    return filled


def build_cst_trains(
    raw_psth_by_seq: dict,
    cf_list_hz: np.ndarray,
    cf_index: int,
    alpha: float,
    silence_seq_id: str,
    chunk_margin_ms: float = 20.0,
) -> tuple:
    """Per-sequence drive trains of the CST experiment: pooled power-law sharpening, tone boxcars, ISI boxcars.

    Newer sweep-experiment style: the power-law scale is POOLED over all CFs of all stimuli, silence included
    (``run_assembly_sweeps.sharpen_cf_rows``). The tone boxcars come from the existing ``build_per_seq_trains``
    (mean rate per tone chunk, silence flat at its mean); the ISIs are then filled by :func:`fill_isi_boxcars`.

    Parameters
    ----------
    raw_psth_by_seq : dict
        ``{seq_id: (n_cf, n_bins) spikes/s}`` at 1 ms bins from t = 0 (``run_assembly_sweeps.load_raw_psths``).
    cf_list_hz : np.ndarray, shape (n_cf,)
        CFs of the PSTH rows in Hz.
    cf_index : int
        Zero-based CF row.
    alpha : float
        Power-law sharpening exponent.
    silence_seq_id : str
        Key of the silence sequence.
    chunk_margin_ms : float
        Tone-chunk margin (ms), also the gap before each ISI window.

    Returns
    -------
    per_seq : dict
        ``{seq_id: {"train": (n_samples,)}}`` at 1 ms, ready for :func:`assemble_run_drive`.
    cf_hz : float
        CF of ``cf_index`` in Hz.
    """
    sharpened_row_by_seq = sharpen_cf_rows(raw_psth_by_seq, cf_index, alpha)
    cf_hz = float(cf_list_hz[cf_index])
    raw_sequences = {seq_id: {"time_axis_s": np.arange(row.size) * 1e-3} for seq_id, row in sharpened_row_by_seq.items()}
    one_row_population = {seq_id: row[None, :] for seq_id, row in sharpened_row_by_seq.items()}     # (1, n_bins)
    tone_trains, _ = build_per_seq_trains(raw_sequences, one_row_population, cf_index=0,
                                          cf_list_hz=np.array([cf_hz]), silence_seq_id=silence_seq_id,
                                          chunk_margin_ms=chunk_margin_ms, pref_dur_ms=None)
    per_seq = fill_isi_boxcars(tone_trains, sharpened_row_by_seq, silence_seq_id, chunk_margin_ms)
    return per_seq, cf_hz


def assemble_run_drive(
    per_seq: dict,
    run_design: list,
    total_run_dur_s: float,
    signal_dt_s: float = 1e-3,
    spont_rate: Optional[float] = None,
) -> np.ndarray:
    """Place each scheduled sequence's boxcar train at its onset in a full-run drive.

    Same placement rules as ``run_assembly.assemble_run_bold`` (checked against its ``full_train``): trains that
    overlap are summed, ``None`` / ``"null"`` entries are skipped, trains running past the run end are truncated,
    and the opening / closing blank margins are filled with ``spont_rate`` if given (else left at 0).

    Parameters
    ----------
    per_seq : dict
        ``{seq_id: {"train": np.ndarray of shape (n_train_samples,)}}`` at ``signal_dt_s`` resolution.
    run_design : list of (str or None, float)
        Ordered ``(seq_id, onset_s)`` presentations, onsets in seconds from run start.
    total_run_dur_s : float
        Full run duration in seconds.
    signal_dt_s : float
        Time resolution of the trains in seconds (1 ms).
    spont_rate : float or None
        Spontaneous rate (same units as the trains) for the blank margins before the first and after the last trial.

    Returns
    -------
    np.ndarray
        Shape (round(total_run_dur_s / signal_dt_s),), same units as the trains.
    """
    n_samples = int(round(total_run_dur_s / signal_dt_s))
    drive = np.zeros(n_samples)
    missing_seq_ids = set()
    min_onset_sample = n_samples
    max_end_sample = 0

    for seq_id, onset_s in run_design:
        if seq_id is None or seq_id == "null":
            continue
        if seq_id not in per_seq:
            missing_seq_ids.add(seq_id)
            continue
        onset_sample = int(round(onset_s / signal_dt_s))
        seq_train = per_seq[seq_id]["train"]
        end_sample = min(onset_sample + len(seq_train), n_samples)
        n_used_samples = end_sample - onset_sample
        if n_used_samples <= 0:
            logger.warning("seq_id '%s' onset %.1f s is at or past run end (%.1f s). Skipping.",
                           seq_id, onset_s, total_run_dur_s)
            continue
        if n_used_samples < len(seq_train):
            logger.warning("seq_id '%s': stimulus extends %.1f s past run end - truncated.",
                           seq_id, (len(seq_train) - n_used_samples) * signal_dt_s)
        drive[onset_sample:end_sample] += seq_train[:n_used_samples]
        min_onset_sample = min(min_onset_sample, onset_sample)
        max_end_sample = max(max_end_sample, end_sample)

    if missing_seq_ids:
        logger.warning("seq_ids in run_design but not in per_seq: %s", missing_seq_ids)
    if spont_rate is not None:
        drive[:min_onset_sample] = spont_rate
        drive[max_end_sample:n_samples] = spont_rate
    return drive


def silence_level(per_seq: dict, silence_seq_id: str) -> float:
    """Mean spontaneous rate: the value of the silence sequence's flat train.

    Every silent stretch of a run (opening blank, null slots, final silence) must sit at this one level, or the
    CST transient channels respond to the step. Pass the result as ``spont_rate`` so the blank margins match
    the silence slots (``build_per_seq_trains`` makes the silence train flat at the mean sharpened rate).

    Parameters
    ----------
    per_seq : dict
        ``{seq_id: {"train": np.ndarray}}``; must contain ``silence_seq_id``.
    silence_seq_id : str
        Key of the silence sequence.

    Returns
    -------
    float
        The constant value of the silence train (same units as the trains).

    Raises
    ------
    ValueError
        If the silence train is not flat.
    """
    silence_train = per_seq[silence_seq_id]["train"]
    if not np.all(silence_train == silence_train[0]):
        raise ValueError(f"silence train '{silence_seq_id}' is not flat: it has more than one value")
    return float(silence_train[0])


def cst_run_neural_response(
    per_seq: dict,
    run_design: list,
    total_run_dur_s: float,
    tau_ms: float,
    exponent: float,
    channel_groups: tuple = DEFAULT_CHANNEL_GROUPS,
    signal_dt_s: float = 1e-3,
    spont_rate: Optional[float] = None,
) -> np.ndarray:
    """CST neural response of one run: assemble the full-run drive, then apply the CST neural stage once.

    Parameters
    ----------
    per_seq, run_design, total_run_dur_s, signal_dt_s, spont_rate
        See :func:`assemble_run_drive`.
    tau_ms : float
        Shared channel time constant in ms (Kim: 4-100).
    exponent : float
        Compressive exponent n (Kim: 0.1-1).
    channel_groups : tuple of int
        Grouping of (sustained, on_transient, off_transient), see ``cst_temporal_block.combine_channels``.

    Returns
    -------
    np.ndarray
        Shape (n_samples, K) at 1 ms; default grouping: columns = (sustained, transient).
    """
    drive = assemble_run_drive(per_seq, run_design, total_run_dur_s, signal_dt_s, spont_rate)
    return cst_neural_response(drive, tau_ms=tau_ms, exponent=exponent, channel_groups=channel_groups)
