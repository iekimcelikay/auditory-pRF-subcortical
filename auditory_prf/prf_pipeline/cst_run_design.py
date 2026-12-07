"""Run design of the CST experiment (cst_kim8_toneclouds): which trial sits in which 20 s slot.

Layout (spec 2026-12-01, section 5): an opening blank of 4 TR, then back-to-back 20 s slots (the 24 active trials
and 7 nulls in a seeded random order), then a final silence of exactly 30 s, so the run always ends with silence.
With TR = 1.3 s: 5.2 + 31 x 20 + 30 = 655.2 s = 504 TR.

Nulls and the final silence are the silence sequence itself (not ``None``), so that
``cst_run_assembly.assemble_run_drive`` places a flat spontaneous-level train there. The final silence is one 20 s
silence slot; the remaining 10 s are the blank margin after the last slot, filled by ``assemble_run_drive`` with
``spont_rate``. The old ``run_assembly.generate_run_design`` is left untouched (it shuffles nulls with the trials and
cannot force a final silence).
"""
from typing import Optional, Sequence

import numpy as np

DEFAULT_TR_S = 1.3
DEFAULT_OPENING_BLANK_TR = 4
DEFAULT_SLOT_DUR_S = 20.0
DEFAULT_N_NULL_SLOTS = 7
DEFAULT_FINAL_SILENCE_S = 30.0


def generate_cst_run_design(
    active_seq_ids: Sequence[str],
    silence_seq_id: str,
    n_null_slots: int = DEFAULT_N_NULL_SLOTS,
    tr_s: float = DEFAULT_TR_S,
    opening_blank_tr: int = DEFAULT_OPENING_BLANK_TR,
    slot_dur_s: float = DEFAULT_SLOT_DUR_S,
    final_silence_s: float = DEFAULT_FINAL_SILENCE_S,
    seed: Optional[int] = None,
) -> tuple:
    """One run: shuffled active and null slots after an opening blank, then a final silence.

    Parameters
    ----------
    active_seq_ids : sequence of str
        The active trials, each placed once (24 for this design).
    silence_seq_id : str
        Silence sequence id, used for the null slots and the final silence slot.
    n_null_slots : int
        Null slots shuffled in among the active trials (7).
    tr_s : float
        Repetition time in seconds (1.3).
    opening_blank_tr : int
        Opening blank length in TR (4, i.e. 5.2 s).
    slot_dur_s : float
        Length of every slot in seconds (20).
    final_silence_s : float
        Length of the final silence in seconds (30), counted from the onset of the last slot.
    seed : int or None
        Seed of the shuffle; the same seed gives the same order.

    Returns
    -------
    run_design : list of (str, float)
        ``(seq_id, onset_s)`` per slot, in time order, ready for ``assemble_run_drive``; the last entry is the final
        silence. Length ``len(active_seq_ids) + n_null_slots + 1``.
    total_run_dur_s : float
        Run length in seconds (655.2 for the defaults).

    Raises
    ------
    ValueError
        If the run is not a whole number of TRs.
    """
    opening_blank_s = opening_blank_tr * tr_s
    n_shuffled_slots = len(active_seq_ids) + n_null_slots
    total_run_dur_s = opening_blank_s + n_shuffled_slots * slot_dur_s + final_silence_s
    n_tr = total_run_dur_s / tr_s
    if abs(n_tr - round(n_tr)) > 1e-6:
        raise ValueError(f"run of {total_run_dur_s:.3f} s is {n_tr:.3f} TR of {tr_s} s; it must be a whole number of TRs")

    slot_seq_ids = list(active_seq_ids) + [silence_seq_id] * n_null_slots
    np.random.default_rng(seed).shuffle(slot_seq_ids)
    slot_seq_ids.append(silence_seq_id)                                  # the run ends with the final silence
    run_design = [(seq_id, opening_blank_s + slot * slot_dur_s) for slot, seq_id in enumerate(slot_seq_ids)]
    return run_design, total_run_dur_s
