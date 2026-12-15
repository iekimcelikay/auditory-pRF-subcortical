"""Noiseless self-check of the CST candidate bank: bank candidates as synthetic voxels, found again by the scorer.

A voxel is built from one bank candidate (its regressors times fixed channel weights, no noise, no HRF mismatch), then
``cst_stage1_scorer.score_bank`` ranks all candidates against it. With the truth ON the grid the best candidate must be
the true one; any miss means two candidates cannot be told apart (identical or collinear regressors), which is the
information this check is for. It needs no ground-truth sampling and no noise, so no new experimental parameters.

The true channel weights are a simulation detail, not an experimental parameter: ``--true-betas`` (default 1.0 0.5,
a placeholder) only fixes the voxel's amplitude and sustained/transient mix.

Usage (from the project root; reads sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_<name>/grid_bank.npz)
    python -m auditory_prf.prf_pipeline.solver.cst_noiseless_bank_check --hrf single_gamma_peak4 --weights-mode shared --n-voxels 20
Output: noiseless_check_<weights_mode>_seed<seed>.npz and .json next to the bank (per-voxel table and summary).
"""
import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import WEIGHTS_MODES
from auditory_prf.prf_pipeline.solver.cst_stage1_scorer import score_bank
from auditory_prf.prf_pipeline.solver.highpass import highpass_projection

PARAMETER_NAMES = ("cf_index", "alpha", "tau_ms", "n")
DEFAULT_TRUE_BETAS = (1.0, 0.5)
DEFAULT_N_DISCARD_TR = 4
DEFAULT_HIGHPASS_CUTOFF_S = 128.0
TR_S = 1.3


def run_noiseless_check(
    bank: dict,
    *,
    n_voxels: int,
    seed: int,
    weights_mode: str,
    true_betas: np.ndarray,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
) -> dict:
    """Draw ``n_voxels`` bank candidates (without replacement), score the whole bank against each, compare.

    Parameters
    ----------
    bank : dict
        ``cst_grid_bank.combine_bank`` layout: ``regressors`` (n_cand, n_runs, n_tr, K) and per-candidate (n_cand,)
        arrays ``cf_index``, ``alpha``, ``tau_ms``, ``n``.
    n_voxels : int
        Number of synthetic voxels (<= n_cand).
    seed : int
        Seed of the candidate draw.
    weights_mode : {"shared", "per_run"}
    true_betas : np.ndarray, shape (K,)
        Channel weights of the synthetic voxels.
    projection, n_discard_tr
        As in ``score_bank``.

    Returns
    -------
    dict
        ``true_index``, ``best_index_pearson``, ``best_index_r2`` (n_voxels,) bank rows; ``best_pearson_r`` (n_voxels,);
        ``true``, ``recovered_pearson``, ``recovered_r2``: {parameter: (n_voxels,)};
        ``exact_match_rate_pearson``, ``exact_match_rate_r2``: {parameter: float}.
    """
    n_candidates = bank["regressors"].shape[0]
    if not 0 < n_voxels <= n_candidates:
        raise ValueError(f"n_voxels must be in [1, {n_candidates}] (distinct bank candidates), got {n_voxels}")
    true_index = np.sort(np.random.default_rng(seed).choice(n_candidates, size=n_voxels, replace=False))

    best_index_pearson, best_index_r2, best_pearson_r = [], [], []
    for index in true_index:
        data_by_run = bank["regressors"][index].astype(float) @ np.asarray(true_betas, dtype=float)    # (n_runs, n_tr)
        scores = score_bank(bank["regressors"], data_by_run, weights_mode=weights_mode, projection=projection,
                            n_discard_tr=n_discard_tr)
        best_index_pearson.append(int(np.nanargmax(scores["mean_pearson_r"])))
        best_index_r2.append(int(np.nanargmax(scores["mean_r2_cod"])))
        best_pearson_r.append(float(np.nanmax(scores["mean_pearson_r"])))

    best_index_pearson, best_index_r2 = np.array(best_index_pearson), np.array(best_index_r2)
    true = {name: np.asarray(bank[name])[true_index] for name in PARAMETER_NAMES}
    recovered_pearson = {name: np.asarray(bank[name])[best_index_pearson] for name in PARAMETER_NAMES}
    recovered_r2 = {name: np.asarray(bank[name])[best_index_r2] for name in PARAMETER_NAMES}
    return {"true_index": true_index, "best_index_pearson": best_index_pearson, "best_index_r2": best_index_r2,
            "best_pearson_r": np.array(best_pearson_r), "true": true, "recovered_pearson": recovered_pearson,
            "recovered_r2": recovered_r2,
            "exact_match_rate_pearson": {name: float(np.mean(recovered_pearson[name] == true[name]))
                                         for name in PARAMETER_NAMES},
            "exact_match_rate_r2": {name: float(np.mean(recovered_r2[name] == true[name]))
                                    for name in PARAMETER_NAMES}}


def save_result(result: dict, out_stem: Path, settings: dict, elapsed_s: float) -> None:
    """Per-voxel table (.npz) and the summary (.json), written next to the bank."""
    flat = {"true_index": result["true_index"], "best_index_pearson": result["best_index_pearson"],
            "best_index_r2": result["best_index_r2"], "best_pearson_r": result["best_pearson_r"]}
    for group in ("true", "recovered_pearson", "recovered_r2"):
        flat.update({f"{group}_{name}": values for name, values in result[group].items()})
    np.savez(out_stem.with_suffix(".npz"), **flat)
    summary = {"settings": settings, "elapsed_s": elapsed_s,
               "exact_match_rate_pearson": result["exact_match_rate_pearson"],
               "exact_match_rate_r2": result["exact_match_rate_r2"],
               "min_best_pearson_r": float(np.min(result["best_pearson_r"]))}
    out_stem.with_suffix(".json").write_text(json.dumps(summary, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> None:
    from stimuli.sweep_design_names import CST_KIM8_DESIGN_NAME, grid_dir

    parser = argparse.ArgumentParser(description="Noiseless self-check of the CST candidate bank.")
    parser.add_argument("--hrf", required=True, help="HRF preset of the bank (folder hrf_<name>)")
    parser.add_argument("--weights-mode", required=True, choices=WEIGHTS_MODES, help="no default (open with supervisor)")
    parser.add_argument("--n-voxels", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--true-betas", type=float, nargs="+", default=list(DEFAULT_TRUE_BETAS))
    parser.add_argument("--bank-dir", type=Path, default=None, help="default <grid dir of the design>/hrf_<name>")
    args = parser.parse_args(argv)

    bank_dir = args.bank_dir or Path(grid_dir(CST_KIM8_DESIGN_NAME)) / f"hrf_{args.hrf}"
    with np.load(bank_dir / "grid_bank.npz") as stored:
        bank = {key: stored[key] for key in stored.files}
    n_tr = bank["regressors"].shape[2]
    projection = highpass_projection(n_tr - DEFAULT_N_DISCARD_TR, TR_S, DEFAULT_HIGHPASS_CUTOFF_S)
    print(f"bank {bank['regressors'].shape}, {args.n_voxels} voxels, weights_mode {args.weights_mode}", flush=True)

    start_s = time.time()
    result = run_noiseless_check(bank, n_voxels=args.n_voxels, seed=args.seed, weights_mode=args.weights_mode,
                                 true_betas=np.array(args.true_betas), projection=projection,
                                 n_discard_tr=DEFAULT_N_DISCARD_TR)
    elapsed_s = time.time() - start_s
    settings = {"hrf": args.hrf, "weights_mode": args.weights_mode, "n_voxels": args.n_voxels, "seed": args.seed,
                "true_betas": args.true_betas, "n_discard_tr": DEFAULT_N_DISCARD_TR,
                "highpass_cutoff_s": DEFAULT_HIGHPASS_CUTOFF_S, "tr_s": TR_S}
    save_result(result, bank_dir / f"noiseless_check_{args.weights_mode}_seed{args.seed}", settings, elapsed_s)
    print(f"{elapsed_s:.1f} s ({elapsed_s / args.n_voxels:.1f} s per voxel)", flush=True)
    for criterion in ("pearson", "r2"):
        print(f"exact match rate ({criterion}):", result[f"exact_match_rate_{criterion}"], flush=True)


if __name__ == "__main__":
    main()
