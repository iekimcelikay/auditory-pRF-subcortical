"""Stage-1 recovery of the CST model: score ground-truth voxels against the bank, report Kim's metrics.

Voxels come from ``cst_ground_truth`` (parameters drawn continuously, noiseless BOLD = channel sum, true weights 1, 1);
the bank (``cst_grid_bank``) is filtered once (``cst_stage1_scorer.prepare_bank``) and every voxel is scored against all
candidates. The estimate of a voxel is the best candidate by Pearson r and, separately, by Kim's R2 (no criterion is
chosen for the caller). Because the truth is continuous and the grid is not, the stage-1 error here is the GRID error
that stage 2 has to remove.

Metrics (Kim 2024, per parameter): median absolute percentage error and Pearson r between estimate and truth. The CF
parameter is scored as ``cf_hz`` (the CF row's frequency), the other three as they are. Kim's outlier exclusion
(beyond the 90th percentile) was only for his violin plots and is not applied. Noise is not part of this module.

Usage (from the project root, needs the bank and the combined cochlear results; see
slurm_scripts/batch_cst_stage1_recovery.slurm)
    python -m auditory_prf.prf_pipeline.solver.cst_stage1_recovery --hrf single_gamma_peak4 --weights-mode shared \
        --n-voxels 300 --workers 8
Output next to the bank: stage1_recovery_<weights_mode>_seed<seed>.npz (ground truth data + per-voxel table) and .json.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import WEIGHTS_MODES
from auditory_prf.prf_pipeline.solver import cst_noise
from auditory_prf.prf_pipeline.solver.cst_stage1_scorer import prepare_bank, score_prepared

METRIC_PARAMETERS = ("cf_hz", "alpha", "tau_ms", "n")
DEFAULT_N_VOXELS = 300                    # Kim: 300 pRFs per model
DEFAULT_N_DISCARD_TR = 4
DEFAULT_HIGHPASS_CUTOFF_S = 128.0
TR_S = 1.3


def median_abs_percentage_error(true_values: np.ndarray, estimates: np.ndarray) -> float:
    """Median over voxels of ``100 * |estimate - true| / |true|``."""
    return float(np.median(100.0 * np.abs(estimates - true_values) / np.abs(true_values)))


def recovery_metrics(true: dict, recovered: dict) -> dict:
    """Kim's per-parameter metrics: ``{parameter: {median_abs_percentage_error, pearson_r}}`` (arrays (n_voxels,))."""
    return {name: {"median_abs_percentage_error": median_abs_percentage_error(true[name], recovered[name]),
                   "pearson_r": float(np.corrcoef(true[name], recovered[name])[0, 1])
                   if np.ptp(recovered[name]) > 0 and np.ptp(true[name]) > 0 else float("nan")}
            for name in true}


def run_stage1_recovery(
    bank: dict,
    data: np.ndarray,
    true_params: dict,
    cf_list_hz: np.ndarray,
    *,
    weights_mode: str,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
) -> dict:
    """Score every voxel against the whole bank and compare the best candidate with the truth.

    Parameters
    ----------
    bank : dict
        ``cst_grid_bank.combine_bank`` layout (``regressors`` and per-candidate ``cf_hz``, ``alpha``, ``tau_ms``, ``n``).
    data : np.ndarray, shape (n_voxels, n_runs, n_tr)
        Voxel BOLD (noiseless here, or with noise added later).
    true_params : dict
        ``cf_index``, ``alpha``, ``tau_ms``, ``n``, each (n_voxels,) (``cst_ground_truth.draw_ground_truth_params``).
    cf_list_hz : np.ndarray, shape (n_cf,)
        Frequency of every CF row, to turn the true ``cf_index`` into ``cf_hz``.
    weights_mode : {"shared", "per_run"}
    projection, n_discard_tr
        As in ``cst_stage1_scorer``.

    Returns
    -------
    dict
        ``best_index_pearson``, ``best_index_r2`` (n_voxels,) bank rows; ``best_pearson_r`` (n_voxels,); ``true`` and
        ``recovered_pearson`` / ``recovered_r2``: {parameter: (n_voxels,)} for the four ``METRIC_PARAMETERS``;
        ``metrics_pearson`` / ``metrics_r2``: ``recovery_metrics`` per selection criterion.
    """
    n_voxels = data.shape[0]
    if any(len(values) != n_voxels for values in true_params.values()):
        raise ValueError(f"n_voxels mismatch: data has {n_voxels} rows, parameters have "
                         f"{ {name: len(values) for name, values in true_params.items()} }")
    prepared = prepare_bank(bank["regressors"], projection=projection, n_discard_tr=n_discard_tr)
    best_pearson, best_r2, best_r = [], [], []
    for voxel_data in data:
        scores = score_prepared(prepared, voxel_data, weights_mode=weights_mode)
        best_pearson.append(int(np.nanargmax(scores["mean_pearson_r"])))
        best_r2.append(int(np.nanargmax(scores["mean_r2_cod"])))
        best_r.append(float(np.nanmax(scores["mean_pearson_r"])))
    best_pearson, best_r2 = np.array(best_pearson), np.array(best_r2)

    true = {"cf_hz": np.asarray(cf_list_hz, dtype=float)[np.asarray(true_params["cf_index"], dtype=int)],
            **{name: np.asarray(true_params[name], dtype=float) for name in ("alpha", "tau_ms", "n")}}
    recovered_pearson = {name: np.asarray(bank[name])[best_pearson] for name in METRIC_PARAMETERS}
    recovered_r2 = {name: np.asarray(bank[name])[best_r2] for name in METRIC_PARAMETERS}
    return {"best_index_pearson": best_pearson, "best_index_r2": best_r2, "best_pearson_r": np.array(best_r),
            "true": true, "recovered_pearson": recovered_pearson, "recovered_r2": recovered_r2,
            "metrics_pearson": recovery_metrics(true, recovered_pearson),
            "metrics_r2": recovery_metrics(true, recovered_r2)}


def save_result(result: dict, out_stem: Path, settings: dict, elapsed_s: float) -> None:
    """Per-voxel table (.npz) and the summary (.json), written next to the bank."""
    flat = {"best_index_pearson": result["best_index_pearson"], "best_index_r2": result["best_index_r2"],
            "best_pearson_r": result["best_pearson_r"]}
    for group in ("true", "recovered_pearson", "recovered_r2"):
        flat.update({f"{group}_{name}": values for name, values in result[group].items()})
    np.savez(out_stem.with_suffix(".npz"), **flat)
    summary = {"settings": settings, "elapsed_s": elapsed_s, "metrics_pearson": result["metrics_pearson"],
               "metrics_r2": result["metrics_r2"],
               "median_best_pearson_r": float(np.median(result["best_pearson_r"]))}
    out_stem.with_suffix(".json").write_text(json.dumps(summary, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> None:
    from auditory_prf.prf_pipeline.run_assembly_sweeps import load_raw_psths
    from auditory_prf.prf_pipeline.solver import cst_grid_bank as grid_bank
    from auditory_prf.prf_pipeline.solver import cst_ground_truth as ground_truth
    from auditory_prf.prf_pipeline.solver.highpass import highpass_projection
    from stimuli.sweep_design_names import CST_KIM8_DESIGN_NAME, combined_dir, grid_dir

    parser = argparse.ArgumentParser(description="Stage-1 recovery of continuously drawn CST ground-truth voxels.")
    parser.add_argument("--hrf", required=True, help="HRF preset of the bank (folder hrf_<name>)")
    parser.add_argument("--weights-mode", required=True, choices=WEIGHTS_MODES, help="no default (open with supervisor)")
    parser.add_argument("--n-voxels", type=int, default=DEFAULT_N_VOXELS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="processes for the voxel synthesis")
    parser.add_argument("--tsnr", type=float, default=None, help="temporal SNR of each run (20 = main level); "
                                                                 "omit for no noise")
    parser.add_argument("--noise-preset", default=cst_noise.DEFAULT_PRESET, choices=["low", "mid", "high"],
                        help="PmNoise composition rescaled to the tSNR (assistant's default: mid)")
    parser.add_argument("--bank-dir", type=Path, default=None, help="default <grid dir of the design>/hrf_<name>")
    parser.add_argument("--results-dir", type=Path, default=Path(combined_dir(CST_KIM8_DESIGN_NAME)))
    args = parser.parse_args(argv)

    bank_dir = args.bank_dir or Path(grid_dir(CST_KIM8_DESIGN_NAME)) / f"hrf_{args.hrf}"
    with np.load(bank_dir / "grid_bank.npz") as stored:
        bank = {key: stored[key] for key in stored.files}
    raw_psth_by_seq, cf_list_hz = load_raw_psths(args.results_dir)
    context = grid_bank.make_context(raw_psth_by_seq, cf_list_hz, grid_bank.SILENCE_SEQ_ID, args.hrf,
                                     n_runs=bank["regressors"].shape[1])
    all_cf_indices = np.arange(len(cf_list_hz))               # ALL CF rows, uniform (user, 2026-12-15): no band restriction
    print(f"bank {bank['regressors'].shape}, {args.n_voxels} voxels, CF rows 0-{len(cf_list_hz) - 1} "
          f"({cf_list_hz.min():.0f}-{cf_list_hz.max():.0f} Hz), weights_mode {args.weights_mode}", flush=True)

    out_stem = bank_dir / f"stage1_recovery_{args.weights_mode}_seed{args.seed}"
    params = ground_truth.draw_ground_truth_params(args.n_voxels, args.seed, all_cf_indices)
    start_s = time.time()
    data = ground_truth.synthesize_voxels(context, params, out_path=bank_dir / f"ground_truth_seed{args.seed}.npz",
                                          workers=args.workers)
    synthesis_s = time.time() - start_s
    print(f"synthesised {args.n_voxels} voxels in {synthesis_s:.0f} s", flush=True)

    n_tr = bank["regressors"].shape[2]
    projection = highpass_projection(n_tr - DEFAULT_N_DISCARD_TR, TR_S, DEFAULT_HIGHPASS_CUTOFF_S)
    noise_settings = {"noise": "none"}
    if args.tsnr is not None:                           # additive tSNR noise, repo convention (cst_noise.py docstring)
        best_case = cst_noise.cst_best_case_peak_to_peak(bank["regressors"], ground_truth.TRUE_BETAS,
                                                         n_discard_tr=DEFAULT_N_DISCARD_TR)
        signal_scale = cst_noise.signal_scale_for_best_case(best_case)
        data, scaled_clean = cst_noise.add_noise(data, signal_scale, preset=args.noise_preset, tsnr=args.tsnr,
                                                 tr_s=TR_S, seed=args.seed)
        r2_of_truth = cst_noise.ground_truth_r2(scaled_clean, data, projection=projection,
                                                n_discard_tr=DEFAULT_N_DISCARD_TR)
        noise_settings = {"noise": "tsnr", "tsnr": args.tsnr, "noise_preset": args.noise_preset,
                          "best_case_peak_to_peak": best_case, "signal_scale": signal_scale,
                          "mean_r2_of_ground_truth": r2_of_truth}
        out_stem = bank_dir / f"stage1_recovery_{args.weights_mode}_seed{args.seed}_tsnr{args.tsnr:g}"
        print(f"noise: tSNR {args.tsnr:g}, preset {args.noise_preset}, best-case p2p {best_case:.4g}, "
              f"signal scale {signal_scale:.3g}, mean R2 of the true signal {r2_of_truth:.3f}", flush=True)
    start_s = time.time()
    result = run_stage1_recovery(bank, data, params, cf_list_hz, weights_mode=args.weights_mode,
                                 projection=projection, n_discard_tr=DEFAULT_N_DISCARD_TR)
    scoring_s = time.time() - start_s
    settings = {"hrf": args.hrf, "weights_mode": args.weights_mode, "n_voxels": args.n_voxels, "seed": args.seed,
                "true_betas": list(ground_truth.TRUE_BETAS), "n_discard_tr": DEFAULT_N_DISCARD_TR,
                "highpass_cutoff_s": DEFAULT_HIGHPASS_CUTOFF_S, "tr_s": TR_S, **noise_settings,
                "synthesis_s": synthesis_s}
    save_result(result, out_stem, settings, scoring_s)
    print(f"scored in {scoring_s:.0f} s", flush=True)
    for criterion in ("pearson", "r2"):
        print(f"metrics ({criterion}):", json.dumps(result[f"metrics_{criterion}"]), flush=True)


if __name__ == "__main__":
    main()
