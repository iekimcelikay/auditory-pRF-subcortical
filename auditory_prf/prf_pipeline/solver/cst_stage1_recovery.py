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
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline.cst_bold_stage import WEIGHTS_MODES
from auditory_prf.prf_pipeline.solver import cst_noise
from auditory_prf.prf_pipeline.solver.cst_stage1_scorer import prepare_bank, score_prepared, score_prepared_batch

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


_REPEAT_CONTEXT: dict = {}


def _score_voxel_repeats(voxel: int) -> tuple:
    """Worker task: noise draws of one voxel scored against the whole bank.

    Returns (best_index_pearson (R,), best_index_r2 (R,), best_pearson_r (R,), mean R2 of the true signal)."""
    context = _REPEAT_CONTEXT
    clean = context["scaled_clean_data"][voxel]                                                  # (n_runs, n_tr)
    noise = context["noise"]
    draws = cst_noise.draw_voxel_noise_repeats(voxel, context["n_repeats"], clean.shape[0], clean.shape[1],
                                               noise["tr_s"], preset=noise["preset"], tsnr=noise["tsnr"],
                                               seed=noise["seed"])
    noisy = clean[None] + draws                                                                  # (R, n_runs, n_tr)
    scores = score_prepared_batch(context["prepared"], noisy, weights_mode=context["weights_mode"])
    r2_of_truth = cst_noise.ground_truth_r2(np.broadcast_to(clean, noisy.shape), noisy,
                                            projection=context["projection"], n_discard_tr=context["n_discard_tr"])
    return (np.nanargmax(scores["mean_pearson_r"], axis=1), np.nanargmax(scores["mean_r2_cod"], axis=1),
            np.nanmax(scores["mean_pearson_r"], axis=1), r2_of_truth)


def run_stage1_repeats(
    bank: dict,
    scaled_clean_data: np.ndarray,
    true_params: dict,
    cf_list_hz: np.ndarray,
    *,
    weights_mode: str,
    noise: dict,
    n_repeats: int,
    projection: Optional[np.ndarray] = None,
    n_discard_tr: int = 0,
    workers: int = 1,
) -> dict:
    """Stage-1 recovery with many noise draws per voxel (the AdapTrans "N repeats per voxel").

    Every voxel is synthesised once (``scaled_clean_data``, already in fractions of the mean); each of its
    ``n_repeats`` noise draws is scored against the whole bank in one batched pass, and the best candidate of each
    draw is the estimate. The Kim metrics pool all voxel-draw pairs.

    Parameters
    ----------
    bank, true_params, cf_list_hz, weights_mode, projection, n_discard_tr
        As in ``run_stage1_recovery``.
    scaled_clean_data : np.ndarray, shape (n_voxels, n_runs, n_tr)
        Noiseless BOLD times the global signal scale (``cst_noise.add_noise`` returns it).
    noise : dict
        ``preset``, ``tsnr``, ``tr_s``, ``seed`` for ``cst_noise.draw_voxel_noise_repeats``.
    n_repeats : int
        Noise draws per voxel.
    workers : int
        Processes (one voxel at a time each); the result does not depend on it.

    Returns
    -------
    dict
        ``best_index_pearson``, ``best_index_r2``, ``best_pearson_r`` (n_voxels, n_repeats); ``true``
        {parameter: (n_voxels,)}; ``recovered_pearson`` / ``recovered_r2`` {parameter: (n_voxels, n_repeats)};
        ``metrics_pearson`` / ``metrics_r2`` (pooled over voxel-draw pairs); ``mean_r2_of_ground_truth`` (the
        calibration read-out, mean over voxels, runs and draws); ``n_repeats``.
    """
    n_voxels = scaled_clean_data.shape[0]
    if any(len(values) != n_voxels for values in true_params.values()):
        raise ValueError(f"n_voxels mismatch: data has {n_voxels} rows, parameters have "
                         f"{ {name: len(values) for name, values in true_params.items()} }")
    _REPEAT_CONTEXT.clear()
    _REPEAT_CONTEXT.update({"prepared": prepare_bank(bank["regressors"], projection=projection,
                                                      n_discard_tr=n_discard_tr),
                            "scaled_clean_data": scaled_clean_data, "noise": noise, "n_repeats": n_repeats,
                            "weights_mode": weights_mode, "projection": projection, "n_discard_tr": n_discard_tr})
    if workers <= 1:
        outputs = [_score_voxel_repeats(voxel) for voxel in range(n_voxels)]
    else:
        with Pool(workers) as pool:                      # forked after the bank is prepared: workers share it read-only
            outputs = pool.map(_score_voxel_repeats, range(n_voxels), chunksize=1)
    best_pearson = np.array([output[0] for output in outputs])
    best_r2 = np.array([output[1] for output in outputs])
    best_r = np.array([output[2] for output in outputs])
    mean_r2_of_truth = float(np.mean([output[3] for output in outputs]))
    _REPEAT_CONTEXT.clear()

    true = {"cf_hz": np.asarray(cf_list_hz, dtype=float)[np.asarray(true_params["cf_index"], dtype=int)],
            **{name: np.asarray(true_params[name], dtype=float) for name in ("alpha", "tau_ms", "n")}}
    recovered_pearson = {name: np.asarray(bank[name])[best_pearson] for name in METRIC_PARAMETERS}
    recovered_r2 = {name: np.asarray(bank[name])[best_r2] for name in METRIC_PARAMETERS}
    pooled_true = {name: np.repeat(values, n_repeats) for name, values in true.items()}
    return {"best_index_pearson": best_pearson, "best_index_r2": best_r2, "best_pearson_r": best_r, "true": true,
            "recovered_pearson": recovered_pearson, "recovered_r2": recovered_r2,
            "metrics_pearson": recovery_metrics(pooled_true, {n: v.ravel() for n, v in recovered_pearson.items()}),
            "metrics_r2": recovery_metrics(pooled_true, {n: v.ravel() for n, v in recovered_r2.items()}),
            "mean_r2_of_ground_truth": mean_r2_of_truth, "n_repeats": n_repeats}


def save_result(result: dict, out_stem: Path, settings: dict, elapsed_s: float) -> None:
    """Per-voxel table (.npz) and the summary (.json), written next to the bank."""
    flat = {"best_index_pearson": result["best_index_pearson"], "best_index_r2": result["best_index_r2"],
            "best_pearson_r": result["best_pearson_r"]}
    for group in ("true", "recovered_pearson", "recovered_r2"):
        flat.update({f"{group}_{name}": values for name, values in result[group].items()})
    np.savez(Path(f"{out_stem}.npz"), **flat)               # not with_suffix: the stem has dots (..._tsnr57.5_rep1000)
    summary = {"settings": settings, "elapsed_s": elapsed_s, "metrics_pearson": result["metrics_pearson"],
               "metrics_r2": result["metrics_r2"],
               "median_best_pearson_r": float(np.median(result["best_pearson_r"]))}
    Path(f"{out_stem}.json").write_text(json.dumps(summary, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> None:
    from auditory_prf.prf_pipeline.run_assembly_sweeps import load_raw_psths
    from auditory_prf.prf_pipeline.solver import cst_drive_scale as drive_scale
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
    parser.add_argument("--n-repeats", type=int, default=1,
                        help="noise draws per voxel (AdapTrans used 1,000); 1 reproduces the older one-draw runs; "
                             "only with --tsnr")
    parser.add_argument("--noise-preset", default=cst_noise.DEFAULT_PRESET, choices=["low", "mid", "high"],
                        help="PmNoise composition rescaled to the tSNR (assistant's default: mid)")
    parser.add_argument("--drive-normalisation", choices=["max_per_alpha", "none"], default="max_per_alpha",
                        help="max_per_alpha (default, decided 2026-12-18): divide the drive by the largest drive value over "
                             "all CF rows and stimuli at that alpha, i.e. Kim's 0-1 drive scale (cst_drive_scale.py); "
                             "none = the drive in spikes/s as in the earlier runs")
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

    params = ground_truth.draw_ground_truth_params(args.n_voxels, args.seed, all_cf_indices)
    voxel_scales, candidate_scale, drive_settings, norm_suffix = None, None, {"drive_normalisation": "none"}, ""
    if args.drive_normalisation == "max_per_alpha":
        # Kim's 0-1 drive scale. The stage-1 fit is scale-free per candidate, so the bank is used as it is; only the
        # simulated voxels and the best-case amplitude (signal scale) get the factor K(alpha)**(-n) (cst_drive_scale.py)
        alpha_low, alpha_high = min(params["alpha"].min(), bank["alpha"].min()), max(params["alpha"].max(), bank["alpha"].max())
        alpha_grid = np.round(np.arange(np.floor(alpha_low * 10) / 10, np.ceil(alpha_high * 10) / 10 + 1e-9, 0.1), 2)
        start_s = time.time()
        peak_grid = drive_scale.drive_peak_by_alpha(raw_psth_by_seq, cf_list_hz, alpha_grid, grid_bank.SILENCE_SEQ_ID,
                                                    context["chunk_margin_ms"])
        voxel_scales = drive_scale.interpolate_drive_peak(params["alpha"], alpha_grid, peak_grid)
        candidate_scale = drive_scale.interpolate_drive_peak(bank["alpha"], alpha_grid, peak_grid) ** (-bank["n"])
        drive_settings = {"drive_normalisation": "max_per_alpha", "drive_peak_alpha_grid": alpha_grid.tolist(),
                          "drive_peak_spikes_per_s": peak_grid.tolist()}
        norm_suffix = "_dnorm"
        print(f"drive normalisation: K(alpha) from {peak_grid.max():.1f} (alpha {alpha_grid[peak_grid.argmax()]:g}) to "
              f"{peak_grid.min():.1f} spikes/s over alpha {alpha_grid[0]:g}-{alpha_grid[-1]:g} "
              f"({time.time() - start_s:.0f} s)", flush=True)
    out_stem = bank_dir / f"stage1_recovery_{args.weights_mode}_seed{args.seed}{norm_suffix}"
    start_s = time.time()
    data = ground_truth.synthesize_voxels(context, params, out_path=bank_dir / f"ground_truth_seed{args.seed}{norm_suffix}.npz",
                                          workers=args.workers, drive_scales=voxel_scales)
    synthesis_s = time.time() - start_s
    print(f"synthesised {args.n_voxels} voxels in {synthesis_s:.0f} s", flush=True)

    n_tr = bank["regressors"].shape[2]
    projection = highpass_projection(n_tr - DEFAULT_N_DISCARD_TR, TR_S, DEFAULT_HIGHPASS_CUTOFF_S)
    noise_settings = {"noise": "none"}
    start_s = time.time()
    if args.tsnr is None:
        result = run_stage1_recovery(bank, data, params, cf_list_hz, weights_mode=args.weights_mode,
                                     projection=projection, n_discard_tr=DEFAULT_N_DISCARD_TR)
    else:                                               # additive tSNR noise, repo convention (cst_noise.py docstring)
        best_case = cst_noise.cst_best_case_peak_to_peak(bank["regressors"], ground_truth.TRUE_BETAS,
                                                         n_discard_tr=DEFAULT_N_DISCARD_TR,
                                                         candidate_scale=candidate_scale)
        signal_scale = cst_noise.signal_scale_for_best_case(best_case)
        noise = {"preset": args.noise_preset, "tsnr": args.tsnr, "tr_s": TR_S, "seed": args.seed}
        suffix = f"_tsnr{args.tsnr:g}" + (f"_rep{args.n_repeats}" if args.n_repeats > 1 else "")
        out_stem = bank_dir / f"stage1_recovery_{args.weights_mode}_seed{args.seed}{norm_suffix}{suffix}"
        print(f"noise: tSNR {args.tsnr:g}, preset {args.noise_preset}, best-case p2p {best_case:.4g}, "
              f"signal scale {signal_scale:.3g}, {args.n_repeats} noise draws per voxel", flush=True)
        result = run_stage1_repeats(bank, signal_scale * data, params, cf_list_hz, weights_mode=args.weights_mode,
                                    noise=noise, n_repeats=args.n_repeats, projection=projection,
                                    n_discard_tr=DEFAULT_N_DISCARD_TR, workers=args.workers)
        noise_settings = {"noise": "tsnr", "tsnr": args.tsnr, "noise_preset": args.noise_preset,
                          "n_repeats": args.n_repeats, "best_case_peak_to_peak": best_case,
                          "signal_scale": signal_scale, "mean_r2_of_ground_truth": result["mean_r2_of_ground_truth"]}
        print(f"mean R2 of the true signal {result['mean_r2_of_ground_truth']:.4f}", flush=True)
    scoring_s = time.time() - start_s
    settings = {"hrf": args.hrf, "weights_mode": args.weights_mode, "n_voxels": args.n_voxels, "seed": args.seed,
                "true_betas": list(ground_truth.TRUE_BETAS), "n_discard_tr": DEFAULT_N_DISCARD_TR,
                "highpass_cutoff_s": DEFAULT_HIGHPASS_CUTOFF_S, "tr_s": TR_S, **drive_settings, **noise_settings,
                "synthesis_s": synthesis_s}
    save_result(result, out_stem, settings, scoring_s)
    print(f"scored in {scoring_s:.0f} s", flush=True)
    for criterion in ("pearson", "r2"):
        print(f"metrics ({criterion}):", json.dumps(result[f"metrics_{criterion}"]), flush=True)


if __name__ == "__main__":
    main()
