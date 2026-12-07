"""Stage-1 candidate bank of the CST recovery (cst_kim8_toneclouds): BOLD regressors of every grid candidate.

Kim's stage 1 holds tau at 4.93 ms; here tau is part of the grid (user, 2026-12-07: "use Kim's range", 4-100 ms). The
grid is ``cf_index`` (all CF rows) x ``alpha`` (power-law sharpening) x ``tau`` x ``n`` (CST exponent). For every candidate the
bank stores the regressors of all runs (``cst_forward_model.cst_forward_runs``), shape (n_runs, n_tr, K). They do not
depend on the voxel, so every ground-truth voxel is fitted against the same bank (``cst_bold_stage.fit_runs``).

Defaults (to be confirmed): alpha 1 to 4 in steps of 0.5 (user, 2026-12-07, provisional), all CF rows (user), tau 5
log-spaced values over Kim's range 4-100 ms and n = 0.1 to 1 in steps of 0.1 (both the assistant's placeholders inside
Kim's documented ranges; his grid points are not in the code we have). Runs: 24 run designs, seeds 0..23 (``cst_run_design``). The HRF is a required choice, no default.

Chunks: one file per (cf_index, alpha, tau) triple, ``bank_cf<ii>_alpha<a>_tau<t>.npz`` (all n inside), written as they
finish; a re-run skips the finished ones. A SLURM array runs one CF row per task (slurm_scripts/batch_cst_grid_bank.slurm),
then ``--combine-only`` stacks everything. ``bank_info.json`` records the settings; a folder made with different settings is refused, never mixed.
``combine_bank`` stacks the chunks into one array (cf-major, then alpha, then tau, then n) and names any missing chunk.

Usage (from the project root; the folder is sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_<name>/ by default)
    python -m auditory_prf.prf_pipeline.solver.cst_grid_bank --hrf single_gamma_peak4 --workers 8
    python -m auditory_prf.prf_pipeline.solver.cst_grid_bank --hrf subcortical --cf-indices 13 --alphas 1 2 --taus 4 20 --ns 0.5
    python -m auditory_prf.prf_pipeline.solver.cst_grid_bank --hrf <name> --combine-only        # after all array tasks
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from auditory_prf.prf_pipeline import cst_run_design as run_design_module
from auditory_prf.prf_pipeline.cst_forward_model import cst_forward_runs
from auditory_prf.prf_pipeline.cst_run_assembly import build_cst_trains
from auditory_prf.prf_pipeline.hrf import HRF_PRESETS, build_hrf_kernel, get_hrf_params

SILENCE_SEQ_ID = "silence_20s"
GRID_ALPHAS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
GRID_NS = tuple(round(0.1 * k, 1) for k in range(1, 11))
GRID_TAUS_MS = tuple(float(tau) for tau in np.round(np.geomspace(4.0, 100.0, 5), 2))     # 4, 8.94, 20, 44.72, 100
N_RUNS = 24
TR_S = 1.3
CHUNK_MARGIN_MS = 20.0
HRF_DURATION_S = 32.0
SIGNAL_DT_S = 1e-3

_WORKER_CONTEXT: dict = {}


def make_context(
    raw_psth_by_seq: dict,
    cf_list_hz: np.ndarray,
    silence_seq_id: str,
    hrf_name: str,
    n_runs: int = N_RUNS,
    tr_s: float = TR_S,
    chunk_margin_ms: float = CHUNK_MARGIN_MS,
) -> dict:
    """Everything a chunk needs, built once: PSTHs, the run designs (seeds 0..n_runs-1) and the HRF kernel.

    Parameters
    ----------
    raw_psth_by_seq : dict
        ``{seq_id: (n_cf, n_bins) spikes/s}`` at 1 ms (``run_assembly_sweeps.load_raw_psths``).
    cf_list_hz : np.ndarray, shape (n_cf,)
    silence_seq_id : str
    hrf_name : str
        Key of ``hrf.HRF_PRESETS``; required, stored with the bank.
    n_runs, tr_s, chunk_margin_ms
        Number of simulated runs, repetition time (s) and tone-chunk margin (ms).

    Returns
    -------
    dict with raw_psth_by_seq, cf_list_hz, silence_seq_id, hrf_name, hrf_kernel, run_designs, run_seeds,
    total_run_dur_s, n_runs, tr_s, chunk_margin_ms
    """
    active_seq_ids = sorted(seq_id for seq_id in raw_psth_by_seq if seq_id != silence_seq_id)
    designs = [run_design_module.generate_cst_run_design(active_seq_ids, silence_seq_id, tr_s=tr_s, seed=seed)
               for seed in range(n_runs)]
    hrf_kernel, _ = build_hrf_kernel(**get_hrf_params(hrf_name), dt=SIGNAL_DT_S, duration=HRF_DURATION_S)
    return {"raw_psth_by_seq": raw_psth_by_seq, "cf_list_hz": np.asarray(cf_list_hz), "silence_seq_id": silence_seq_id,
            "hrf_name": hrf_name, "hrf_kernel": hrf_kernel, "run_designs": [d for d, _ in designs],
            "run_seeds": list(range(n_runs)), "total_run_dur_s": designs[0][1], "n_runs": n_runs, "tr_s": tr_s,
            "chunk_margin_ms": chunk_margin_ms}


def compute_chunk(context: dict, cf_index: int, alpha: float, tau_ms: float, ns: Sequence[float]) -> dict:
    """Regressors of one (cf_index, alpha, tau) triple for every n.

    Returns
    -------
    dict: regressors (len(ns), n_runs, n_tr, K) float32, n (len(ns),), cf_index, cf_hz, alpha, tau_ms
    """
    per_seq, cf_hz = build_cst_trains(context["raw_psth_by_seq"], context["cf_list_hz"], cf_index, alpha,
                                      context["silence_seq_id"], context["chunk_margin_ms"])
    regressors = np.array([
        cst_forward_runs(per_seq, context["run_designs"], context["total_run_dur_s"], tau_ms, exponent,
                         context["hrf_kernel"], context["tr_s"], context["silence_seq_id"])
        for exponent in ns], dtype=np.float32)
    return {"regressors": regressors, "n": np.asarray(ns, dtype=float), "cf_index": cf_index, "cf_hz": cf_hz,
            "alpha": alpha, "tau_ms": tau_ms}


def chunk_path(out_dir: Path, cf_index: int, alpha: float, tau_ms: float) -> Path:
    return Path(out_dir) / f"bank_cf{cf_index:02d}_alpha{alpha:.2f}_tau{tau_ms:.2f}.npz"


def _settings(context: dict, ns) -> dict:
    return {"hrf_name": context["hrf_name"], "n_runs": context["n_runs"], "run_seeds": context["run_seeds"],
            "tr_s": context["tr_s"], "chunk_margin_ms": context["chunk_margin_ms"],
            "ns": [float(n) for n in ns], "silence_seq_id": context["silence_seq_id"],
            "n_cf": int(len(context["cf_list_hz"])), "sequences": sorted(context["raw_psth_by_seq"])}


def _worker_init(context: dict) -> None:
    _WORKER_CONTEXT.update(context)


def _worker_task(task: tuple) -> Path:
    cf_index, alpha, tau_ms, ns, out_dir = task
    chunk = compute_chunk(_WORKER_CONTEXT, cf_index, alpha, tau_ms, ns)
    path = chunk_path(out_dir, cf_index, alpha, tau_ms)
    tmp_path = path.with_suffix(".tmp.npz")                       # write then rename: an interrupted job never leaves a half file
    np.savez(tmp_path, **chunk)
    tmp_path.replace(path)
    return path


def run_bank(
    context: dict,
    out_dir: Path,
    cf_indices: Sequence[int],
    alphas: Sequence[float],
    taus_ms: Sequence[float],
    ns: Sequence[float],
    workers: int = 1,
) -> int:
    """Compute and save the chunks that are not on disk yet; returns how many were computed.

    Raises
    ------
    ValueError
        If ``out_dir`` already holds a bank made with different settings (HRF, runs, n values, stimuli ...).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = _settings(context, ns)
    info_path = out_dir / "bank_info.json"
    if info_path.exists():
        if json.loads(info_path.read_text()) != settings:
            raise ValueError(f"{info_path} holds a bank made with different settings; use another folder")
    else:
        tmp_info_path = out_dir / f"bank_info.{os.getpid()}.tmp"      # array tasks start together: write whole, then rename
        tmp_info_path.write_text(json.dumps(settings, indent=1))
        tmp_info_path.replace(info_path)

    tasks = [(cf_index, float(alpha), float(tau_ms), tuple(ns), out_dir)
             for cf_index in cf_indices for alpha in alphas for tau_ms in taus_ms
             if not chunk_path(out_dir, cf_index, float(alpha), float(tau_ms)).exists()]
    if workers <= 1:
        _worker_init(context)
        for done, task in enumerate(tasks, start=1):
            path = _worker_task(task)
            print(f"[{done}/{len(tasks)}] {path.name}", flush=True)
    else:
        with Pool(workers, initializer=_worker_init, initargs=(context,)) as pool:
            for done, path in enumerate(pool.imap_unordered(_worker_task, tasks), start=1):
                print(f"[{done}/{len(tasks)}] {path.name}", flush=True)
    return len(tasks)


def combine_bank(
    out_dir: Path,
    cf_indices: Sequence[int],
    alphas: Sequence[float],
    taus_ms: Sequence[float],
    ns: Sequence[float],
) -> dict:
    """Stack the chunks, candidates ordered cf-major, then alpha, then tau, then n.

    Returns
    -------
    dict: regressors (n_cand, n_runs, n_tr, K) float32, cf_index, cf_hz, alpha, n, tau_ms (each (n_cand,))

    Raises
    ------
    FileNotFoundError
        Naming the missing chunks, if the bank is incomplete.
    """
    paths = [(cf_index, alpha, tau_ms, chunk_path(out_dir, cf_index, float(alpha), float(tau_ms)))
             for cf_index in cf_indices for alpha in alphas for tau_ms in taus_ms]
    missing = [path.name for *_, path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} chunks are missing from {out_dir}, e.g. {missing[:3]}")
    parts = {key: [] for key in ("regressors", "cf_index", "cf_hz", "alpha", "n", "tau_ms")}
    for *_, path in paths:
        with np.load(path) as chunk:
            n_values = chunk["n"]
            assert np.array_equal(n_values, np.asarray(ns, dtype=float)), "chunk n values differ from the grid"
            parts["regressors"].append(chunk["regressors"])
            parts["cf_index"].append(np.full(n_values.size, int(chunk["cf_index"])))
            parts["cf_hz"].append(np.full(n_values.size, float(chunk["cf_hz"])))
            parts["alpha"].append(np.full(n_values.size, float(chunk["alpha"])))
            parts["n"].append(n_values)
            parts["tau_ms"].append(np.full(n_values.size, float(chunk["tau_ms"])))
    return {key: np.concatenate(value) for key, value in parts.items()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    from auditory_prf.prf_pipeline.run_assembly_sweeps import load_raw_psths
    from stimuli.sweep_design_names import CST_KIM8_DESIGN_NAME, combined_dir, grid_dir

    parser = argparse.ArgumentParser(description="Stage-1 candidate bank of the CST recovery.")
    parser.add_argument("--hrf", required=True, choices=sorted(HRF_PRESETS), help="HRF preset (no default)")
    parser.add_argument("--results-dir", type=Path, default=Path(combined_dir(CST_KIM8_DESIGN_NAME)))
    parser.add_argument("--out-dir", type=Path, default=None, help="default <grid dir of the design>/hrf_<name>")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cf-indices", type=int, nargs="+", default=None, help="default: all CF rows")
    parser.add_argument("--alphas", type=float, nargs="+", default=list(GRID_ALPHAS))
    parser.add_argument("--ns", type=float, nargs="+", default=list(GRID_NS))
    parser.add_argument("--taus", type=float, nargs="+", default=list(GRID_TAUS_MS), help="tau grid, ms")
    parser.add_argument("--combine-only", action="store_true", help="only stack the finished chunks (after all array tasks)")
    parser.add_argument("--n-runs", type=int, default=N_RUNS)
    args = parser.parse_args(argv)

    raw_psth_by_seq, cf_list_hz = load_raw_psths(args.results_dir)
    cf_indices = args.cf_indices if args.cf_indices is not None else list(range(len(cf_list_hz)))
    out_dir = args.out_dir or Path(grid_dir(CST_KIM8_DESIGN_NAME)) / f"hrf_{args.hrf}"
    context = make_context(raw_psth_by_seq, cf_list_hz, SILENCE_SEQ_ID, args.hrf, n_runs=args.n_runs)
    print(f"{len(cf_indices)} CF rows x {len(args.alphas)} alphas x {len(args.taus)} taus x {len(args.ns)} n, "
          f"{args.n_runs} runs, HRF {args.hrf} -> {out_dir}", flush=True)
    if not args.combine_only:
        computed = run_bank(context, out_dir, cf_indices, args.alphas, args.taus, args.ns, args.workers)
        print(f"computed {computed} chunks", flush=True)
    combined = combine_bank(out_dir, cf_indices, args.alphas, args.taus, args.ns)
    np.savez(out_dir / "grid_bank.npz", **combined)
    print(f"saved {out_dir / 'grid_bank.npz'}: regressors {combined['regressors'].shape}", flush=True)


if __name__ == "__main__":
    main()
