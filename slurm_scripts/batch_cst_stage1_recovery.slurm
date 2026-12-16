#!/bin/bash
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --job-name=cst_stage1_recovery
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_stage1_recovery_%j.out
#SBATCH --error=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_stage1_recovery_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=e.celikay@bcbl.eu

# Kim-style NOISELESS stage-1 recovery of the CST model (solver/cst_stage1_recovery.py): N ground-truth voxels with
# parameters drawn continuously (cf_index uniform over ALL 30 rows, alpha 1-4, tau 4-100 ms, n 0.1-1; true b_sus = b_tran
# = 1), their noiseless BOLD from the forward model (24 runs, --workers processes), then scored against the 10,500-
# candidate bank. The error is the GRID error of stage 1. No noise yet.
#
# Needs on this machine: the combined bank sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_<HRF>/grid_bank.npz and
# the combined cochlear results models_output/cst_kim8_toneclouds/combined/. HRF and WEIGHTS_MODE are REQUIRED (no
# defaults; the weights question is open with the supervisor).
#
# --time / --mem / --cpus are FIRST GUESSES. Synthesis is 3-19 s per voxel on one core (it grows with tau) -> about 300 x
# 10 s / 16 workers ~ 3 min; preparing the bank ~20 s and scoring ~0.3 s per voxel are EXTRAPOLATED from a local
# test, not measured on dIPC. Each worker holds a copy of the PSTHs; the prepared bank is ~2 GB. The log prints the
# measured times.
#
# Output (next to the bank): ground_truth_seed<SEED>.npz (voxel data + true parameters),
# stage1_recovery_<WEIGHTS_MODE>_seed<SEED>.npz (per-voxel table) and .json (metrics + settings).
#
# Usage:  HRF=single_gamma_peak4 WEIGHTS_MODE=shared N_VOXELS=20 sbatch slurm_scripts/batch_cst_stage1_recovery.slurm   # first look
#         HRF=single_gamma_peak4 WEIGHTS_MODE=shared N_VOXELS=300 sbatch slurm_scripts/batch_cst_stage1_recovery.slurm
#         HRF=single_gamma_peak4 WEIGHTS_MODE=per_run N_VOXELS=300 sbatch slurm_scripts/batch_cst_stage1_recovery.slurm
#         HRF=single_gamma_peak4 WEIGHTS_MODE=shared N_VOXELS=300 TSNR=20 sbatch slurm_scripts/batch_cst_stage1_recovery.slurm   # noisy

: "${HRF:?set HRF=single_gamma_peak4 (the HRF of the bank, no default)}"
: "${WEIGHTS_MODE:?set WEIGHTS_MODE=shared or per_run (open with the supervisor, no default)}"
N_VOXELS=${N_VOXELS:-300}
SEED=${SEED:-0}

echo "==================================="
echo "Job started at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "HRF $HRF, weights mode $WEIGHTS_MODE, $N_VOXELS voxels, seed $SEED"
echo "Running on host: $SLURM_NODELIST"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "==================================="

# Load required modules
module load Miniforge3

# one BLAS thread per worker process (the voxels are spread over --workers processes)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

export AUDITORY_PRF_ROOT=/scratch/ecelikay/workspace/auditory-pRF-subcortical
cd $AUDITORY_PRF_ROOT

# Optional noise: TSNR=20 adds additive noise of that temporal SNR per run (PmNoise composition NOISE_PRESET, default mid,
# rescaled; the log prints the mean R2 of the true signal = the calibration read-out). N_REPEATS = noise draws per voxel
# (default 1000 like AdapTrans; N_REPEATS=1 reproduces the older one-draw runs; try N_REPEATS=20 first to time it).
# Without TSNR: noiseless.
NOISE_ARGS=""
if [ -n "${TSNR:-}" ]; then
    NOISE_ARGS="--tsnr $TSNR --noise-preset ${NOISE_PRESET:-mid} --n-repeats ${N_REPEATS:-1000}"
fi

conda run -n strf3.9 python -m auditory_prf.prf_pipeline.solver.cst_stage1_recovery \
    --hrf $HRF \
    --weights-mode $WEIGHTS_MODE \
    --n-voxels $N_VOXELS \
    --seed $SEED \
    --workers $SLURM_CPUS_PER_TASK \
    $NOISE_ARGS
PYTHON_STATUS=$?

echo "==================================="
echo "Job finished at $(date) with python exit status $PYTHON_STATUS"
echo "==================================="
# Report a crash as FAILED in sacct instead of COMPLETED
exit $PYTHON_STATUS
