#!/bin/bash
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --job-name=cst_noiseless_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_noiseless_check_%j.out
#SBATCH --error=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_noiseless_check_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=e.celikay@bcbl.eu

# Noiseless self-check of the CST candidate bank (solver/cst_noiseless_bank_check.py): N bank candidates are used as
# noiseless voxels, the scorer ranks all 10,500 candidates against each, and the script reports how often the true
# candidate is found again. First real timing of the scorer (seconds per voxel is printed at the end).
#
# Needs the combined bank on this machine: sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_<HRF>/grid_bank.npz
# (batch_cst_grid_bank.slurm, then --combine-only). Both HRF and WEIGHTS_MODE are REQUIRED (no defaults: the weights
# question is open with the supervisor, the HRF is part of the bank).
#
# --time / --mem / --cpus are FIRST GUESSES: the scorer has not been timed. The bank is ~1 GB; the scorer works on 256
# candidates at a time (~50 MB). Start with a few voxels, read the seconds-per-voxel line, then scale N_VOXELS.
#
# Output (next to the bank): noiseless_check_<WEIGHTS_MODE>_seed<SEED>.npz (per-voxel table) and .json (summary).
#
# Usage:  HRF=single_gamma_peak4 WEIGHTS_MODE=shared N_VOXELS=3 sbatch slurm_scripts/batch_cst_noiseless_bank_check.slurm
#         HRF=single_gamma_peak4 WEIGHTS_MODE=per_run N_VOXELS=20 SEED=1 sbatch slurm_scripts/batch_cst_noiseless_bank_check.slurm

: "${HRF:?set HRF=single_gamma_peak4 (the HRF of the bank, no default)}"
: "${WEIGHTS_MODE:?set WEIGHTS_MODE=shared or per_run (open with the supervisor, no default)}"
N_VOXELS=${N_VOXELS:-3}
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

export AUDITORY_PRF_ROOT=/scratch/ecelikay/workspace/auditory-pRF-subcortical
cd $AUDITORY_PRF_ROOT

conda run -n strf3.9 python -m auditory_prf.prf_pipeline.solver.cst_noiseless_bank_check \
    --hrf $HRF \
    --weights-mode $WEIGHTS_MODE \
    --n-voxels $N_VOXELS \
    --seed $SEED
PYTHON_STATUS=$?

echo "==================================="
echo "Job finished at $(date) with python exit status $PYTHON_STATUS"
echo "==================================="
# Report a crash as FAILED in sacct instead of COMPLETED
exit $PYTHON_STATUS
