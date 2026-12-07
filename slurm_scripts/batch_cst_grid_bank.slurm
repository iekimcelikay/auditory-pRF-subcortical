#!/bin/bash
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --job-name=cst_grid_bank
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-29
#SBATCH --output=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_grid_bank_%A_%a.out
#SBATCH --error=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cst_grid_bank_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=e.celikay@bcbl.eu

# Stage-1 candidate bank of the CST recovery (solver/cst_grid_bank.py): the BOLD regressors of every grid candidate for
# all 24 runs. One array task = one CF row (30 rows, --array=0-29); a task computes 7 alphas x 5 taus x 10 n = 350
# candidates x 24 runs, in chunks of (cf, alpha, tau) over --cpus-per-task workers. Grid (defaults of the module):
#   cf_index 0-29 (all), alpha 1-4 step 0.5, tau 4-100 ms (5 log-spaced values, Kim's range), n 0.1-1 step 0.1.
# The HRF is REQUIRED (no default): HRF=subcortical | single_gamma_peak4. It is part of the regressors and of the output
# folder: sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_<HRF>/.
#
# Needs the combined cochlear results on this machine: models_output/cst_kim8_toneclouds/combined/ (24 trials + silence_20s).
#
# --time / --mem are FIRST GUESSES, not measured on dIPC: locally one candidate (24 runs) takes 2.6 s at tau 4.93 ms and
# 18.8 s at tau 100 ms (one core), so a task is about 43 core-minutes -> roughly 6-10 min on 8 workers; each worker holds
# ~0.5 GB. Check `seff <jobid>` / `sacct -j <jobid> --format=JobID,State,MaxRSS,Elapsed` and adjust. A re-submitted task
# skips the chunks that are already on disk, so a timed-out task can simply be submitted again.
#
# After ALL tasks have finished, stack the chunks (one process, a few GB of RAM; 1,050 chunks -> grid_bank.npz, ~1 GB):
#   conda run -n strf3.9 python -m auditory_prf.prf_pipeline.solver.cst_grid_bank --hrf $HRF --combine-only
# (the missing chunks are listed if any task failed).
#
# Usage:  HRF=single_gamma_peak4 sbatch slurm_scripts/batch_cst_grid_bank.slurm
#         HRF=single_gamma_peak4 sbatch --array=5,7 slurm_scripts/batch_cst_grid_bank.slurm     # only these CF rows

: "${HRF:?set HRF=subcortical or HRF=single_gamma_peak4 (no default: the HRF is part of the bank)}"

echo "==================================="
echo "Job started at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID  (cf_index $SLURM_ARRAY_TASK_ID), HRF $HRF"
echo "Running on host: $SLURM_NODELIST"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "==================================="

# Load required modules
module load Miniforge3

export AUDITORY_PRF_ROOT=/scratch/ecelikay/workspace/auditory-pRF-subcortical
cd $AUDITORY_PRF_ROOT
# Tasks start together: mkdir -p is safe, and the module writes bank_info.json atomically
mkdir -p $AUDITORY_PRF_ROOT/sweep_recovery_multirun_grids/cst_kim8_toneclouds/hrf_$HRF

conda run -n strf3.9 python -m auditory_prf.prf_pipeline.solver.cst_grid_bank \
    --hrf $HRF \
    --cf-indices $SLURM_ARRAY_TASK_ID \
    --workers $SLURM_CPUS_PER_TASK
PYTHON_STATUS=$?

echo "==================================="
echo "Job finished at $(date) with python exit status $PYTHON_STATUS"
echo "==================================="
# Report a crash as FAILED in sacct instead of COMPLETED
exit $PYTHON_STATUS
